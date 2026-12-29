#include "power_profile_file.h"

#include <cerrno>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

namespace bc::serving::session {
namespace fs = std::filesystem;
using Json = nlohmann::json;

namespace {

const char* const kNewFile =
    "# Power profiles of this work root. A profile may extend another and override single settings (null removes\n"
    "# one). `default` is used when a config names no profile. A profile without settings writes nothing.\n"
    "schema: 1\n"
    "profiles:\n"
    "  stock: {default_mode: observe}\n"
    "  default: {extends: stock}\n";

std::string read_existing(const fs::path& file) {
    std::error_code error;
    const bool exists = fs::exists(file, error);
    if (error)
        throw std::runtime_error("power profiles: cannot inspect " + file.string() + ": " + error.message());
    if (!exists)
        return {};
    std::ifstream in(file, std::ios::binary);
    std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    if (!in)
        throw std::runtime_error("power profiles: cannot read " + file.string());
    return text;
}

bool blank_or_comment(const std::string& line) {
    const size_t at = line.find_first_not_of(" \t\r");
    return at == std::string::npos || line[at] == '#';
}

bool no_content(const std::string& text) {
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);)
        if (!blank_or_comment(line))
            return false;
    return true;
}

// Writes the file whole (through a link, to its target). A file that does not exist is created without replacing one
// that appeared meanwhile; an existing one is replaced only if it still reads as it did. An editor saving in the instant
// between that check and the rename is not detected.
void replace_file(const fs::path& file, const std::string& expected, const std::string& next) {
    const fs::path target = fs::exists(file) ? fs::canonical(file) : fs::absolute(file);
    fs::create_directories(target.parent_path());
    const fs::path staged = target.string() + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream out(staged, std::ios::binary | std::ios::trunc);
        out << next;
        out.flush();
        if (!out)
            throw std::runtime_error("cannot write " + staged.string());
    }
    std::error_code ignored;
    if (!fs::exists(target)) {
        const int linked = ::link(staged.c_str(), target.c_str());
        const int error = errno;
        fs::remove(staged, ignored);
        if (linked != 0)
            throw std::runtime_error(target.string() + (error == EEXIST ? " appeared while it was being created"
                                                                        : " cannot be created"));
        return;
    }
    if (fs::exists(target))
        fs::permissions(staged, fs::status(target).permissions(), ignored);
    if (read_existing(target) != expected) {
        fs::remove(staged, ignored);
        throw std::runtime_error(target.string() + " changed while it was being updated");
    }
    fs::rename(staged, target);
}

// `text` with the lines added as the first entries of its top-level block mapping `profiles:`.
std::optional<std::string> insert_profiles(const std::string& text, const std::vector<std::string>& entries) {
    for (size_t at = 0; at < text.size();) {
        const size_t end = text.find('\n', at);
        const std::string line = text.substr(at, end == std::string::npos ? std::string::npos : end - at);
        if (line.rfind("profiles:", 0) == 0 && blank_or_comment(line.substr(9))) {
            if (end == std::string::npos)
                return std::nullopt;
            std::string indent = "  ";
            std::istringstream rest(text.substr(end + 1));
            for (std::string next; std::getline(rest, next);) {
                if (blank_or_comment(next))
                    continue;
                if (const size_t n = next.find_first_not_of(' '); n > 0 && n != std::string::npos)
                    indent = std::string(n, ' ');
                break;
            }
            std::string added;
            for (const std::string& entry : entries)
                added += indent + entry + "\n";
            return text.substr(0, end + 1) + added + text.substr(end + 1);
        }
        if (end == std::string::npos)
            break;
        at = end + 1;
    }
    return std::nullopt;
}

} // namespace

std::string load_power_profiles(const fs::path& file, bool may_write) {
    if (file.empty())
        return kNewFile;
    const std::string text = read_existing(file);
    if (!no_content(text))
        return text;
    const std::string next = text + (text.empty() || text.back() == '\n' ? "" : "\n") + kNewFile;
    if (may_write) {
        try {
            replace_file(file, text, next);
            std::cerr << "bc-serve: wrote " << file.string()
                      << " (profiles stock and default, which extends it: nothing is written to the cards)\n";
        } catch (const std::exception& error) {
            std::cerr << "bc-serve: WARNING could not create " << file.string() << " (" << error.what()
                      << "); running with the stock profile\n";
        }
    }
    return next;
}

Json with_default_power_profile(const fs::path& file, bool may_write, const std::string& text, Json converted,
                                const callback::Guarded<Json(const std::string&)>& convert) {
    // Anything but a document with a profiles mapping (or an empty `profiles:`) is the strict decoder's to refuse.
    if (!converted.is_object() || !converted.contains("profiles") ||
        !(converted.at("profiles").is_object() || converted.at("profiles").is_null()))
        return converted;
    if (converted.at("profiles").contains("default"))
        return converted;
    const bool add_stock = !converted.at("profiles").contains("stock");
    Json expected = converted;
    if (expected["profiles"].is_null())
        expected["profiles"] = Json::object();
    expected["profiles"]["default"] = {{"extends", "stock"}};
    if (add_stock)
        expected["profiles"]["stock"] = {{"default_mode", "observe"}};
    if (file.empty() || !may_write)
        return expected;   // what a serving start would use
    std::vector<std::string> lines{"default: {extends: stock}"};
    if (add_stock)
        lines.push_back("stock: {default_mode: observe}");
    std::string why = "no plain top-level `profiles:` line to add them under";
    if (const auto next = insert_profiles(text, lines)) {
        try {
            const auto checked = convert.require("power_profiles.convert", *next);
            if (checked != expected)
                throw std::runtime_error("the edited file would not read back as the old one plus these lines");
            replace_file(file, text, *next);
            std::cerr << "bc-serve: added the missing `default` power profile (extends stock) to " << file.string() << '\n';
            return expected;
        } catch (const std::exception& error) {
            why = error.what();
        }
    }
    std::cerr << "bc-serve: WARNING " << file.string() << " has no `default` power profile and it was not added (" << why
              << "); `default` writes nothing for this start. Add under profiles:\n";
    for (const std::string& line : lines)
        std::cerr << "  " << line << '\n';
    expected["profiles"]["default"] = Json::object();
    return expected;
}

std::string describe_power_profile(const v2::S10PowerProfile& profile) {
    std::string out;
    for (const std::string& name : profile.chain.empty() ? std::vector<std::string>{profile.name} : profile.chain)
        out += (out.empty() ? "" : " -> ") + name;
    if (profile.rules.empty())
        return out + "; no settings: nothing is written to the cards";
    out += profile.apply_by_default ? " (apply)" : " (observe: written only with --allow-power-apply)";
    for (const auto& rule : profile.rules) {
        out += "; " + rule.role + " " + rule.arch + ":";
        const auto& s = rule.settings;
        for (const auto& [key, value] : {std::pair<const char*, std::optional<int64_t>>{"sclk_max_mhz", s.sclk_max_mhz},
                                         {"sclk_offset_mhz", s.sclk_offset_mhz}, {"vddgfx_offset_mv", s.vddgfx_offset_mv},
                                         {"mclk_max_mhz", s.mclk_max_mhz}, {"power_cap_w", s.power_cap_w}})
            if (value)
                out += std::string(" ") + key + "=" + std::to_string(*value);
    }
    return out;
}

} // namespace bc::serving::session

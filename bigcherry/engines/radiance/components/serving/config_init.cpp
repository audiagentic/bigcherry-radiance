#include "config_init.h"

#include "config_loader.h"
#include "yaml_reader.h"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace bc::serving::config_init {
namespace fs = std::filesystem;
using Json = nlohmann::json;

std::map<std::string, int> cards_by_arch(const Json& facts) {
    std::map<std::string, int> out;
    if (facts.contains("gpus"))
        for (const Json& gpu : facts.at("gpus"))
            ++out[gpu.at("arch").get<std::string>()];
    return out;
}

namespace {
std::string read_all(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

// Whether `cards` can hold the config's ranks and helpers; sets why_not and the card count used.
void fit(Candidate& c, const std::map<std::string, int>& cards) {
    const Json& x = c.doc.contains("x-bigcherry") ? c.doc.at("x-bigcherry") : Json::object();
    std::map<std::string, int> need, all_of;   // all_of: helper groups that take every remaining card of an arch
    for (const char* group : {"ranks", "helpers"}) {
        if (!x.contains(group)) continue;
        for (const Json& g : x.at(group)) {
            const std::string arch = g.value("arch", "");
            const Json& count = g.contains("count") ? g.at("count") : Json(1);
            if (count.is_string() && count.get<std::string>() == "all") { ++all_of[arch]; continue; }
            need[arch] += count.get<int>();
        }
    }
    if (need.empty() && all_of.empty()) { c.why_not = "names no ranks"; return; }
    int used = 0;
    std::vector<std::string> missing;
    for (const auto& [arch, n] : need) {
        const auto have = cards.count(arch) ? cards.at(arch) : 0;
        if (have < n) missing.push_back(std::to_string(n) + " " + arch + " (found " + std::to_string(have) + ")");
        else used += n;
    }
    for (const auto& [arch, groups] : all_of) {
        const int have = cards.count(arch) ? cards.at(arch) : 0;
        const int left = have - (need.count(arch) ? need.at(arch) : 0);
        if (left < 1) missing.push_back("at least 1 more " + arch + " (found " + std::to_string(have) + ")");
        else used += left;
        (void)groups;
    }
    if (!missing.empty()) {
        std::string why = "needs ";
        for (size_t i = 0; i < missing.size(); ++i) why += (i ? ", " : "") + missing[i];
        c.why_not = why;
        return;
    }
    c.fits = true;
    c.cards = used;
}
} // namespace

std::vector<Candidate> candidates(const std::vector<fs::path>& dirs, const std::string& model,
                                  const std::map<std::string, int>& cards, std::vector<std::string>* unreadable) {
    std::vector<Candidate> out;
    for (const fs::path& dir : dirs) {
        std::error_code error;
        if (!fs::is_directory(dir, error)) continue;
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(dir))
            if (entry.is_regular_file() && entry.path().extension() == ".yaml") files.push_back(entry.path());
        std::sort(files.begin(), files.end());
        for (const fs::path& file : files) try {
            Candidate c;
            c.name = file.stem().string();
            c.path = file;
            c.doc = parse_yaml(read_all(file), file.string());
            if (!c.doc.is_object() || !c.doc.contains("models") || !c.doc.at("models").is_object() ||
                c.doc.at("models").empty())
                continue;   // not a serving config
            const Json& m = c.doc.at("models").begin().value();
            const std::string path = m.value("model", "");
            if (!model.empty() && c.name.find(model) == std::string::npos && path.find(model) == std::string::npos)
                continue;
            c.max_model_len = m.contains("max-model-len") && m.at("max-model-len").is_number_integer()
                                  ? m.at("max-model-len").get<long long>() : 0;
            if (c.doc.contains("x-bigcherry") && c.doc.at("x-bigcherry").contains("recommended"))
                c.recommended = c.doc.at("x-bigcherry").at("recommended") == true;
            fit(c, cards);
            out.push_back(std::move(c));
        } catch (const std::exception& error) {
            if (!unreadable) throw;
            unreadable->push_back(file.string() + ": " + error.what());
        }
    }
    std::stable_sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
        if (a.fits != b.fits) return a.fits;
        if (a.cards != b.cards) return a.cards > b.cards;
        if (a.recommended != b.recommended) return a.recommended;
        if (a.max_model_len != b.max_model_len) return a.max_model_len > b.max_model_len;
        return a.name < b.name;
    });
    return out;
}

void check_releases(std::vector<Candidate>& found, const fs::path& radiance_home) {
    for (Candidate& c : found) {
        if (!c.fits || !c.doc.contains("x-bigcherry") || !c.doc.at("x-bigcherry").contains("min-release")) continue;
        const Json& need = c.doc.at("x-bigcherry").at("min-release");
        try {
            if (!need.is_string()) throw std::runtime_error("min-release is not a version");
            c.release_note = check_min_release(c.name, need.get<std::string>(), radiance_home);
        } catch (const std::runtime_error& error) {
            c.fits = false;
            c.why_not = error.what();
        }
    }
    std::stable_sort(found.begin(), found.end(), [](const Candidate& a, const Candidate& b) { return a.fits && !b.fits; });
}

fs::path output_path(const fs::path& work_root, const std::string& name) {
    if (name.empty() || name == "." || name == ".." || fs::path(name).filename() != fs::path(name))
        throw std::runtime_error("init: --name takes a plain file name, not '" + name + "'");
    const fs::path out = fs::absolute(work_root) / "configs" / (name + ".yaml");
    if (fs::exists(fs::symlink_status(out)))   // a link, even a dangling one, is not written through
        throw std::runtime_error("init: " + out.string() + " exists; edit it, or choose another --name");
    return out;
}

std::string written_text(const Candidate& chosen, const std::map<std::string, int>& cards) {
    std::string found;
    for (const auto& [arch, n] : cards) found += (found.empty() ? "" : ", ") + std::to_string(n) + " " + arch;
    return "# Written by bc-serve init from the release's " + chosen.name + ".yaml for a host with " + found +
           ".\n# An ordinary native config: edit it freely (context, sessions, KV format, power profile); memory sizes are\n"
           "# derived at start. bc-serve explain " + chosen.name + " shows what it resolves to.\n" +
           [&] { std::ifstream in(chosen.path, std::ios::binary); std::ostringstream s; s << in.rdbuf(); return s.str(); }();
}

} // namespace bc::serving::config_init

#include "calibration.h"
#include "data_files.h"
#include "third_party/toml.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace bc::serving {
namespace {
using Json = nlohmann::json;

// The refit cache is TOML (the engine writes it); the seeds are the release's YAML data file.
Json toml_node_to_json(const toml::node& node) {
    if (auto t = node.as_table()) {
        Json out = Json::object();
        for (const auto& [k, v] : *t) out[std::string(k.str())] = toml_node_to_json(v);
        return out;
    }
    if (auto a = node.as_array()) {
        Json out = Json::array();
        for (const auto& v : *a) out.push_back(toml_node_to_json(v));
        return out;
    }
    if (auto s = node.as_string()) return s->get();
    if (auto n = node.as_integer()) return n->get();
    if (auto f = node.as_floating_point()) return f->get();
    if (auto b = node.as_boolean()) return b->get();
    return Json(nullptr);   // dates and times: not a calibration type, refused where used
}
}  // namespace

Json toml_text_to_json(const std::string& text, const std::string& where) {
    try { return toml_node_to_json(toml::parse(text, where)); }
    catch (const toml::parse_error& e) { throw std::runtime_error(where + ": TOML parse error: " + e.what()); }
}

namespace {

Json value_of(const Json& v, const std::string& where) {
    if (v.is_string() || v.is_boolean() || v.is_number_integer()) return v;
    if (v.is_number())
        throw std::runtime_error(where + ": non-integer number (a calibration value is an integer, string or boolean; a fraction is parts per million)");
    throw std::runtime_error(where + ": a calibration value is an integer, string or boolean");
}

std::string text_of(const Json& t, const char* key, const std::string& where) {
    const auto it = t.find(key);
    if (it == t.end() || !it->is_string() || it->get_ref<const std::string&>().empty())
        throw std::runtime_error(where + ": " + key + " must be a non-empty string");
    return it->get<std::string>();
}

int specificity(const Json& match) { return int(match.size()); }

bool matches(const Json& match, const CalibrationMatch& at) {
    for (auto it = match.begin(); it != match.end(); ++it) {
        const std::string& want = it.value().get_ref<const std::string&>();
        const std::string& have = it.key() == "model" ? at.model : it.key() == "layout" ? at.layout : at.objective;
        if (want != have) return false;
    }
    return true;
}
}  // namespace

std::string Calibrated::describe(const std::string& key) const {
    return "calibrated (" + source + ": " + seeded + ") " + key + ": " + evidence;
}

void Calibration::parse(const Json& root, const std::string& where, const std::string& source,
                        std::vector<Entry>& into, std::vector<std::string>* skipped) {
    if (!root.is_object()) throw std::runtime_error(where + ": not a mapping");
    for (auto it = root.begin(); it != root.end(); ++it)
        if (it.key() != "schema_version" && it.key() != "entry" && it.key() != "live_policy_record")
            throw std::runtime_error(where + ": unknown key " + it.key());
    if (!root.contains("schema_version") || !root.at("schema_version").is_number_integer() ||
        root.at("schema_version").get<int64_t>() != 1)
        throw std::runtime_error(where + ": schema_version must be 1");
    if (!root.contains("entry")) return;
    const Json& list = root.at("entry");
    if (!list.is_array()) throw std::runtime_error(where + ": entry must be a list of mappings");
    size_t index = 0;
    for (const Json& t : list) {
        const std::string at = where + ": entry[" + std::to_string(index++) + "]";
        try {
        if (!t.is_object()) throw std::runtime_error(at + " must be a mapping");
        for (auto it = t.begin(); it != t.end(); ++it)
            if (it.key() != "key" && it.key() != "match" && it.key() != "value" && it.key() != "seeded" &&
                it.key() != "evidence")
                throw std::runtime_error(at + ": unknown key " + it.key());
        Entry e;
        e.key = text_of(t, "key", at);
        if (e.key.rfind("calibration.", 0) != 0)
            throw std::runtime_error(at + ": key must start with calibration.");
        e.seeded = text_of(t, "seeded", at);
        e.evidence = text_of(t, "evidence", at);
        e.source = source;
        if (!t.contains("value")) throw std::runtime_error(at + ": missing value");
        e.value = value_of(t.at("value"), at);
        e.match = Json::object();
        if (t.contains("match")) {
            const Json& m = t.at("match");
            if (!m.is_object()) throw std::runtime_error(at + ": match must be a mapping");
            for (auto it = m.begin(); it != m.end(); ++it) {
                const std::string& name = it.key();
                if (name != "model" && name != "layout" && name != "objective")
                    throw std::runtime_error(at + ": match." + name + " (allowed: model, layout, objective)");
                if (!it.value().is_string() || it.value().get_ref<const std::string&>().empty())
                    throw std::runtime_error(at + ": match." + name + " must be a non-empty string");
                e.match[name] = it.value();
            }
        }
        for (const Entry& other : into)
            if (other.key == e.key && other.match == e.match)
                throw std::runtime_error(at + ": duplicate entry for " + e.key + " " + e.match.dump());
        into.push_back(std::move(e));
        } catch (const std::exception& error) {
            if (!skipped) throw;
            skipped->push_back(error.what());
        }
    }
}

Calibration Calibration::load(const Json& seed, const std::filesystem::path& cache) {
    Calibration c;
    parse(seed, "calibration.yaml (seed)", "seed", c.entries_);
    if (cache.empty()) return c;
    // The release's seeds are the contract; the store only refits them. A store that cannot be read, a file that is not TOML
    // and an entry that is not valid are each reported (problems()) and skipped, so a start serves on the seeds and the entries
    // that are good. The file is never rewritten here.
    try {
        std::ifstream in(cache);
        if (!in) throw std::runtime_error("cannot read calibration cache " + cache.string());
        std::ostringstream text;
        text << in.rdbuf();
        Json refits_root;
        try { refits_root = toml_node_to_json(toml::parse(text.str(), cache.string())); }
        catch (const toml::parse_error& e) { throw std::runtime_error(cache.string() + ": TOML parse error: " + e.what()); }
        std::vector<Entry> refits;
        parse(refits_root, cache.string(), "cache", refits, &c.problems_);
        for (auto& e : refits) {
            e.rank = 2;
            c.entries_.push_back(std::move(e));
        }
    } catch (const std::exception& e) {
        c.problems_.push_back(e.what());
    }
    return c;
}

Calibration Calibration::standard(const std::filesystem::path& cache) { return load(data_file("calibration.yaml"), cache); }

void Calibration::add_layout(const std::string& layout, const Json& entries) {
    const std::string where = "x-bigcherry.calibration of " + layout;
    if (!entries.is_array()) throw std::runtime_error(where + ": must be a list of mappings");
    Json list = entries;
    for (Json& entry : list) {
        if (!entry.is_object()) continue;   // parse() names it
        if (entry.contains("match") && entry.at("match").is_object() && entry.at("match").contains("layout"))
            throw std::runtime_error(where + ": match.layout is the file's own name; leave it out");
        entry["match"]["layout"] = layout;
    }
    std::vector<Entry> own;
    parse(Json{{"schema_version", 1}, {"entry", std::move(list)}}, where, "seed", own);
    for (auto& e : own) {
        e.rank = 1;
        entries_.push_back(std::move(e));
    }
}

std::optional<Calibrated> Calibration::find(const std::string& key, const CalibrationMatch& at) const {
    const Entry* best = nullptr;
    for (const Entry& e : entries_) {
        if (e.key != key || !matches(e.match, at)) continue;
        if (!best) { best = &e; continue; }
        const int a = specificity(e.match), b = specificity(best->match);
        if (a > b || (a == b && e.rank > best->rank)) best = &e;
        else if (a == b && e.rank == best->rank)
            throw std::runtime_error("calibration: ambiguous entries for " + key + ": " + e.match.dump() +
                                     " and " + best->match.dump());
    }
    if (!best) return std::nullopt;
    return Calibrated{best->value, best->source, best->seeded, best->evidence, best->match};
}

Calibrated Calibration::get(const std::string& key, const CalibrationMatch& at) const {
    if (auto c = find(key, at)) return *c;
    throw std::runtime_error("calibration: no entry for " + key + " (model " + at.model + ", layout " + at.layout +
                             ", objective " + at.objective +
                             "); calibrate this configuration or add a seed with its evidence");
}

int64_t Calibration::integer(const std::string& key, const CalibrationMatch& at) const {
    const Calibrated c = get(key, at);
    if (!c.value.is_number_integer()) throw std::runtime_error("calibration: " + key + " must be an integer");
    return c.value.get<int64_t>();
}

}  // namespace bc::serving

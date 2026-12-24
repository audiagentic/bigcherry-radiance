#include "live_policy_migrate.h"
#include "calibration.h"
#include "plan_cache.h"

#include <algorithm>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace bc::serving {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string& why) { throw std::runtime_error("calibration-migrate: " + why); }

// The stored measurements and where each goes. Costs are what one transaction costs on this layout; priors are the workload
// statistics a start seeds its online estimators with.
const std::set<std::string>& cost_names() {
    static const std::set<std::string> n = {"txn_p50_ns", "txn_p95_ns", "copy_bytes_per_s", "lane_lost_ns", "abort_quiescent_ns"};
    return n;
}
const std::set<std::string>& prior_names() {
    static const std::set<std::string> n = {
        "heat_gap_max_ns", "heat_watermarked", "hot_set_k", "marginal_error_ppm", "marginal_observations",
        "drift_half_life_observations", "observation_rate_per_s", "observations_per_heat_delta", "tail_share_gain_ppm",
        "tail_lane_service_ns_per_s", "tail_lane_row_ns", "effect_rows_per_s", "effect_noise_max_ns", "effect_row_noise_ns",
        "effect_window_noise_ladder"};
    return n;
}
// Old-row keys that are not measurements and how each is carried; any other key stops the run (nothing is dropped silently).
const std::set<std::string>& meta_names() {
    static const std::set<std::string> n = {
        "plan_cache_key", "calibration_inputs", "measured_under", "source_plan_key", "source_engine_build",
        "record_schema_version", "calibration_kind", "calibration_key_fields", "source_revision", "run_id",
        "host_facts_digest", "layout", "objective", "seeded", "evidence", "absent"};
    return n;
}
bool complete_costs(const Json& costs) {
    for (const char* n : {"txn_p50_ns", "txn_p95_ns", "copy_bytes_per_s", "lane_lost_ns"})
        if (!costs.contains(n)) return false;
    return true;
}
size_t value_count(const Json& record) {
    size_t n = record.value("costs", Json::object()).size() + record.value("priors", Json::object()).size();
    for (const Json& h : record.value("history", Json::array())) n += value_count(h);
    return n;
}

// --- TOML text of the new form ---------------------------------------------------------------------------------------------
std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') { out += '\\'; out += char(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c == 0x7f) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); out += b; }
        else out += char(c);
    }
    return out + "\"";
}
std::string key_text(const std::string& k) {
    const bool bare = !k.empty() && std::all_of(k.begin(), k.end(), [](unsigned char c) { return std::isalnum(c) || c == '_' || c == '-'; });
    return bare ? k : quoted(k);
}
std::string inline_value(const Json& v) {
    if (v.is_string()) return quoted(v.get<std::string>());
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
    if (v.is_number_float()) { std::ostringstream o; o.precision(17); o << v.get<double>(); return o.str(); }
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size(); ++i) out += (i ? ", " : "") + inline_value(v[i]);
        return out + "]";
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it, first = false) out += (first ? "" : ", ") + key_text(it.key()) + " = " + inline_value(it.value());
        return out + "}";
    }
    fail("a null value cannot be written");
}
// A table: its scalars and arrays first, then nested tables as [path.key]; "history" is an array of tables.
void emit_table(std::string& out, const std::string& path, const Json& table, const std::vector<std::string>& first_keys = {}) {
    std::vector<std::string> order = first_keys;
    for (auto it = table.begin(); it != table.end(); ++it)
        if (std::find(order.begin(), order.end(), it.key()) == order.end()) order.push_back(it.key());
    for (const std::string& k : order)
        if (table.contains(k) && !table.at(k).is_object() && k != "history") out += key_text(k) + " = " + inline_value(table.at(k)) + "\n";
    for (const std::string& k : order) {
        if (!table.contains(k) || k == "history" || !table.at(k).is_object()) continue;
        out += "\n[" + path + "." + key_text(k) + "]\n";
        emit_table(out, path + "." + key_text(k), table.at(k));
    }
    if (table.contains("history"))
        for (const Json& h : table.at("history")) {
            out += "\n[[" + path + ".history]]\n";
            emit_table(out, path + ".history", h, {"seeded", "evidence"});
        }
}
// --- conversion --------------------------------------------------------------------------------------------------------------
Json arches(const Json& cards) {
    Json out = Json::array();
    for (const Json& c : cards) {
        if (!c.is_object() || !c.contains("arch") || !c.at("arch").is_string()) fail("a card without an arch in the stored identity");
        out.push_back({{"arch", c.at("arch")}});
    }
    return out;
}
bool is_new_form(const Json& row) { return row.contains("identity"); }

struct Converted {
    Json record;
    bool unmatched_model = false, unresolved = false, old = true;
    std::string old_key, layout;
    int order = 0;
};

Json parse_json_text(const Json& v, const std::string& what) {
    if (!v.is_string()) fail(what + " is not a string");
    Json parsed = Json::parse(v.get<std::string>(), nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) fail(what + " is not a JSON object");
    return parsed;
}

Converted convert_old_row(const Json& row, int order, const MigrateEnv& env) {
    Converted c;
    c.order = order;
    for (auto it = row.begin(); it != row.end(); ++it)
        if (!meta_names().count(it.key()) && !cost_names().count(it.key()) && !prior_names().count(it.key()))
            fail("a stored row has the field " + it.key() + ", which the converter does not know how to carry");
    for (const char* need : {"plan_cache_key", "layout", "objective", "seeded", "evidence"})
        if (!row.contains(need) || !row.at(need).is_string()) fail(std::string("a stored row lacks ") + need);
    c.old_key = row.at("plan_cache_key").get<std::string>();
    c.layout = row.at("layout").get<std::string>();
    Json rec = {{"kind", "radiance.live_policy"}, {"layout", c.layout}, {"objective", row.at("objective")},
                {"seeded", row.at("seeded")}, {"evidence", row.at("evidence")}};
    Json costs = Json::object(), priors = Json::object(), costs_absent = Json::object(), priors_absent = Json::object();
    for (auto it = row.begin(); it != row.end(); ++it) {
        if (cost_names().count(it.key())) costs[it.key()] = it.value();
        else if (prior_names().count(it.key())) priors[it.key()] = it.value();
    }
    if (row.contains("absent")) {
        if (!row.at("absent").is_object()) fail("a stored row's absent is not a table");
        for (auto it = row.at("absent").begin(); it != row.at("absent").end(); ++it) {
            if (cost_names().count(it.key())) costs_absent[it.key()] = it.value();
            else if (prior_names().count(it.key())) priors_absent[it.key()] = it.value();
            else fail("a stored row has an absent reason for " + it.key() + ", which the converter does not know how to carry");
        }
    }
    Json prov = Json::object();
    prov["converted"] = env.date + ": from the stored form with plan_cache_key " + c.old_key + "; values unchanged";
    prov["previous_keys"] = Json::array({c.old_key});
    Json under = Json::object();
    Json identity = Json::object();
    if (row.contains("calibration_inputs")) {
        Json in = parse_json_text(row.at("calibration_inputs"), "calibration_inputs");
        if (!in.contains("engine_cards") || !in.contains("helper_cards") || !in.contains("model") || !in.at("model").is_string())
            fail("calibration_inputs of " + c.old_key + " lacks engine_cards, helper_cards or model");
        identity["engine_cards"] = arches(in.at("engine_cards"));
        identity["helper_cards"] = arches(in.at("helper_cards"));
        const std::string digest = in.at("model").get<std::string>();
        const auto name = env.model_names.find(digest);
        c.unmatched_model = name == env.model_names.end();
        identity["model"] = c.unmatched_model ? digest : name->second;
        if (c.unmatched_model) prov["notes"] = "unmatched model: no known model has the container digest " + digest + "; the digest text is kept as the model";
        if (row.contains("measured_under")) under = parse_json_text(row.at("measured_under"), "measured_under");
        else { under = in; under.erase("model"); under.erase("policy_key_version"); }
        under["container_digest_text"] = digest;
        under.erase("model");
        under.erase("policy_key_version");
        if (in.contains("policy_key_version")) prov["previous_identity_form"] = "policy_key_version " + in.at("policy_key_version").dump();
    } else {
        c.unresolved = true;   // resolved from the layout name by the caller when another row of this store states it
    }
    if (under.contains("power_profile") && under.at("power_profile").is_string()) {
        const std::string p = under.at("power_profile").get<std::string>();
        const size_t at = p.find('@');
        if (at != std::string::npos) {
            under["power_profile"] = p.substr(0, at);
            under["power_settings_digest_text"] = p.substr(at + 1);
        }
    }
    auto text_of = [&](const char* k) { return row.contains(k) && row.at(k).is_string() ? row.at(k).get<std::string>() : std::string(); };
    std::string measured;
    if (!text_of("source_plan_key").empty()) measured += "stored plan " + text_of("source_plan_key");
    if (!text_of("source_engine_build").empty()) measured += std::string(measured.empty() ? "" : ", ") + "engine build " + text_of("source_engine_build");
    if (!measured.empty()) prov["measured_with"] = measured;
    for (const char* k : {"source_plan_key", "source_engine_build", "source_revision"})
        if (!text_of(k).empty()) prov[k] = text_of(k);
    if (!text_of("run_id").empty()) prov["run_id"] = text_of("run_id");
    if (!text_of("host_facts_digest").empty()) prov["host_facts_digest_text"] = text_of("host_facts_digest");
    rec["identity"] = identity;
    if (!under.empty()) rec["measured_under"] = under;
    rec["provenance"] = prov;
    rec["costs"] = costs;
    if (!costs_absent.empty()) rec["costs_absent"] = costs_absent;
    rec["priors"] = priors;
    if (!priors_absent.empty()) rec["priors_absent"] = priors_absent;
    c.record = std::move(rec);
    return c;
}

// An entry of a record's `history`: the measurement whole, never the identity.
Json as_history(const Json& record) {
    Json h = Json::object();
    for (const char* k : {"seeded", "evidence", "measured_under", "provenance", "costs", "costs_absent", "priors", "priors_absent"})
        if (record.contains(k)) h[k] = record.at(k);
    return h;
}
}  // namespace

bool live_policy_is_cost(const std::string& name) { return cost_names().count(name) != 0; }

std::string live_policy_store_text(const std::vector<Json>& records) {
    std::string out = "# live-policy calibration store\nschema_version = 1\n";
    for (const Json& r : records) {
        out += "\n[[live_policy_record]]\n";
        emit_table(out, "live_policy_record", r, {"kind", "layout", "objective", "seeded", "evidence"});
    }
    return out;
}

MigrateResult migrate_live_policy_store(const std::string& text, const std::string& where, const MigrateEnv& env) {
    const Json root = toml_text_to_json(text, where);
    if (!root.is_object()) fail(where + ": not a store");
    for (auto it = root.begin(); it != root.end(); ++it)
        if (it.key() != "live_policy_record" && it.key() != "entry" && it.key() != "schema_version")
            fail(where + ": unknown key " + it.key());
    if (root.contains("entry")) fail(where + ": has [[entry]] rows; migrate a live-policy store, whose resource entries live in their own file");
    MigrateResult result;
    result.text = text;
    if (!root.contains("live_policy_record")) return result;
    if (!root.at("live_policy_record").is_array()) fail(where + ": live_policy_record must be an array of tables");

    std::vector<Converted> items;
    bool any_old = false;
    int order = 0;
    for (const Json& row : root.at("live_policy_record")) {
        if (!row.is_object()) fail(where + ": a live_policy_record is not a table");
        Converted c;
        if (is_new_form(row)) { c.record = row; c.old = false; c.order = order++; c.layout = row.value("layout", std::string()); }
        else { c = convert_old_row(row, order++, env); any_old = true; }
        for (const char* v : {"costs", "priors"})
            result.values_in += row.value(v, Json::object()).size();
        if (c.old) result.values_in += c.record.value("costs", Json::object()).size() + c.record.value("priors", Json::object()).size() -
                                       row.value("costs", Json::object()).size() - row.value("priors", Json::object()).size();
        items.push_back(std::move(c));
    }
    if (!any_old) {
        result.values_in = 0;
        return result;   // nothing to migrate: the store is already in the new form
    }
    // A row with no identity of its own (only its key's hash) takes the identity of its layout name.
    for (Converted& c : items) {
        if (!c.unresolved) continue;
        const auto found = env.layout_identities.find(c.layout);
        if (found != env.layout_identities.end()) {
            c.record["identity"] = found->second;
            c.record["provenance"]["notes"] = "identity resolved from layout name " + c.layout + " at conversion";
            c.unresolved = false;
        } else {
            c.record["identity"] = {{"unresolved", c.old_key}};
            c.record["provenance"]["notes"] = "no identity: the layout " + c.layout + " was not found at conversion; bind it by editing identity";
        }
    }
    // One record an identity: the newest complete measurement is the active one, the others are its history.
    std::map<std::string, std::vector<size_t>> groups;
    std::vector<std::string> group_order;
    for (size_t i = 0; i < items.size(); ++i) {
        const std::string key = items[i].record.at("identity").dump();
        if (!groups.count(key)) group_order.push_back(key);
        groups[key].push_back(i);
    }
    std::vector<Json> out;
    std::vector<MigrateRow> report(items.size());
    for (const std::string& key : group_order) {
        auto members = groups[key];
        auto rank = [&](size_t i) {
            const Json& r = items[i].record;
            return std::make_tuple(complete_costs(r.value("costs", Json::object())), r.value("seeded", std::string()),
                                   r.value("priors", Json::object()).size(), items[i].order);
        };
        const size_t active = *std::max_element(members.begin(), members.end(), [&](size_t a, size_t b) { return rank(a) < rank(b); });
        Json record = items[active].record;
        Json history = record.value("history", Json::array());
        record.erase("history");
        for (size_t i : members) {
            if (i == active) continue;
            history.push_back(as_history(items[i].record));
            for (const Json& h : items[i].record.value("history", Json::array())) history.push_back(h);
        }
        std::stable_sort(history.begin(), history.end(), [](const Json& a, const Json& b) { return a.value("seeded", "") < b.value("seeded", ""); });
        if (!history.empty()) record["history"] = history;
        for (size_t i : members) {
            MigrateRow& row = report[i];
            row.old_key = items[i].old ? items[i].old_key : "(new form)";
            row.identity = policy_identity_text(items[i].record.at("identity"));
            row.placement = !items[i].old ? "unchanged" : i == active ? "active" : "history";
            row.unmatched_model = items[i].unmatched_model;
            row.unresolved = items[i].record.at("identity").contains("unresolved");
            row.values = items[i].record.value("costs", Json::object()).size() + items[i].record.value("priors", Json::object()).size();
        }
        out.push_back(std::move(record));
    }
    result.rows = std::move(report);
    result.text = live_policy_store_text(out);
    result.changed = true;
    for (const Json& r : out) result.values_out += value_count(r);
    // Read the result back and require it to be what was intended.
    const Json back = toml_text_to_json(result.text, where + " (converted)");
    if (!back.contains("live_policy_record") || back.at("live_policy_record").size() != out.size()) fail("the converted store does not read back");
    for (size_t i = 0; i < out.size(); ++i)
        if (back.at("live_policy_record")[i] != out[i]) fail("the converted store does not read back to what was intended (record " + std::to_string(i) + ")");
    if (result.values_in != result.values_out)
        fail("the converted store carries " + std::to_string(result.values_out) + " measured values; the stored rows carried " + std::to_string(result.values_in));
    return result;
}

std::vector<std::string> migrate_live_policy_file(const std::string& store, const MigrateEnv& env, bool dry_run) {
    if (!fs::is_regular_file(store) || fs::is_symlink(store)) fail("missing or unsafe store " + store);
    std::ifstream in(store, std::ios::binary);
    std::ostringstream text;
    text << in.rdbuf();
    const MigrateResult result = migrate_live_policy_store(text.str(), store, env);
    std::vector<std::string> report;
    for (const MigrateRow& r : result.rows)
        report.push_back(r.old_key + "  " + r.identity + "  " + r.placement + (r.unmatched_model ? "  unmatched model" : "") +
                         (r.unresolved ? "  unresolved identity" : "") + "  " + std::to_string(r.values) + " values");
    if (!result.changed) { report.push_back("nothing to migrate: " + store + " is already in the new form"); return report; }
    report.push_back("measured values: " + std::to_string(result.values_in) + " stored, " + std::to_string(result.values_out) + " carried");
    if (dry_run) { report.push_back("dry run: " + store + " not changed"); return report; }
    fs::path backup = store + ".pre-migrate-" + env.date;
    for (int n = 2; fs::exists(backup); ++n) backup = store + ".pre-migrate-" + env.date + "-" + std::to_string(n);
    fs::copy_file(store, backup, fs::copy_options::none);
    fs::permissions(backup, fs::perms::owner_read | fs::perms::group_read | fs::perms::others_read, fs::perm_options::replace);
    const fs::path temp = store + ".tmp." + std::to_string(::getpid());
    try {
        {
            std::ofstream out(temp, std::ios::binary | std::ios::trunc);
            if (!out) fail("cannot create " + temp.string());
            out << result.text;
            out.flush();
            if (!out) fail("cannot write " + temp.string());
        }
        const int fd = ::open(temp.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0 || ::fsync(fd) != 0) { if (fd >= 0) ::close(fd); fail("cannot sync " + temp.string()); }
        ::close(fd);
        fs::permissions(temp, fs::status(store).permissions());
        fs::rename(temp, store);
    } catch (...) {
        std::error_code ec;
        fs::remove(temp, ec);
        throw;
    }
    report.push_back("backup: " + backup.string() + " (read-only); wrote " + store);
    return report;
}

}  // namespace bc::serving

// The calibration store converter on the two production fixtures: every stored value is carried, identities are the card arches
// and model, nothing is dropped, the backup is the read-only original and a second run changes nothing.
#include "live_policy_migrate.h"
#include "calibration.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <unistd.h>

namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using namespace bc::serving;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) { std::cerr << "live policy migrate FAIL: " << what << "\n"; ++failures; }
}
std::string read(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}
// Every stored measured value of one old row, by name.
Json measured(const Json& row) {
    static const char* const meta[] = {"plan_cache_key", "calibration_inputs", "measured_under", "source_plan_key", "source_engine_build",
                                       "record_schema_version", "calibration_kind", "calibration_key_fields", "source_revision",
                                       "run_id", "host_facts_digest", "layout", "objective", "seeded", "evidence", "absent"};
    Json out = row;
    for (const char* k : meta) out.erase(k);
    return out;
}
// The entry (a record or one of its history items) that was converted from the old key.
const Json* entry_for(const Json& records, const std::string& key) {
    for (const Json& r : records) {
        if (r.at("provenance").at("previous_keys")[0] == key) return &r;
        if (r.contains("history"))
            for (const Json& h : r.at("history"))
                if (h.at("provenance").at("previous_keys")[0] == key) return &h;
    }
    return nullptr;
}
void every_value_carried(const Json& before, const Json& after, const std::string& fixture) {
    for (const Json& row : before.at("live_policy_record")) {
        const std::string key = row.at("plan_cache_key");
        const Json* e = entry_for(after.at("live_policy_record"), key);
        check(e, fixture + ": the row " + key + " is present");
        if (!e) continue;
        Json got = e->value("costs", Json::object());
        got.update(e->value("priors", Json::object()));
        check(got == measured(row), fixture + ": every measured value of " + key + " is unchanged");
        Json absent = e->value("costs_absent", Json::object());
        absent.update(e->value("priors_absent", Json::object()));
        check(absent == row.value("absent", Json::object()), fixture + ": the absent reasons of " + key + " are carried");
    }
}
}  // namespace

int main() {
    const fs::path fixtures = fs::path(BC_CALIBRATION_FIXTURES);
    MigrateEnv env;
    env.date = "2026-12-15";
    const Json cards = {{"engine_cards", Json::array({{{"arch", "gfx1201"}}})},
                        {"helper_cards", Json::array({{{"arch", "gfx1100"}}, {{"arch", "gfx1100"}}, {{"arch", "gfx1030"}}})}};
    // The fixtures' stored model digests, all given one name.
    for (const std::string name : {"production-2026-11-20.toml", "production-2026-11-19-with-hash-only.toml"}) {
        const Json store = toml_text_to_json(read(fixtures / name), name);
        for (const Json& row : store.at("live_policy_record"))
            if (row.contains("calibration_inputs"))
                env.model_names[Json::parse(row.at("calibration_inputs").get<std::string>()).at("model").get<std::string>()] = "test-model";
    }
    env.layout_identities["flashnext-4gpu"] = cards;
    env.layout_identities["flashnext-4gpu"]["model"] = "test-model";
    for (const std::string name : {"production-2026-11-20.toml", "production-2026-11-19-with-hash-only.toml"}) {
        const std::string text = read(fixtures / name);
        const auto result = migrate_live_policy_store(text, name, env);
        check(result.changed && result.values_in == result.values_out && result.values_in > 0, name + ": converted with every value");
        const Json before = toml_text_to_json(text, name), after = toml_text_to_json(result.text, name);
        every_value_carried(before, after, name);
        const auto again = migrate_live_policy_store(result.text, name, env);
        check(!again.changed && again.text == result.text, name + ": a second run changes nothing");
    }
    {
        const std::string text = read(fixtures / "production-2026-11-20.toml");
        const auto r = migrate_live_policy_store(text, "november", env);
        const Json rec = toml_text_to_json(r.text, "november").at("live_policy_record")[0];
        check(rec.at("identity").at("engine_cards").size() == 1 && rec.at("identity").at("helper_cards").size() == 3 &&
                  rec.at("identity").at("model") == "test-model", "the November row's identity is its cards and model");
        check(rec.at("costs_absent").contains("abort_quiescent_ns"), "the absent abort cost stays a cost");
        // The committed converted fixture (the platform reader's test input) is what the converter writes today.
        check(r.text == read(fixtures / "production-2026-11-20.migrated.toml"), "the committed converted fixture is current");
        MigrateEnv none = env;
        none.model_names.clear();
        const auto u = migrate_live_policy_store(text, "unmatched", none);
        check(u.rows.size() == 1 && u.rows[0].unmatched_model && u.values_in == u.values_out, "an unknown model digest is kept and reported");
    }
    {
        const auto r = migrate_live_policy_store(read(fixtures / "production-2026-11-19-with-hash-only.toml"), "hash", env);
        size_t active = 0, unresolved = 0;
        for (const auto& row : r.rows) { active += row.placement == "active"; unresolved += row.unresolved; }
        check(r.rows.size() == 7, "all seven rows are reported");
        check(unresolved == 2, "the two rows of the unknown layout are kept unresolved");
        check(active == 3, "one active record for the resolved identity and one for each unresolved row");
    }
    {
        const fs::path dir = fs::temp_directory_path() / ("bc-migrate-" + std::to_string(::getpid()));
        fs::create_directories(dir);
        const fs::path store = dir / "store.toml";
        const std::string original = read(fixtures / "production-2026-11-20.toml");
        std::ofstream(store, std::ios::binary) << original;
        migrate_live_policy_file(store.string(), env, true);
        check(read(store) == original && std::distance(fs::directory_iterator(dir), fs::directory_iterator{}) == 1, "a dry run writes nothing");
        migrate_live_policy_file(store.string(), env, false);
        const fs::path backup = store.string() + ".pre-migrate-2026-12-15";
        check(read(backup) == original, "the backup is the original");
        check((fs::status(backup).permissions() & fs::perms::owner_write) == fs::perms::none, "the backup is read-only");
        const std::string converted = read(store);
        migrate_live_policy_file(store.string(), env, false);
        check(read(store) == converted && !fs::exists(backup.string() + "-2"), "a second run of the command writes nothing");
        std::ofstream(store, std::ios::binary | std::ios::trunc) << "[[live_policy_record]]\nplan_cache_key = \"x\"\nsurprise = 1\n";
        const std::string odd = read(store);
        bool threw = false;
        try { migrate_live_policy_file(store.string(), env, false); } catch (const std::exception&) { threw = true; }
        check(threw && read(store) == odd, "an unknown field stops the run and the store is left alone");
        fs::remove_all(dir);
    }
    if (failures) return 1;
    std::cout << "bc_live_policy_migrate_test: ok\n";
    return 0;
}

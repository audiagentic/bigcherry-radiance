#include "live_policy_ingest.h"
#include "calibration.h"
#include "live_policy.h"
#include "live_policy_migrate.h"
#include "plan_cache.h"
#include <cassert>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
namespace sv = bc::serving;
using Json = nlohmann::json;

// The identity every ingested record is stored under; a variant changes the model.
static const Json kIdentity = {{"engine_cards", Json::array()}, {"helper_cards", Json::array()}, {"model", "test-model"}};
static const Json kUnder = {{"layout", "flashnext-4gpu"}, {"objective", "balanced"}, {"power_profile", "stock"},
                            {"histogram_period_s", 1}};
static Json identity_named(const std::string& model) { Json s = kIdentity; s["model"] = model; return s; }
static sv::LivePolicyProvenance provenance() {
    return sv::LivePolicyProvenance{std::string(64, '1'), std::string(64, '2'),
                                    "revision-test", "run-abc", std::string(64, '3'), kUnder};
}
static std::string slurp(const fs::path& p) {
    std::ifstream in(p);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
static Json store_json(const fs::path& p) { return sv::toml_text_to_json(slurp(p), "store"); }
static void log_line(const fs::path& path, const Json& row) {
    std::ofstream out(path);
    assert(out);
    out << "helper: started\nRHP16_CALIBRATION_JSON " << row.dump() << "\n";
}
static bool refused(const fs::path& log, const fs::path& cache,
                    const std::string& key, const std::string& layout,
                    const std::string& objective, const Json& identity) {
    try { sv::ingest_live_policy_record(log, cache, key, layout, objective, identity, provenance()); }
    catch (const std::runtime_error&) { return true; }
    return false;
}
int main() {
    const fs::path dir = fs::temp_directory_path() / ("bc-rhp16-ingest-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const fs::path log = dir / "worker.log", cache = dir / "calibration.toml";
    const std::string key(64, 'a');
    {   // `bc-serve calibrate` starts from a zero-byte store: the strict reader refuses it until the empty-store header is written, and a store with content is left alone.
        const fs::path fresh = dir / "fresh.toml";
        { std::ofstream(fresh).flush(); }
        // Serving never refuses on it (the empty file is reported and the seeds apply); the writer's reader below is the strict one.
        assert(!sv::Calibration::standard(fresh).problems().empty());
        sv::seed_empty_calibration_store(fresh);
        assert(!sv::read_live_policy_record(fresh, kIdentity));   // no record
        assert(sv::Calibration::standard(fresh).problems().empty());   // and the cache reads clean now
        const std::string seeded = [&] { std::ifstream in(fresh); return std::string(std::istreambuf_iterator<char>(in), {}); }();
        assert(seeded == sv::kEmptyCalibrationStore);
        sv::seed_empty_calibration_store(fresh);            // a second call changes nothing
        assert((std::ifstream(fresh).peek(), fs::file_size(fresh) == seeded.size()));
        sv::seed_empty_calibration_store(dir / "absent.toml");   // an absent path is not created here
        assert(!fs::exists(dir / "absent.toml"));
    }
    // The exact policy-live-9 golden inputs: run them through the serializer,
    // reader and original derivation, not a second implementation.
    Json m = {
        {"txn_p50_ns",1770000000ull}, {"txn_p95_ns",2720000000ull},
        {"copy_bytes_per_s",160000000ull}, {"heat_gap_max_ns",5040000000ull},
        {"heat_watermarked",0},
        {"hot_set_k",5931}, {"marginal_error_ppm",23000},
        {"marginal_observations",3}, {"drift_half_life_observations",59000000},
        {"observation_rate_per_s",10000000},
        {"tail_share_gain_ppm",45000}, {"tail_lane_service_ns_per_s",750000000},
        {"tail_lane_row_ns",22222222},
        {"lane_lost_ns",100000000}, {"effect_rows_per_s",64},
        {"effect_noise_max_ns",2500000},
        {"effect_row_noise_ns",1550000},
        {"effect_window_noise_ladder",Json::array({
            Json::array({uint64_t(8),uint64_t(80000)}),
            Json::array({uint64_t(16),uint64_t(40000)}),
            Json::array({uint64_t(32),uint64_t(16000)}),
            Json::array({uint64_t(64),uint64_t(10000)})})},
        {"abort_quiescent_ns",1500000000ull}
    };
    Json row = {{"plan_cache_key",key}, {"layout","flashnext-4gpu"},
                {"objective","balanced"}, {"seeded","2026-11-05"},
                {"evidence","policy-live-9 measured plus synthetic effect/lanes/drift"},
                {"measurements",m}, {"absent",Json::object()}};
    log_line(log, row);
    // The helper logs the plan key it measured under; the record is stored under the layout identity.
    sv::ingest_live_policy_record(log, cache, key, "flashnext-4gpu", "balanced", kIdentity, provenance());
    const auto rec = sv::read_live_policy_record(cache, kIdentity);
    assert(!sv::read_live_policy_record(cache, identity_named("other")));
    assert(rec && sv::live_policy_record_complete(*rec) && rec->identity == kIdentity);
    assert(rec->measured_under == kUnder);   // provenance, never matched
    assert(rec->provenance.at("run_id") == "run-abc" && rec->provenance.at("source_revision") == "revision-test");
    assert(rec->provenance.at("source_plan_key") == std::string(64, '1') &&
           rec->provenance.at("source_engine_build") == std::string(64, '2'));
    assert(rec->provenance.at("host_facts_digest_text") == std::string(64, '3'));
    const Json stored = store_json(cache).at("live_policy_record")[0];
    assert(stored.at("kind") == "radiance.live_policy" && stored.at("costs").size() == 5 && stored.at("priors").size() == 14);
    assert(!stored.contains("history"));
    // Calib12: effect-only quantities absent, but all planner inputs
    // survived JSON -> strict ingest -> TOML -> strict reader.
    auto structural=row;
    for (const char* name : {"effect_rows_per_s","effect_noise_max_ns",
                             "effect_row_noise_ns","effect_window_noise_ladder"}) {
        structural["measurements"].erase(name);
        structural["absent"][name]="tail large lane has no peer reference on this layout";
    }
    log_line(log,structural);
    const fs::path structural_store=dir/"structural-effect-off.toml";
    const Json structural_identity = identity_named("structural");
    sv::ingest_live_policy_record(log,structural_store,key,
                                  "flashnext-4gpu","balanced",structural_identity,provenance());
    const auto structural_read=sv::read_live_policy_record(structural_store,structural_identity);
    assert(structural_read && sv::live_policy_record_complete(*structural_read));
    assert(structural_read->absent.at("effect_window_noise_ladder") ==
           "tail large lane has no peer reference on this layout");
    const auto structural_policy=sv::derive_live_policy(
        *structural_read,sv::Calibration::standard(structural_store),
        {"","flashnext-4gpu","balanced"},2500000,{1000000000,1000000000});
    assert(structural_policy.policy.at("effect_gate")==false);
    assert(structural_policy.policy.at("max_moves")==174);
    assert(structural_policy.provenance.at(
        "/spec/handoff/placement/live_policy/effect_gate").at("source")
        .get<std::string>().find("tail large lane has no peer reference")!=std::string::npos);
    log_line(log,row);
    // A previous-schema absolute share-change measurement must not be
    // silently imported or accepted as a future policy input.
    auto obsolete = row;
    obsolete["measurements"]["tail_share_noise_ppm"] = 224359;
    log_line(log,obsolete);
    assert(refused(log,dir/"obsolete-tail-noise.toml",key,
                   "flashnext-4gpu","balanced",kIdentity));
    log_line(log,row);
    assert(rec->measurements.at("effect_window_noise_ladder").size()==4);
    assert(rec->measurements.at("heat_watermarked") == 0);
    auto invalid_ladder=row;
    invalid_ladder["measurements"]["effect_window_noise_ladder"]=Json::array({
        Json::array({uint64_t(32),uint64_t(20000)}),
        Json::array({uint64_t(16),uint64_t(10000)}),
        Json::array({uint64_t(64),uint64_t(5000)})});
    log_line(log,invalid_ladder);
    assert(refused(log,dir/"bad-window-order.toml",key,"flashnext-4gpu","balanced",kIdentity));
    log_line(log,row);
    const auto d = sv::derive_live_policy(*rec, sv::Calibration::standard(cache),
                                          {"", "flashnext-4gpu", "balanced"},
                                          2500000, {1000000000,1000000000});
    assert(d.policy.at("cadence_ns") == 2720000000ull+
           d.policy.at("effect_min_quiet_windows").get<uint64_t>()*
           ((d.policy.at("effect_window_samples").get<uint64_t>()*1000000000ull+63)/64));
    assert(d.policy.at("max_moves") == 174);
    assert(d.policy.at("min_residency_ns") == 83555555556ull);
    assert(d.policy.at("accept_unwatermarked_heat") == true);
    row["measurements"]["heat_watermarked"] = 1;
    log_line(log,row);
    const fs::path watermarked_store = dir / "watermarked.toml";
    sv::ingest_live_policy_record(log,watermarked_store,key,"flashnext-4gpu","balanced",kIdentity,provenance());
    auto with_mark = sv::read_live_policy_record(watermarked_store,kIdentity);
    assert(with_mark && with_mark->measurements.at("heat_watermarked") == 1);
    assert(!sv::derive_live_policy(*with_mark,sv::Calibration::standard(watermarked_store),
            {"","flashnext-4gpu","balanced"},2500000,{1000000000,1000000000})
            .policy.at("accept_unwatermarked_heat").get<bool>());
    row["measurements"]["heat_watermarked"] = 2;
    log_line(log,row);
    assert(refused(log,dir/"bad-mark.toml",key,"flashnext-4gpu","balanced",kIdentity));
    row["measurements"]["heat_watermarked"] = 0;
    log_line(log,row);
    const std::string original = slurp(cache);
    assert(refused(log,cache,key,"flashnext-4gpu","balanced",Json())); // no identity: nothing is stored
    assert(refused(log,cache,std::string(64,'b'),"flashnext-4gpu","balanced",kIdentity));
    assert(refused(log,cache,key,"other-layout","balanced",kIdentity));
    assert(refused(log,cache,key,"flashnext-4gpu","latency",kIdentity));
    assert(slurp(cache) == original);
    {   // A second measurement of the identity becomes the active one; the first moves to its history, whole.
        const Json first = store_json(cache).at("live_policy_record")[0];
        Json newer = row;
        newer["seeded"] = "2026-12-01";
        newer["measurements"]["txn_p50_ns"] = 1600000000ull;
        log_line(log, newer);
        sv::ingest_live_policy_record(log,cache,key,"flashnext-4gpu","balanced",kIdentity,provenance());
        Json records = store_json(cache).at("live_policy_record");
        assert(records.size() == 1 && records[0].at("costs").at("txn_p50_ns") == 1600000000ull);
        assert(records[0].at("history").size() == 1);
        for (const char* part : {"seeded", "evidence", "measured_under", "provenance", "costs", "priors"})
            assert(records[0].at("history")[0].at(part) == first.at(part));
        // A partial measurement never displaces a complete one: it is kept in the history.
        Json part = row;
        part["seeded"] = "2026-12-02";
        part["measurements"].erase("copy_bytes_per_s");
        part["absent"]["copy_bytes_per_s"] = "no per-helper throughput hook";
        log_line(log, part);
        sv::ingest_live_policy_record(log,cache,key,"flashnext-4gpu","balanced",kIdentity,provenance());
        records = store_json(cache).at("live_policy_record");
        assert(records.size() == 1 && records[0].at("seeded") == "2026-12-01" && records[0].at("history").size() == 2);
        assert(records[0].at("history")[1].at("costs_absent").at("copy_bytes_per_s") == "no per-helper throughput hook");
        assert(sv::live_policy_record_complete(*sv::read_live_policy_record(cache, kIdentity)));
    }
    { std::ofstream out(log); out << "RHP16_CALIBRATION_JSON not-json\n"; }
    assert(refused(log,dir/"bad.toml",key,"flashnext-4gpu","balanced",kIdentity));
    // Missing a quantity is explicit, accepted and remains uncalibrated.
    row["plan_cache_key"] = std::string(64, 'c');
    row["measurements"].erase("copy_bytes_per_s");
    row["absent"]["copy_bytes_per_s"] = "no per-helper throughput hook";
    log_line(log, row);
    const fs::path partial_cache = dir / "partial.toml";
    const Json partial_identity = identity_named("partial");
    sv::ingest_live_policy_record(log, partial_cache, std::string(64,'c'), "flashnext-4gpu", "balanced", partial_identity,
                                  provenance());
    const auto partial = sv::read_live_policy_record(partial_cache, partial_identity);
    assert(partial && !sv::live_policy_record_complete(*partial));
    assert(partial->absent.at("copy_bytes_per_s") == "no per-helper throughput hook");
    row["absent"].erase("copy_bytes_per_s");
    log_line(log, row);
    assert(refused(log,dir/"missing-reason.toml",std::string(64,'c'),"flashnext-4gpu","balanced",kIdentity));
    // A store in the old form is not written and not touched; converted, it takes a new record and keeps every old one.
    {
        const fs::path old_store = dir / "old-store.toml";
        fs::copy_file(BC_CALIBRATION_HASH_ONLY_FIXTURE, old_store);
        const std::string before = slurp(old_store);
        row["plan_cache_key"] = key;
        row["measurements"]["copy_bytes_per_s"] = 160000000ull;
        log_line(log, row);
        std::string refusal;
        try { sv::ingest_live_policy_record(log, old_store, key, "flashnext-4gpu", "balanced", kIdentity, provenance()); }
        catch (const std::runtime_error& e) { refusal = e.what(); }
        assert(refusal.find("calibration-migrate --store " + old_store.string()) != std::string::npos && slurp(old_store) == before);
        sv::MigrateEnv env;
        env.date = "2026-12-15";
        std::ofstream(old_store, std::ios::trunc) << sv::migrate_live_policy_store(before, "old", env).text;
        const Json converted = store_json(old_store).at("live_policy_record");
        sv::ingest_live_policy_record(log, old_store, key, "flashnext-4gpu", "balanced", kIdentity, provenance());
        const Json after = store_json(old_store).at("live_policy_record");
        assert(after.size() == converted.size() + 1);
        for (size_t i = 0; i < converted.size(); ++i) assert(after[i] == converted[i]);
    }
    fs::remove_all(dir);
}

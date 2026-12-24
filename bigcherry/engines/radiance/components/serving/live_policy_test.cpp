#include "live_policy.h"
#include "live_policy_migrate.h"
#include "plan_cache.h"
#include "manifest_writer.h"
#include "experts.h"
#include "calibration.h"

#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include "../moe-remote/worker_policy_effect.h"
#include "../moe-remote/worker_policy_config.h"
#include "../moe-remote/worker_policy_input.h"
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <tuple>
#include <string>

namespace fs = std::filesystem;
namespace sv = bc::serving;
using Json = nlohmann::json;

// The production store as the converter writes it.
static fs::path converted_production() {
    static const fs::path out = [] {
        std::ifstream in(BC_CALIBRATION_PRODUCTION_FIXTURE);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        sv::MigrateEnv env;
        env.date = "2026-12-15";
        const fs::path file = fs::temp_directory_path() / "production-2026-11-20.migrated.toml";
        std::ofstream(file) << sv::migrate_live_policy_store(text, "production", env).text;
        return file;
    }();
    return out;
}
// PARITY: every derivation this test makes, policy and provenance, byte for byte, against the output the
// pre-extraction serving implementation produced for the same recorded inputs (golden/live_policy_derive.golden).
static std::string g_derive_trace;
static sv::DerivedLivePolicy derive_logged(const sv::LivePolicyRecord& record, const sv::Calibration& cal,
                                           const sv::CalibrationMatch& match, uint64_t stride,
                                           const std::vector<uint64_t>& budgets) {
    auto out = sv::derive_live_policy(record, cal, match, stride, budgets);
    g_derive_trace += "case " + std::to_string(std::count(g_derive_trace.begin(), g_derive_trace.end(), '#')) + "#\n" +
                      out.policy.dump() + "\n" + out.provenance.dump() + "\n";
    return out;
}
static bool g_write_derive_golden = false; // --write-derive-golden regenerates the golden instead of comparing

static void check_derive_parity() {
    {   // The verbatim native production record (2026-11-20 store) through the same derivation.
        const fs::path store = converted_production();
        const auto converted = sv::toml_text_to_json([&] { std::ifstream in(store);
            return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()); }(), "converted");
        const Json identity = converted.at("live_policy_record")[0].at("identity");
        const auto prod = sv::read_live_policy_record(store, identity);
        assert(prod);
        derive_logged(*prod, sv::Calibration::standard(store),
                      {"", "flashnext-4gpu", "balanced"}, 2500000, {1000000000, 1000000000});
    }
    std::ifstream in(BC_LIVE_POLICY_DERIVE_GOLDEN);
    if (g_write_derive_golden) {
        std::ofstream(BC_LIVE_POLICY_DERIVE_GOLDEN, std::ios::binary) << g_derive_trace;
        return;
    }
    assert(in);
    const std::string golden((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    assert(golden == g_derive_trace);
}


// Fixture writer for the future helper's step-4 calibration store. The transaction,
// copy, heat gap, marginal error and hot-set readings are from policy-live-9;
// the effect, lane and drift quantities NOT measured there are synthetic test data.
// The identity a stored record is found by; the tag changes the model, so each tag is its own record.
static Json identity_for(char tag) {
    return Json{{"model", std::string("test-model-") + tag}, {"engine_cards", Json::array()}, {"helper_cards", Json::array()}};
}
// One record written with dotted keys, so a line appended to it lands at the record's own level or names its table.
static std::string fixture(char tag, bool malformed = false) {
    return "schema_version = 1\n"
           "[[live_policy_record]]\n"
           "kind = \"radiance.live_policy\"\n"
           "layout = \"flashnext-4gpu\"\n"
           "objective = \"balanced\"\n"
           "seeded = \"2026-11-05\"\n"
           "evidence = \"policy-live-9 measured timings, copy, gap, marginal error; supplemental synthetic effect/lanes/drift\"\n"
           "identity.model = \"test-model-" + std::string(1, tag) + "\"\n"
           "identity.engine_cards = []\n"
           "identity.helper_cards = []\n"
           "measured_under.histogram_period_s = 1\n"
           "measured_under.power_profile = \"stock\"\n"
           "costs.txn_p50_ns = 1770000000\n"
           "costs.txn_p95_ns = 2720000000\n"
           "costs.copy_bytes_per_s = 160000000\n"
           "costs.lane_lost_ns = 100000000\n"
           "costs.abort_quiescent_ns = 1500000000\n"
           "priors.heat_gap_max_ns = 5040000000\n"
           "priors.heat_watermarked = 0\n"
           "priors.hot_set_k = 5931\n"
           "priors.marginal_error_ppm = 23000\n"
           "priors.marginal_observations = 3\n"
           "priors.drift_half_life_observations = 59000000\n"
           "priors.observation_rate_per_s = 10000000\n"
           "priors.tail_share_gain_ppm = 45000\n"
           "priors.tail_lane_service_ns_per_s = 750000000\n"
           "priors.tail_lane_row_ns = 22222222\n"
           "priors.effect_rows_per_s = 64\n"
           "priors.effect_noise_max_ns = 2500000\n"
           "priors.effect_row_noise_ns = 1550000\n"
           "priors.effect_window_noise_ladder = [[8, 80000], [16, 40000], [32, 16000], [64, 10000], [128, 8000]]\n" +
           (malformed ? "unexpected_guess = 42\n" : "");
}
// The fixture as a row of the form stored before the identity: keyed by a hash, its values at the top level.
static std::string old_form_row() {
    return "[[live_policy_record]]\nplan_cache_key = \"" + std::string(64, 'e') + "\"\nrecord_schema_version = 2\n"
           "layout = \"flashnext-4gpu\"\nobjective = \"balanced\"\ntxn_p50_ns = 1\n";
}
static fs::path write_fixture(const std::string& data) {
    const fs::path file = fs::temp_directory_path() / "bc-live-policy-calibration-test.toml";
    std::ofstream out(file);
    if (!out) throw std::runtime_error("cannot write test fixture");
    out << data;
    out.close();
    return file;
}
static bool throws_with(const fs::path& file, const Json& key, const std::string& part) {
    try { (void)sv::read_live_policy_record(file, key); }
    catch (const std::runtime_error& e) { return std::string(e.what()).find(part) != std::string::npos; }
    return false;
}
// Feed actual quiet-window means at two different configured sizes. Their
// mean differences scale by sqrt(1/n), while normalized per-row sigma
// stays fixed; neither the effect threshold nor the derived n/k may echo n_cfg.
static r3::policy::EffectSamples synthetic_quiet(uint64_t n_cfg) {
    r3::policy::EffectGate gate({n_cfg,2,2.0});
    r3::policy::ServiceSnapshot snapshot{};
    gate.quiet(snapshot,1000);
    for (uint64_t i=0;i<9;++i) {
        auto& tail=snapshot.lane[1];
        tail.samples+=n_cfg;
        tail.rows+=n_cfg;
        const uint64_t mean_ns=5000000+(i%2)*(n_cfg==2?1550000:775000);
        tail.time_ns+=n_cfg*mean_ns;
        gate.quiet(snapshot,2000+1000*i);
    }
    return gate.observed();
}

// calib5 hardware measurements, not lab policy knobs. Run the derived
// settings through the typed helper adapter and the real CPU heat planner.
static void calib5_regression(const sv::LivePolicyRecord& base,
                              const sv::Calibration& cal,
                              const sv::CalibrationMatch& at) {
    auto rec = base;
    auto& m = rec.measurements;
    m["txn_p50_ns"]=1593403198ull; m["txn_p95_ns"]=3794447513ull;
    m["copy_bytes_per_s"]=319377397ull;
    m["heat_gap_max_ns"]=6955375341ull; m["heat_watermarked"]=0;
    m["hot_set_k"]=5931; m["marginal_error_ppm"]=31905;
    m["marginal_observations"]=105169020ull;
    m["drift_half_life_observations"]=15849692ull;
    m["observation_rate_per_s"]=1282858;
    m["tail_share_gain_ppm"]=98958;
    m["tail_lane_service_ns_per_s"]=468160374ull;
    // Calib5 predates row counters in the exported record. Retain its
    // measured non-effect values, and translate the three request-unit
    // readings using 100 rows/request strictly as synthetic CPU test inputs
    // (service mean /100, individual-row sigma /sqrt(100), row rate x100).
    // Do not treat these as measured per-row hardware evidence.
    m["tail_lane_row_ns"]=62964;
    m["lane_lost_ns"]=14766582; m["effect_rows_per_s"]=7100;
    m["effect_noise_max_ns"]=33585;
    m["effect_row_noise_ns"]=444685;
    m["effect_window_noise_ladder"]=Json::array({
        Json::array({uint64_t(33793),uint64_t(45000)}),
        Json::array({uint64_t(67586),uint64_t(35000)}),
        Json::array({uint64_t(135172),uint64_t(20000)})});
    constexpr uint64_t stride=2534544; // calib5: 14 GiB / 5,931 tail experts
    const auto derived = derive_logged(
        rec,cal,at,stride,{22ull<<30,22ull<<30,14ull<<30});
    const Json& p=derived.policy;
    assert(p.size()==17);
    assert(p.at("protected_layers").empty());
    assert(p.at("abort_cooldown_ns")==p.at("max_heat_age_ns"));
    // Margin over one drift half-life (15,849,692 of the 105,169,020 measured observations), not the whole run.
    assert(p.at("margin_ppm")==uint64_t(std::ceil(31905.0*std::sqrt(105169020.0/15849692.0))));
    const auto per_cadence_observations=(uint64_t(1282858)*p.at("cadence_ns").get<uint64_t>()+999999999)/1000000000;
    assert(p.at("min_samples").get<uint64_t>()<=(15849692ull+per_cadence_observations-1)/per_cadence_observations);
    assert(p.at("cadence_ns")==3794447513ull+
           p.at("effect_min_quiet_windows").get<uint64_t>()*((67586ull*1000000000ull+7099)/7100));
    assert(p.at("max_moved_bytes")==1211860770ull);
    assert(p.at("max_moves")==478);
    assert(p.at("min_residency_ns")==82222336756ull);
    assert(p.at("max_heat_age_ns")==p.at("cadence_ns").get<uint64_t>()+6955375341ull);
    assert(p.at("learned_eligibility_ttl_ns")==
           p.at("max_heat_age_ns").get<uint64_t>()+
           (p.at("effect_min_quiet_windows").get<uint64_t>()+1)*((67586ull*1000000000ull+7099)/7100));
    assert(p.at("effect_revert_ttl_ns").get<uint64_t>() >=
           p.at("min_residency_ns").get<uint64_t>()+p.at("cadence_ns").get<uint64_t>()+3794447513ull);
    assert(p.at("effect_revert_ttl_ns").get<uint64_t>() >
           p.at("min_residency_ns").get<uint64_t>() +
           p.at("cadence_ns").get<uint64_t>());
    const auto effect_rows=p.at("effect_window_samples").get<uint64_t>();
    assert(effect_rows==67586);
    const auto row_window_ns=(effect_rows*1000000000ull+7100-1)/7100;
    assert(p.at("cadence_ns")==3794447513ull+
           p.at("effect_min_quiet_windows").get<uint64_t>()*row_window_ns);
    assert(p.at("max_heat_age_ns")==p.at("cadence_ns").get<uint64_t>()+6955375341ull);
    assert(p.at("learned_eligibility_ttl_ns")==
           p.at("max_heat_age_ns").get<uint64_t>()+
           (p.at("effect_min_quiet_windows").get<uint64_t>()+1)*row_window_ns);

    assert(p.at("effect_min_quiet_windows").get<uint64_t>()>=1);
    assert(p.at("effect_noise_multiplier_milli")==2576);
    assert(p.at("half_life_observations_milli")==15849692000ull);
    bc::serving::v2::LivePolicy typed{};
    typed.effect_gate=p.at("effect_gate").get<bool>();
    typed.accept_unwatermarked_heat=p.at("accept_unwatermarked_heat").get<bool>();
#define LOAD_POLICY(x) typed.x=p.at(#x).get<int64_t>();
    LOAD_POLICY(cadence_ns) LOAD_POLICY(max_moves)
    LOAD_POLICY(max_moved_bytes) LOAD_POLICY(min_residency_ns)
    LOAD_POLICY(max_heat_age_ns) LOAD_POLICY(min_samples)
    LOAD_POLICY(abort_cooldown_ns) LOAD_POLICY(learned_eligibility_ttl_ns)
    LOAD_POLICY(effect_window_samples) LOAD_POLICY(effect_min_quiet_windows)
    LOAD_POLICY(effect_revert_ttl_ns) LOAD_POLICY(margin_ppm)
    LOAD_POLICY(half_life_observations_milli)
    LOAD_POLICY(effect_noise_multiplier_milli)
#undef LOAD_POLICY
    typed.protected_layers=p.at("protected_layers").get<std::vector<int64_t>>();
    r3::policy::Settings cfg;
    std::string error;
    assert(cfg.from_manifest(typed,{1,1},&error));
    assert(cfg.accept_unwatermarked_heat && cfg.effect_gate);
    assert(cfg.controls.margin==double(p.at("margin_ppm").get<uint64_t>())/1000000.0);
    assert(cfg.controls.half_life_observations==15849692.0);
    assert(cfg.protected_layers.empty());
    assert(cfg.effect_noise_multiplier==2.576);
    r3::heat::Heat heat(1,4,cfg.controls.half_life_observations);
    r3::policy::HeatDelta delta{};
    delta.layers=1; delta.experts=4; delta.complete_cells=true;
    delta.complete_observations=false;
    delta.provenance=r3::policy::HeatProvenance::ENGINE_HISTOGRAM_FILE;
    delta.age_ns=1000000000ull;
    uint64_t consumed=0;
    auto feed=[&](std::vector<int32_t> counts) {
        delta.counts=std::move(counts); delta.interval_observations=0;
        for (int32_t v:delta.counts) delta.interval_observations+=v;
        delta.observation_count+=delta.interval_observations;
        assert(r3::policy::consume_heat(
            delta,&heat,&consumed,cfg.accept_unwatermarked_heat));
    };
    for (int i=0;i<8;++i) feed({6000000,5500000,1200000,1100000});
    r3::heat::Input in;
    in.bytes.assign(4,stride); in.current={0,0,1,1};
    in.devices={{2*stride},{2*stride}};
    in.allowed.assign(4,{1,1});
    in.now_ns=1000000000000ull;
    in.observed_at_ns=in.now_ns-delta.age_ns;
    in.max_heat_age_ns=cfg.controls.max_heat_age_ns;
    in.min_residency_ns=cfg.controls.min_residency_ns;
    in.max_moved_bytes=cfg.controls.max_moved_bytes;
    in.min_samples=cfg.controls.min_samples;
    in.margin=cfg.controls.margin; in.max_moves=cfg.controls.max_moves;
    auto plan=[&]() {
        in.heat=heat.counts; in.samples=heat.samples;
        return r3::heat::propose(in,cfg.head_shares);
    };
    const auto stable=plan();
    assert(stable.valid && stable.no_change && stable.delta.empty());
    const auto steady_counts=heat.counts;
    const auto steady_samples=heat.samples;
    for (int i=0;i<4;++i) feed({900000,1000000,6200000,5700000});
    const auto shifted=plan();
    assert(shifted.valid && !shifted.no_change && !shifted.delta.empty());
    assert(r3::heat::delta_matches(shifted,in.current));
    // calib12: effect-only measurements cannot be obtained on the tail
    // LARGE lane, but this identical calib5 planner evidence still moves.
    auto unjudgeable=rec;
    for (const char* name : {"effect_rows_per_s","effect_noise_max_ns",
                             "effect_row_noise_ns","effect_window_noise_ladder"}) {
        unjudgeable.measurements.erase(name);
        unjudgeable.absent[name]="tail large lane has no peer reference on this layout";
    }
    assert(sv::live_policy_record_complete(unjudgeable));
    const auto no_effect=derive_logged(
        unjudgeable,cal,at,stride,{22ull<<30,22ull<<30,14ull<<30});
    const auto& q=no_effect.policy;
    assert(q.at("effect_gate")==false && q.at("cadence_ns")==6955375341ull);
    assert(q.at("max_moved_bytes")==p.at("max_moved_bytes"));
    assert(q.at("min_residency_ns")==p.at("min_residency_ns"));
    assert(q.at("margin_ppm")==p.at("margin_ppm"));
    assert(q.at("effect_window_samples")==1 && q.at("effect_min_quiet_windows")==1);
    const auto reason=no_effect.provenance.at(
        "/spec/handoff/placement/live_policy/effect_gate").at("source").get<std::string>();
    assert(reason.find("tail large lane has no peer reference on this layout")!=std::string::npos);
    assert(reason.find("churn bounded by derived margin, residency and move caps")!=std::string::npos);
    auto missing_planner=unjudgeable;
    missing_planner.measurements.erase("copy_bytes_per_s");
    missing_planner.absent["copy_bytes_per_s"]="no per-helper DMA observation";
    assert(!sv::live_policy_record_complete(missing_planner));

    auto off_in=in;
    off_in.max_heat_age_ns=q.at("max_heat_age_ns").get<uint64_t>();
    off_in.min_residency_ns=q.at("min_residency_ns").get<uint64_t>();
    off_in.max_moved_bytes=q.at("max_moved_bytes").get<uint64_t>();
    off_in.min_samples=q.at("min_samples").get<uint64_t>();
    off_in.margin=double(q.at("margin_ppm").get<uint64_t>())/1000000.0;
    off_in.max_moves=q.at("max_moves").get<uint64_t>();
    off_in.heat=steady_counts;off_in.samples=steady_samples;
    assert(r3::heat::propose(off_in,cfg.head_shares).no_change);
    off_in.heat=heat.counts;off_in.samples=heat.samples;
    const auto off_shift=r3::heat::propose(off_in,cfg.head_shares);
    assert(off_shift.valid && !off_shift.no_change && !off_shift.delta.empty());
    // Every planner guard is checked at its actual unit/scale.
    assert(in.max_moves >= 2 && in.max_moved_bytes >= 2*stride);
    in.samples.assign(4,cfg.controls.min_samples-1);
    assert(r3::heat::propose(in,cfg.head_shares).no_change);
    in.samples=heat.samples;
    in.observed_at_ns=in.now_ns-cfg.controls.max_heat_age_ns-1;
    assert(plan().no_change);
    in.observed_at_ns=in.now_ns-delta.age_ns;
    in.cooldown_until_ns=in.now_ns+cfg.abort_cooldown_ns;
    assert(plan().no_change);
    in.cooldown_until_ns=0;
    in.last_move_ns.assign(4,in.now_ns-cfg.controls.min_residency_ns+1);
    assert(plan().no_change);
    in.last_move_ns.assign(4,0);
    in.max_moves=1; assert(plan().no_change);
    in.max_moves=cfg.controls.max_moves;
    in.max_moved_bytes=stride; assert(plan().no_change);
    in.max_moved_bytes=cfg.controls.max_moved_bytes;
    assert(!plan().no_change);
    // The same derived effect gate must reach READY and recognize a real
    // service improvement; former ns/E multiplier made the fractional
    // threshold greater than one and all improvements UNDECIDED.
    r3::policy::EffectGate gate({cfg.effect_window_samples,
                                 cfg.effect_min_quiet_windows,
                                 cfg.effect_noise_multiplier});
    r3::policy::ServiceSnapshot service{};
    const auto window=p.at("effect_window_samples").get<uint64_t>();
    const auto step=(window*1000000000ull+7100-1)/7100; // row window, not request window
    gate.quiet(service,1);
    for (uint64_t i=1;i<=cfg.effect_min_quiet_windows+1;++i) {
        auto& lane=service.lane[1];
        lane.samples+=(i%2?1:10); // vary the number of requests per window
        lane.rows+=window;
        lane.time_ns+=window*(62964ull+(i%2)*100ull);
        gate.quiet(service,1+i*step);
    }
    const uint64_t now=1+(cfg.effect_min_quiet_windows+1)*step;
    assert(gate.ready(now,cfg.controls.max_heat_age_ns));
    assert(gate.begin(now,cfg.controls.max_heat_age_ns));
    gate.committed(service);
    service.lane[1].samples+=1; // request count mix changes; row rate matters
    service.lane[1].rows+=window;
    service.lane[1].time_ns+=window*57297ull; // a 9% row-normalised gain
    assert(gate.judge(service)==r3::policy::EffectVerdict::KEPT);
}
// A start that carries no live policy must say why: an unmeasured manifest is silent (it is never what a start uses), a missing
// calibration store and a missing record for this configuration's key each give a reason. (A plan-key change once orphaned the
// flashnext-4gpu record and every start ran without a policy, silently.)

static void derive_says_why() {
    bc::experts::Container container;
    sv::ManifestInputs in;
    std::string why;
    sv::MeasuredPlan measured;
    measured.key_inputs = Json{{"engine_build", "x"}, {"layout", "flashnext-4gpu"}};
    const Json policy_spec = {
        {"plan", {{"power", {{"mode", "observe"}, {"devices", Json::array()}}}}},
        {"intent", {{"layout", "flashnext-4gpu"}, {"model", "/models/flash-next.rad"},
                    {"service", {{"objective", "balanced"}}}, {"power", {{"profile", "stock"}}}}},
        {"facts", {{"gpus", Json::array({
            Json{{"bdf", "0000:03:00.0"}, {"arch", "gfx1100"}, {"vram", {{"total_mib", 24560}}}},
            Json{{"bdf", "0000:06:00.0"}, {"arch", "gfx1030"}, {"vram", {{"total_mib", 16368}}}},
            Json{{"bdf", "0000:09:00.0"}, {"arch", "gfx1201"}, {"vram", {{"total_mib", 32624}}}}
        })}}},
        {"processes", {{"engine", {{"device", {{"gpus", Json::array({"0000:09:00.0"})}}}}},
                       {"helpers", Json::array({
                            Json{{"gpu", "0000:03:00.0"}, {"tier", "head"},
                                 {"formats", Json::array({"w4nl64"})}},
                            Json{{"gpu", "0000:06:00.0"}, {"tier", "tail"},
                                 {"formats", Json::array({"w4nl64"})}}
                       })},
                       {"helper_common", Json::object()}}},
        {"handoff", {{"transport", {{"max_rows", 4096}, {"small_rows", 8},
                                  {"skip_owned", true}}},
                     {"kernels", {{"moe_down_tile", 1}}},
                     {"telemetry", {{"period_s", 1}}}}}
    };
    assert(!sv::derive_manifest_live_policy(in, container, policy_spec, &why) && why.empty()); // unmeasured
    in.measured = measured;
    why.clear();
    assert(!sv::derive_manifest_live_policy(in, container, policy_spec, &why));                   // no store given
    assert(why.find("no calibration store") != std::string::npos);
    in.calibration_refusal = "default calibration store X not used: Y";   // a refused default is the skip reason
    why.clear();
    assert(!sv::derive_manifest_live_policy(in, container, policy_spec, &why) && why == in.calibration_refusal);
    in.calibration_refusal.clear();
    // Helper arrangement the planner is not built for: no tail (flashnext-2xtx) is refused with the arrangement named.
    in.resolved.manifest = Json{{"process_helpers", Json::array({Json{{"placement", "head"}}, Json{{"placement", "head"}}})}};
    why.clear();
    assert(!sv::derive_manifest_live_policy(in, container, policy_spec, &why));
    assert(why.find("exactly one tail helper") != std::string::npos && why.find("[head,head]") != std::string::npos);
    in.resolved.manifest = Json{{"process_helpers", Json::array({Json{{"placement", "head"}}, Json{{"placement", "tail"}}})}};
    const fs::path store = write_fixture("schema_version = 1\n");
    in.calibration_cache = store;
    why.clear();
    assert(!sv::derive_manifest_live_policy(in, container, policy_spec, &why));                   // store without this key
    assert(why.find("no calibration record for gfx1201 / gfx1100,gfx1030 / flash-next") != std::string::npos);
    assert(why.find(store.string()) != std::string::npos && why.find("calibration-migrate") == std::string::npos);
    {   // An unconverted store, a bad row or a file that is not TOML never throws: the start serves without a policy and says why.
        for (const auto& [text, part] : std::vector<std::pair<std::string, std::string>>{
                 {"schema_version = 1\n" + old_form_row(), "calibration-migrate --store "}, {fixture('a', true), "unknown key"},
                 {"not toml [", "TOML"}}) {
            in.calibration_cache = write_fixture(text);
            why.clear();
            std::optional<sv::DerivedLivePolicy> got;
            try { got = sv::derive_manifest_live_policy(in, container, policy_spec, &why); }
            catch (const std::exception& e) { std::fprintf(stderr, "threw: %s\n", e.what()); assert(false); }
            assert(!got && why.find(part) != std::string::npos && why.find(in.calibration_cache.string()) != std::string::npos);
        }
        in.calibration_cache = store;
    }

    // RHP16: with auto-calibration asked for (default off), a start with no record gets the declared objectives and a
    // heat-age limit derived from the heat period; every other start gets nothing.
    in.resolved.values = Json{{"layout", {{"name", "flashnext-4gpu"}}}, {"service", {{"objective", "balanced"}}}};
    Json calibrating_spec = policy_spec;
    calibrating_spec["handoff"]["telemetry"]["histogram_file"] = "/run/heat.live";
    calibrating_spec["handoff"]["telemetry"]["period_s"] = 3;
    why.clear();
    assert(!sv::derive_manifest_live_calibration(in, calibrating_spec, &why) && why.empty());      // off by default
    in.auto_calibrate = true;
    const auto block = sv::derive_manifest_live_calibration(in, calibrating_spec, &why);
    assert(block);
    const auto at_cal = sv::CalibrationMatch{"", "flashnext-4gpu", "balanced"};
    const auto declared = sv::Calibration::standard(store);
    const int64_t missed = declared.integer("calibration.live_policy.calibration_missed_heat_writes", at_cal);
    assert(block->at("max_heat_age_ns").get<int64_t>() == 3000000000LL * (missed + 1));
    assert(block->at("effect_windows").get<int64_t>() ==
           declared.integer("calibration.live_policy.transaction_effect_windows", at_cal));
    // Histogram off: no heat to calibrate from.
    Json no_heat = calibrating_spec;
    no_heat["handoff"]["telemetry"]["histogram_file"] = nullptr;
    why.clear();
    assert(!sv::derive_manifest_live_calibration(in, no_heat, &why) && why.find("heat histogram") != std::string::npos);
    // No store: nowhere to keep the record.
    sv::ManifestInputs no_store = in;
    no_store.calibration_cache.clear();
    why.clear();
    assert(!sv::derive_manifest_live_calibration(no_store, calibrating_spec, &why) && why.find("calibration store") != std::string::npos);
    {   // Nothing can be written into an unconverted store, so no calibration is measured for it.
        sv::ManifestInputs old = in;
        old.calibration_cache = write_fixture("schema_version = 1\n" + old_form_row());
        why.clear();
        assert(!sv::derive_manifest_live_calibration(old, calibrating_spec, &why) && why.find("calibration-migrate") != std::string::npos);
    }
    fs::remove(store);
}

int main(int argc, char** argv) {
    g_write_derive_golden = argc > 1 && std::string(argv[1]) == "--write-derive-golden";
    derive_says_why();
    const Json key = identity_for('a');
    const fs::path file = write_fixture("schema_version = 1\n");
    assert(!sv::read_live_policy_record(file, key));
    write_fixture(fixture('b'));
    assert(!sv::read_live_policy_record(file, key)); // another model: remeasure, no reuse
    write_fixture(fixture('a'));
    auto rec = sv::read_live_policy_record(file, key);
    assert(rec && rec->measurements.at("hot_set_k") == 5931);
    {   // The default store is the work root's own. A start never refuses on it: a bad row or an unreadable file is reported and
        // the good rows still count, for the default store and for an explicit --calibration alike (RUM calibration slice A).
        const fs::path root = fs::temp_directory_path() / "bc-live-policy-work-root-test";
        const fs::path store = root / "live-policy-calibration.toml";
        fs::create_directories(root);
        fs::remove(store);
        const auto none = sv::work_root_calibration_store(root);
        assert(none.path.empty() && none.refusal.empty() && sv::work_root_calibration_store({}).path.empty());
        const auto write = [&](const std::string& text) { std::ofstream(store, std::ios::trunc) << text; };
        const auto slurp = [&] { std::ifstream in(store); return std::string(std::istreambuf_iterator<char>(in), {}); };
        write(fixture('a'));
        assert(sv::work_root_calibration_store(root).path == store && sv::work_root_calibration_store(root).refusal.empty());
        const std::string old = "schema_version = 1\n" + old_form_row();
        for (const auto& [text, why, whole] : std::vector<std::tuple<std::string, std::string, bool>>{
                 {"not toml [", "TOML", true}, {fixture('a', true), "unknown key", false}}) {
            write(text);
            const auto kept = sv::work_root_calibration_store(root);
            assert(kept.path == store && kept.refusal.empty());       // still the store: nothing here refuses a start
            const sv::LivePolicyRead read = sv::read_live_policy_rows(store, key);
            assert(!read.found);
            const std::string reported = whole ? read.store_problem : (read.skipped.empty() ? std::string() : read.skipped.front());
            assert(reported.find(why) != std::string::npos);
            assert(whole ? read.skipped.empty() : read.store_problem.empty());
            assert(slurp() == text);                                  // and the file is left exactly as it was
        }
        {   // Rows in the old form are counted, never read, and the file is left alone; the strict reader names the command.
            write(old);
            const sv::LivePolicyRead read = sv::read_live_policy_rows(store, key);
            assert(!read.found && read.old_form_rows == 1 && read.skipped.empty() && read.store_problem.empty() && slurp() == old);
            assert(throws_with(store, key, "bc-serve calibration-migrate --store " + store.string()));
        }
        {   // A bad row and an old one beside a good one: the good one is found, the others reported.
            std::string bad_row = fixture('b', true).substr(std::string("schema_version = 1\n").size());
            write(fixture('a') + "\n" + bad_row + "\n" + old_form_row());
            const sv::LivePolicyRead read = sv::read_live_policy_rows(store, key);
            assert(read.found && read.found->identity == key && read.store_problem.empty() && read.old_form_rows == 1);
            assert(read.skipped.size() == 1 && read.skipped.front().find("unknown key") != std::string::npos);
            assert(!sv::read_live_policy_rows(store, identity_for('b')).found);   // the bad row's own identity finds nothing
        }
        assert(!sv::read_live_policy_rows(root / "absent.toml", key).found &&
               !sv::read_live_policy_rows(root / "absent.toml", key).store_problem.empty());   // unreadable: reported, no throw
        fs::remove_all(root);
    }
    {   // Only the heat gap follows the heat period, and only to a slower feed.
        write_fixture(fixture('a'));
        const auto at1 = sv::read_live_policy_record(file, key);
        assert(sv::at_heat_period(*at1, 1).measurements == at1->measurements);
        assert(sv::at_heat_period(*at1, 0).measurements == at1->measurements);
        auto slower = sv::at_heat_period(*at1, 5).measurements;
        assert(slower.at("heat_gap_max_ns") == 9040000000ull);
        slower["heat_gap_max_ns"] = at1->measurements.at("heat_gap_max_ns");
        assert(slower == at1->measurements);
    }
    assert(sv::live_policy_record_complete(*rec));

    const auto cal = sv::Calibration::standard(file);
    const sv::CalibrationMatch at{"", "flashnext-4gpu", "balanced"};
    const auto d = derive_logged(*rec, cal, at, 2500000, {1000000000, 1000000000});
    const Json& p = d.policy;
    calib5_regression(*rec,cal,at);
    assert(p.size() == 17);
    assert(p.at("cadence_ns") == 2720000000ull +
           p.at("effect_min_quiet_windows").get<uint64_t>()*
           ((p.at("effect_window_samples").get<uint64_t>()*1000000000ull+63)/64));
    assert(p.at("max_moved_bytes") == 435200000ull);
    assert(p.at("max_moves") == 174);
    assert(p.at("min_residency_ns") == 83555555556ull);
    assert(p.at("max_heat_age_ns") == p.at("cadence_ns").get<uint64_t>()+5040000000ull);
    // min_samples counts heat windows: 3 observations needed, 10M/s x 3.22 s per window -> one window.
    assert(p.at("min_samples") == 1 && p.at("margin_ppm") == 23000);
    {   // rhp16-calib4's measured sampling: 105,925,840 observations at 1,300,138/s. In observations the gate never
        // opens (the planner counts windows); in windows it is ceil(needed / (rate x cadence)).
        auto real = *rec;
        real.measurements["marginal_observations"] = 105925840;
        real.measurements["observation_rate_per_s"] = 1300138;
        const Json& q = derive_logged(real, cal, at, 2500000, {1000000000, 1000000000}).policy;
        const uint64_t per_window = (uint64_t(1300138) * q.at("cadence_ns").get<uint64_t>() + 999999999) / 1000000000;
        // drift half-life 59M of the 105.9M measured: the gate holds one drift half-life of heat, not the whole run.
        assert(q.at("min_samples").get<uint64_t>() <= (uint64_t(59000000) + per_window - 1) / per_window);
        assert(q.at("min_samples").get<uint64_t>() < 100);
    }
    {   // rhp16-prod-calib (2026-11-07): 3.98e9 observations, about six drift half-lives. With the whole-run error as
        // the margin the gate demanded 522 windows (43 min) against a 7.4 min drift half-life: 64 evaluations, zero
        // proposals. The gate must open within one drift half-life of heat windows.
        auto prod = *rec;
        prod.measurements["marginal_error_ppm"] = 22473;
        prod.measurements["marginal_observations"] = 3980008190ull;
        prod.measurements["drift_half_life_observations"] = 673678249ull;
        prod.measurements["observation_rate_per_s"] = 1524407;
        const Json& q = derive_logged(prod, cal, at, 2500000, {1000000000, 1000000000}).policy;
        const uint64_t per_window = (uint64_t(1524407) * q.at("cadence_ns").get<uint64_t>() + 999999999) / 1000000000;
        const uint64_t drift_windows = (uint64_t(673678249) + per_window - 1) / per_window;
        assert(q.at("min_samples").get<uint64_t>() <= drift_windows);
        assert(q.at("min_samples").get<uint64_t>() * q.at("cadence_ns").get<uint64_t>() <=
               (673678249ull * 1000000000ull) / 1524407 + q.at("cadence_ns").get<uint64_t>());
        assert(q.at("margin_ppm") == uint64_t(std::ceil(22473.0 * std::sqrt(3980008190.0 / 673678249.0))));
        assert(q.at("margin_ppm").get<uint64_t>() > 22473);
    }
    {   // A calibration shorter than one drift half-life keeps its measured error: never extrapolate below it.
        auto shortrun = *rec;
        shortrun.measurements["marginal_observations"] = 1000000;
        shortrun.measurements["drift_half_life_observations"] = 59000000;
        const Json& q = derive_logged(shortrun, cal, at, 2500000, {1000000000, 1000000000}).policy;
        assert(q.at("margin_ppm") == shortrun.measurements.at("marginal_error_ppm"));
    }
    assert(p.at("abort_cooldown_ns") == p.at("max_heat_age_ns"));
    assert(p.at("learned_eligibility_ttl_ns")==p.at("max_heat_age_ns").get<uint64_t>()+
           (p.at("effect_min_quiet_windows").get<uint64_t>()+1)*
           ((p.at("effect_window_samples").get<uint64_t>()*1000000000ull+63)/64));
    assert(p.at("effect_window_samples") == 32 && p.at("effect_min_quiet_windows").get<uint64_t>()>=1);
    assert(p.at("half_life_observations_milli") == 59000000000ull);
    assert(p.at("effect_revert_ttl_ns") >=
           p.at("min_residency_ns").get<uint64_t>()+p.at("cadence_ns").get<uint64_t>()+2720000000ull);
    assert(p.at("effect_noise_multiplier_milli") == 2576);
    const auto small_series=synthetic_quiet(2);
    const auto wide_series=synthetic_quiet(8);
    assert(small_series.quiet_comparisons==wide_series.quiet_comparisons &&
           small_series.quiet_comparisons==8);
    assert(small_series.quiet_delta_ns.max()==1550000 &&
           wide_series.quiet_delta_ns.max()==775000);
    assert(std::abs(small_series.row_noise_ns()-1550000.0)<1e-6 &&
           std::abs(wide_series.row_noise_ns()-1550000.0)<1e-6);
    auto small_window=*rec, wide_window=*rec;
    small_window.measurements["effect_row_noise_ns"]=uint64_t(std::ceil(small_series.row_noise_ns()));
    wide_window.measurements["effect_row_noise_ns"]=uint64_t(std::ceil(wide_series.row_noise_ns()));
    small_window.measurements["effect_noise_max_ns"]=uint64_t(small_series.quiet_delta_ns.max());
    wide_window.measurements["effect_noise_max_ns"]=uint64_t(wide_series.quiet_delta_ns.max());
    const auto derived_small=derive_logged(small_window,cal,at,2500000,{1000000000,1000000000});
    const auto derived_wide=derive_logged(wide_window,cal,at,2500000,{1000000000,1000000000});
    assert(derived_small.policy.at("effect_window_samples")==derived_wide.policy.at("effect_window_samples") &&
           derived_small.policy.at("effect_window_samples")==32);
    assert(derived_small.policy.at("effect_min_quiet_windows")==derived_wide.policy.at("effect_min_quiet_windows") &&
           derived_small.policy.at("effect_min_quiet_windows").get<uint64_t>()>=1);
    assert(derived_small.policy.at("effect_noise_multiplier_milli") ==
           derived_wide.policy.at("effect_noise_multiplier_milli"));
    // No measured length resolves the predicted effect: run the planner
    // without an effect verdict, never invent an absolute service window.
    auto unresolved=*rec;
    unresolved.measurements["effect_window_noise_ladder"]=Json::array({
        Json::array({uint64_t(8),uint64_t(500000)}),
        Json::array({uint64_t(16),uint64_t(400000)}),
        Json::array({uint64_t(32),uint64_t(300000)})});
    const auto unresolved_policy=derive_logged(
        unresolved,cal,at,2500000,{1000000000,1000000000});
    assert(unresolved_policy.policy.at("effect_gate")==false);
    assert(unresolved_policy.policy.at("max_moves")==174);
    assert(unresolved_policy.provenance.at(
        "/spec/handoff/placement/live_policy/effect_gate").at("source")
        .get<std::string>().find("cannot resolve predicted tail effect")!=std::string::npos);
    // The earliest resolvable published window is longer than the original
    // one; cadence must grow by the full k x window duration, not clamp it.
    auto slower=*rec;
    slower.measurements["effect_window_noise_ladder"]=Json::array({
        Json::array({uint64_t(32),uint64_t(80000)}),
        Json::array({uint64_t(64),uint64_t(40000)}),
        Json::array({uint64_t(128),uint64_t(10000)})});
    const auto expanded=derive_logged(slower,cal,at,2500000,{1000000000,1000000000});
    const auto& ep=expanded.policy;
    assert(ep.at("effect_window_samples")==128);
    assert(ep.at("cadence_ns").get<uint64_t>()>=2720000000ull+
           ep.at("effect_min_quiet_windows").get<uint64_t>()*2000000000ull);
    assert(ep.at("cadence_ns").get<uint64_t>()>p.at("cadence_ns").get<uint64_t>());
    assert(expanded.provenance.at("/spec/handoff/placement/live_policy/cadence_ns")
               .at("source").get<std::string>().find("cadence increased")!=std::string::npos);
    // Neither gate setting is copied from the lab policy: changing measured
    // dispersion changes the derived window and can change the quiet count.
    auto quieter = *rec;
    quieter.measurements["effect_window_noise_ladder"]=Json::array({
        Json::array({uint64_t(8),uint64_t(15000)}),
        Json::array({uint64_t(16),uint64_t(10000)}),
        Json::array({uint64_t(32),uint64_t(8000)})});
    const auto q = derive_logged(quieter, cal, at, 2500000, {1000000000, 1000000000});
    assert(q.policy.at("effect_window_samples") == 8);
    assert(q.policy.at("effect_min_quiet_windows") >= 1);
    auto noisier = *rec;
    noisier.measurements["effect_window_noise_ladder"]=Json::array({
        Json::array({uint64_t(32),uint64_t(80000)}),
        Json::array({uint64_t(64),uint64_t(40000)}),
        Json::array({uint64_t(128),uint64_t(10000)})});
    const auto h = derive_logged(noisier, cal, at, 2500000, {1000000000, 1000000000});
    assert(h.policy.at("effect_window_samples") == 128);
    assert(q.provenance.at("/spec/handoff/placement/live_policy/effect_window_samples").at("origin") == "derived");
    assert(q.provenance.at("/spec/handoff/placement/live_policy/effect_min_quiet_windows").at("origin") == "derived");
    assert(p.at("effect_gate") == true && p.at("accept_unwatermarked_heat") == true);
    assert(d.provenance.at("/spec/handoff/placement/live_policy/accept_unwatermarked_heat")
               .at("origin") == "derived");
    assert(d.provenance.at("/spec/handoff/placement/live_policy/accept_unwatermarked_heat")
               .at("source").get<std::string>().find("no step watermark; RHP02 replaces it") != std::string::npos);
    auto watermarked = *rec;
    watermarked.measurements["heat_watermarked"] = 1;
    const auto with_watermark = derive_logged(watermarked,cal,at,2500000,{1000000000,1000000000});
    assert(with_watermark.policy.at("accept_unwatermarked_heat") == false);
    assert(with_watermark.provenance.at("/spec/handoff/placement/live_policy/accept_unwatermarked_heat")
               .at("source").get<std::string>().find("watermarked feed") != std::string::npos);

    assert(p.at("protected_layers").empty());
    assert(d.provenance.size() == p.size());
    for (auto it = d.provenance.begin(); it != d.provenance.end(); ++it)
        assert(it.value().at("origin") == "derived" && it.value().at("class") == "policy" &&
               it.value().at("source").get<std::string>().find("policy-live-9") != std::string::npos);
    // The budgets and stride are inputs, never fixed policy constants.
    const auto budget = derive_logged(*rec, cal, at, 2500000, {100000000, 1000000000});
    assert(budget.policy.at("max_moved_bytes") == 100000000 && budget.policy.at("max_moves") == 40);
    const auto stride = derive_logged(*rec, cal, at, 4000000, {1000000000, 1000000000});
    assert(stride.policy.at("max_moved_bytes") == 435200000 && stride.policy.at("max_moves") == 108);
    assert(stride.policy.at("min_residency_ns") == p.at("min_residency_ns"));
    // Partial evidence is accepted only with a named absence and cannot
    // silently become a policy with guessed numbers.
    std::string partial = fixture('a');
    const std::string copy = "costs.copy_bytes_per_s = 160000000\n";
    assert(partial.find(copy) != std::string::npos);
    partial.erase(partial.find(copy), copy.size());
    partial += "costs_absent.copy_bytes_per_s = \"per-helper copy hook absent\"\n";
    write_fixture(partial);
    const auto incomplete = sv::read_live_policy_record(file, key);
    assert(incomplete && !sv::live_policy_record_complete(*incomplete));
    assert(incomplete->absent.at("copy_bytes_per_s") == "per-helper copy hook absent");
    partial = fixture('a');
    partial.erase(partial.find(copy), copy.size());
    write_fixture(partial);
    assert(throws_with(file, key, "copy_bytes_per_s"));

    // The zero-valued reading is valid TOML, but a missing or nonbinary reading is not.
    std::string no_watermark = fixture('a');
    const std::string zero_field = "priors.heat_watermarked = 0\n";
    no_watermark.erase(no_watermark.find(zero_field),zero_field.size());
    write_fixture(no_watermark);
    assert(throws_with(file,key,"heat_watermarked"));
    write_fixture(fixture('a') + "priors.heat_watermarked = 2\n");
    assert(throws_with(file,key,"TOML") || throws_with(file,key,"duplicate"));
    auto bad_mark = fixture('a');
    bad_mark.replace(bad_mark.find(zero_field),zero_field.size(),"priors.heat_watermarked = 2\n");
    write_fixture(bad_mark);
    assert(throws_with(file,key,"heat_watermarked must be 0 or 1"));
    write_fixture(fixture('a', true));
    assert(throws_with(file, key, "unknown key"));
    // Old measured keys must not have a compatibility path.
    for (const char* obsolete : {"noise_false_revert_rate_ppm", "effect_window_samples",
                                 "effect_quiet_windows", "effect_noise_quantile_ns",
                                 "effect_noise_floor_ns", "tail_share_noise_ppm",
                                 "effect_sample_noise_ns", "tail_lane_request_ns",
                                 "effect_requests_per_s"}) {
        write_fixture(fixture('a') + std::string(obsolete) + " = 1\n");
        assert(throws_with(file, key, "unknown key"));
    }
    write_fixture(fixture('a').substr(0, fixture('a').find("costs.copy_bytes_per_s = ")));
    assert(throws_with(file, key, "copy_bytes_per_s"));
    // Two records of one identity: refused, never first-one-wins.
    const std::string header = "schema_version = 1\n";
    write_fixture(fixture('a') + fixture('a').substr(header.size()));
    assert(throws_with(file, key, "a second record of one identity"));
    fs::remove(file);
    check_derive_parity();
}

#include "live_policy.h"
#include "live_policy_migrate.h"
#include "plan_cache.h"
#include "../moe-remote/worker_policy_derive.h"

#include <algorithm>
#include <utility>
#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>

namespace bc::serving {
namespace {
using Json = nlohmann::json;
using r3::policy::derive::kMillion;
using r3::policy::derive::kMaxJsonInteger;
using r3::policy::derive::number;

[[noreturn]] void bad(const std::string& detail) {
    throw std::runtime_error("live policy calibration: " + detail);
}
Json provenance(const std::string& description, const Json& inputs) {
    return {{"origin", "derived"}, {"source", description}, {"class", "policy"},
            {"lifecycle", "startup_only"}, {"confidence", "measured"}, {"inputs", inputs}};
}
} // namespace

DefaultCalibrationStore work_root_calibration_store(const std::filesystem::path& work_root) {
    if (work_root.empty()) return {};
    const auto store = std::filesystem::absolute(work_root) / "live-policy-calibration.toml";
    std::error_code ec;
    if (!std::filesystem::exists(store, ec)) return {};
    if (!std::filesystem::is_regular_file(store, ec))
        return {{}, "default calibration store " + store.string() + " not used: not a regular file"};
    // A store with a bad row or an unreadable file is still the store: a start reports each problem and serves with the rows
    // that are good (read_live_policy_rows), never refusing and never rewriting the file.
    return {store, ""};
}

LivePolicyRecord at_heat_period(const LivePolicyRecord& record, int64_t period_s) {
    LivePolicyRecord out = record;
    // A converted record that never stated its heat period keeps its measured gap.
    const int64_t measured_s = record.measured_under.value("histogram_period_s", period_s);
    if (period_s > measured_s && out.measurements.contains("heat_gap_max_ns"))
        out.measurements["heat_gap_max_ns"] = number(out.measurements, "heat_gap_max_ns") +
                                              static_cast<uint64_t>(period_s - measured_s) * 1000000000ull;
    return out;
}

namespace {
const std::set<std::string>& record_fields() {
    static const std::set<std::string> fields = {
        "kind", "layout", "objective", "seeded", "evidence", "identity", "measured_under", "provenance",
        "costs", "costs_absent", "priors", "priors_absent", "history"};
    return fields;
}
const std::set<std::string>& measurement_names() {
    static const std::set<std::string> names = {
        "txn_p50_ns", "txn_p95_ns", "copy_bytes_per_s", "lane_lost_ns", "abort_quiescent_ns", "heat_gap_max_ns",
        "heat_watermarked", "hot_set_k", "marginal_error_ppm", "marginal_observations", "drift_half_life_observations",
        "observation_rate_per_s", "observations_per_heat_delta", "tail_share_gain_ppm", "tail_lane_service_ns_per_s",
        "tail_lane_row_ns", "effect_rows_per_s", "effect_noise_max_ns", "effect_row_noise_ns", "effect_window_noise_ladder"};
    return names;
}
std::string text_field(const Json& row, const char* name, const std::string& where) {
    if (!row.contains(name) || !row.at(name).is_string() || row.at(name).get<std::string>().empty())
        bad(where + "." + name + " must be a nonempty string");
    return row.at(name).get<std::string>();
}
Json table_field(const Json& row, const char* name, const std::string& where) {
    if (!row.contains(name)) return Json::object();
    if (!row.at(name).is_object()) bad(where + "." + name + " must be a table");
    return row.at(name);
}
void check_identity(const Json& id, const std::string& where) {
    if (id.contains("unresolved")) {
        if (id.size() != 1 || !id.at("unresolved").is_string()) bad(where + ".identity: an unresolved identity holds that key alone");
        return;
    }
    if (id.size() != 3 || !id.contains("engine_cards") || !id.contains("helper_cards") || !id.contains("model") ||
        !id.at("model").is_string() || id.at("model").get<std::string>().empty())
        bad(where + ".identity must be engine_cards, helper_cards and model");
    for (const char* role : {"engine_cards", "helper_cards"}) {
        if (!id.at(role).is_array()) bad(where + ".identity." + role + " must be an array");
        for (const Json& c : id.at(role))
            if (!c.is_object() || c.size() != 1 || !c.contains("arch") || !c.at("arch").is_string())
                bad(where + ".identity." + role + " holds {arch} entries");
    }
}
// One [[live_policy_record]] row of the identity form, validated; throws on the first problem. `history` is kept, not read.
LivePolicyRecord parse_record(const Json& t, const std::string& where, const std::filesystem::path& cache, size_t i) {
    for (auto it = t.begin(); it != t.end(); ++it)
        if (!record_fields().count(it.key())) bad(where + ": unknown key " + it.key());
    LivePolicyRecord row;
    if (text_field(t, "kind", where) != "radiance.live_policy") bad(where + ": unknown kind");
    row.identity = table_field(t, "identity", where);
    check_identity(row.identity, where);
    row.layout = text_field(t, "layout", where);
    row.objective = text_field(t, "objective", where);
    row.seeded = text_field(t, "seeded", where);
    row.evidence = text_field(t, "evidence", where);
    row.measured_under = table_field(t, "measured_under", where);
    if (row.measured_under.contains("histogram_period_s") &&
        (!row.measured_under.at("histogram_period_s").is_number_integer() ||
         row.measured_under.at("histogram_period_s").get<int64_t>() <= 0))
        bad(where + ": measured_under.histogram_period_s must be positive");
    row.provenance = table_field(t, "provenance", where);
    row.source = cache.filename().string() + " live_policy_record[" + std::to_string(i) +
                 "] (" + row.seeded + "; " + row.evidence + ")";
    for (const char* part : {"costs", "priors"}) {
        const Json values = table_field(t, part, where);
        for (auto it = values.begin(); it != values.end(); ++it) {
            const std::string name = it.key();
            if (!measurement_names().count(name) || live_policy_is_cost(name) != (std::string(part) == "costs"))
                bad(where + ": " + part + " does not hold " + name);
            if (name == "effect_window_noise_ladder") {
                if (!it.value().is_array() || it.value().size() < 3)
                    bad(where + ": effect_window_noise_ladder requires at least three lengths");
                Json pairs = Json::array();
                int64_t last = 0;
                for (const Json& pair : it.value()) {
                    if (!pair.is_array() || pair.size() != 2 || !pair[0].is_number_integer() || !pair[1].is_number_integer())
                        bad(where + ": invalid effect_window_noise_ladder pair");
                    const int64_t rows = pair[0].get<int64_t>(), noise = pair[1].get<int64_t>();
                    if (rows <= last || uint64_t(rows) > kMaxJsonInteger || noise < 0 || uint64_t(noise) > kMaxJsonInteger)
                        bad(where + ": invalid effect_window_noise_ladder rows/noise");
                    last = rows;
                    pairs.push_back(Json::array({uint64_t(rows), uint64_t(noise)}));
                }
                row.measurements[name] = std::move(pairs);
                continue;
            }
            const bool zero_ok = name == "lane_lost_ns" || name == "heat_watermarked";
            if (!it.value().is_number_integer() || it.value().get<int64_t>() < (zero_ok ? 0 : 1) ||
                uint64_t(it.value().get<int64_t>()) > kMaxJsonInteger)
                bad(where + "." + name + " must be a " + (zero_ok ? "nonnegative" : "positive") + " integer");
            row.measurements[name] = uint64_t(it.value().get<int64_t>());
        }
    }
    for (const char* part : {"costs_absent", "priors_absent"}) {
        const Json reasons = table_field(t, part, where);
        for (auto it = reasons.begin(); it != reasons.end(); ++it) {
            if (!measurement_names().count(it.key())) bad(where + ": unknown absent field " + it.key());
            if (!it.value().is_string() || it.value().get<std::string>().empty())
                bad(where + ": absent " + it.key() + " must have a reason");
            if (row.measurements.contains(it.key())) bad(where + ": both measured and absent " + it.key());
            row.absent[it.key()] = it.value();
        }
    }
    // Every planner and effect quantity is measured or says why not (abort_quiescent_ns and the delta statistic are optional).
    for (const std::string& name : measurement_names())
        if (name != "abort_quiescent_ns" && name != "observations_per_heat_delta" && !row.measurements.contains(name) &&
            !row.absent.contains(name))
            bad(where + ": " + name + " missing without absent reason");
    if (row.measurements.contains("heat_watermarked") && number(row.measurements, "heat_watermarked", true) > 1)
        bad(where + ": heat_watermarked must be 0 or 1");
    if (row.measurements.contains("txn_p50_ns") && row.measurements.contains("txn_p95_ns") &&
        number(row.measurements, "txn_p50_ns") > number(row.measurements, "txn_p95_ns"))
        bad(where + ": txn_p50_ns > txn_p95_ns");
    for (const char* name : {"marginal_error_ppm", "tail_share_gain_ppm"})
        if (row.measurements.contains(name) && number(row.measurements, name) >= kMillion)
            bad(where + ": invalid measured fraction");
    return row;
}
// The file's rows: `strict` throws at the first problem anywhere (the writer's check of what it wrote); otherwise a bad row or
// file is reported in `out` and the other rows still count.
void read_rows(const std::filesystem::path& cache, const Json& identity, bool strict, LivePolicyRead& out) {
    const auto fail = [&](const std::string& why) {
        if (strict) bad(why);
        out.store_problem = "live policy calibration: " + why;
    };
    std::ifstream in(cache);
    if (!in) return fail("cannot read " + cache.string());
    std::ostringstream contents;
    contents << in.rdbuf();
    Json root;
    try { root = toml_text_to_json(contents.str(), cache.string()); }
    catch (const std::exception& e) { return fail(e.what()); }
    if (!root.contains("live_policy_record")) return;
    const Json& rows = root.at("live_policy_record");
    if (!rows.is_array()) return fail("live_policy_record must be an array of tables");
    std::set<std::string> seen;
    for (size_t i = 0; i < rows.size(); ++i) {
        const std::string where = cache.string() + ": live_policy_record[" + std::to_string(i) + "]";
        try {
            if (!rows[i].is_object()) bad(where + " must be a table");
            if (!rows[i].contains("identity")) {
                if (strict) bad(where + ": stored in an old form; run " + live_policy_migrate_command(cache));
                ++out.old_form_rows;
                continue;
            }
            LivePolicyRecord row = parse_record(rows[i], where, cache, i);
            if (!seen.insert(row.identity.dump()).second) bad(where + ": a second record of one identity");
            if (row.identity == identity) out.found = std::move(row);
        } catch (const std::exception& e) {
            if (strict) throw;
            out.skipped.push_back(e.what());
        }
    }
}
}  // namespace

std::optional<LivePolicyRecord> read_live_policy_record(const std::filesystem::path& cache, const Json& identity) {
    if (cache.empty()) return std::nullopt;
    LivePolicyRead out;
    read_rows(cache, identity, true, out);
    return std::move(out.found);
}

LivePolicyRead read_live_policy_rows(const std::filesystem::path& cache, const Json& identity) {
    LivePolicyRead out;
    if (!cache.empty()) read_rows(cache, identity, false, out);
    return out;
}

std::string live_policy_migrate_command(const std::filesystem::path& store, const std::filesystem::path& model_root,
                                        const std::filesystem::path& layouts) {
    return "bc-serve calibration-migrate --store " + store.string() + " --model-root " +
           (model_root.empty() ? std::string("<model directory>") : model_root.string()) + " --layouts-from " +
           (layouts.empty() ? std::string("<the release's configs directory>") : layouts.string());
}

const std::vector<std::string>& live_policy_required_measurements() {
    static const std::vector<std::string> names = {
        "txn_p50_ns", "txn_p95_ns", "copy_bytes_per_s", "heat_gap_max_ns", "heat_watermarked",
        "hot_set_k", "marginal_error_ppm", "marginal_observations", "drift_half_life_observations",
        "observation_rate_per_s", "tail_share_gain_ppm", "tail_lane_service_ns_per_s",
        "tail_lane_row_ns", "lane_lost_ns"};
    return names;
}

bool live_policy_record_complete(const LivePolicyRecord& record) {
    for (const auto& name : live_policy_required_measurements())
        if (!record.measurements.contains(name)) return false;
    return true; // no abort seen is allowed, with the existing measured-cadence fallback
}


DerivedLivePolicy derive_live_policy(const LivePolicyRecord& record, const Calibration& calibration,
                                     const CalibrationMatch& match, uint64_t stride,
                                     const std::vector<uint64_t>& budgets) {
    if (!stride || budgets.empty()) bad("expert stride and helper budgets are required");
    r3::policy::derive::require_planner_measurements(record.measurements);
    // The arithmetic is the shared derivation (moe-remote/worker_policy_derive.h); this keeps the record, the declared
    // objectives and the manifest provenance.
    const auto v = r3::policy::derive::derive_policy_values(
        record.measurements, record.absent,
        calibration.integer("calibration.live_policy.transaction_effect_windows", match),
        calibration.integer("calibration.live_policy.false_revert_rate_ppm", match), stride, budgets);
    const bool effect_enabled = v.effect_gate;
    const Json layout = Json::array({"/spec/intent/layout", "/spec/intent/service/objective",
                                      "/spec/plan/engine_memory/cache_key"});
    const Json budgets_input = Json::array({"/spec/processes/helpers", "/spec/plan/owner_map"});
    DerivedLivePolicy out{Json::object(), Json::object()};
    const std::string base = "/spec/handoff/placement/live_policy/";
    auto set = [&](const char* field, const Json& value, const std::string& how, const Json& inputs) {
        out.policy[field] = value;
        out.provenance[base + field] = provenance(
            "RHP16 " + how + "; " + record.source, inputs);
    };
    set("effect_gate", effect_enabled, effect_enabled ?
        "relative tail/peer service judgeable with a measured resolvable noise ladder" :
        v.effect_reason + "; churn bounded by derived margin, residency and move caps", layout);
    set("accept_unwatermarked_heat", v.accept_unwatermarked_heat,
        v.accept_unwatermarked_heat ?
            "calibration measured the production heat feed: no step watermark; RHP02 replaces it" :
            "watermarked feed",
        Json::array({"/spec/plan/engine_memory/cache_key"}));
    set("cadence_ns", v.cadence_ns, effect_enabled ?
        "cadence increased as necessary: txn_p95_ns + k x measured tail window duration; no window truncation" :
        "effect gate off: max(measured transaction p95, observed heat gap); no unjudgeable quiet-window wait", layout);
    set("max_moved_bytes", v.max_moved_bytes, "slowest copy bytes/s x measured transaction p95, capped by helper budgets",
        Json::array({"/spec/processes/helpers", "/spec/calibration", "/spec/plan/engine_memory/cache_key"}));
    set("max_moves", v.max_moves, "max_moved_bytes / device-layout expert stride (bounded by uint32)", budgets_input);
    set("min_residency_ns", v.min_residency_ns, "(committed transaction p95 + observed lane time lost) / predicted tail service saving per second", layout);
    set("max_heat_age_ns", v.max_heat_age_ns, "one policy cadence plus largest accepted heat-delta gap", layout);
    set("min_samples", v.min_samples, "heat windows: min(measured, one drift half-life) observations / (observation rate x cadence)", layout);
    set("abort_cooldown_ns", v.abort_cooldown_ns,
        v.abort_measured ? "max(measured abort-to-quiescent, one cadence plus measured gap)" :
                                           "no abort seen: one cadence plus observed feed gap (conservative fallback; not abort-calibrated)", layout);
    set("learned_eligibility_ttl_ns", v.learned_eligibility_ttl_ns,
        "one cadence plus observed gap and quiet-gate recovery; event invalidation requires v2", layout);
    set("effect_window_samples", v.effect_window_samples,
        effect_enabled ? "smallest observed relative-service (tail ns/row / row-weighted other-helpers ns/row) window with RMS fractional noise x Gaussian z <= predicted tail-share reduction g = gain_ppm/1e6; r_after = r_before*(1-g), assuming peer per-row service unchanged and tail service proportional to share; no i.i.d. extrapolation" :
        "effect gate off: inert schema value, no effect sample length inferred",
        Json::array({"/spec/calibration", "/spec/plan/engine_memory/cache_key"}));
    set("effect_min_quiet_windows", v.effect_min_quiet_windows,
        effect_enabled ? "smallest consecutive quiet count with transaction_effect_windows * Gaussian noise-crossing probability^count <= declared false-revert objective" :
        "effect gate off: inert schema value, no quiet count inferred",
        Json::array({"/spec/calibration", "/spec/plan/engine_memory/cache_key"}));
    set("effect_revert_ttl_ns", v.effect_revert_ttl_ns, "max(drift horizon, quiet-gate recovery, rollback p95 plus residency plus cadence)", layout);
    set("margin_ppm", v.margin_ppm, "multinomial sampling error of the k-th hottest expert share over min(measured, one drift half-life) observations", layout);
    set("half_life_observations_milli", v.half_life_observations_milli,
        "hot-set overlap drift half-life in observations, scaled by 1000", layout);
    set("effect_noise_multiplier_milli", v.effect_noise_multiplier_milli,
        "Gaussian two-sided false-revert z score multiplying same-window relative tail/peer service quiet noise", layout);
    // No guessed protected layer ids. The helper excludes experts with missing planes itself.
    // The v1 model container exposes no protected-layer list; an explicit guard needs RCS12's model metadata.
    set("protected_layers", Json::array(), "no model-global protected-layer metadata in the container (missing weights guarded by helper)",
        layout);
    return out;
}
} // namespace bc::serving

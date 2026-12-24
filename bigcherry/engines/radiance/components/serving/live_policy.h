#pragma once
// RHP16: the card-free, read-only per-plan live-policy calibration and derivation.
#include "calibration.h"
#include <filesystem>
#include <optional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::experts { struct Container; }
namespace bc::serving {
struct ManifestInputs;
struct LivePolicyRecord {
    nlohmann::json identity;   // policy_identity: the only thing a record is found by
    std::string layout, objective, seeded, evidence, source;
    nlohmann::json measurements = nlohmann::json::object();   // costs and priors
    nlohmann::json measured_under = nlohmann::json::object(); // provenance only; never matched
    nlohmann::json provenance = nlohmann::json::object();
    // Partial evidence has explicit missing reasons; never derive from it.
    nlohmann::json absent = nlohmann::json::object();
};
// The measurements a record must carry to be usable (one list: live_policy_record_complete and the calibrate status line read it).
const std::vector<std::string>& live_policy_required_measurements();
bool live_policy_record_complete(const LivePolicyRecord& record);


// The default calibration store, <work_root>/live-policy-calibration.toml (one location). Calibration is optional and never
// fails a start: a bad row or an unreadable file is reported by read_live_policy_rows and the start serves with what is
// good, for this store and for an explicit --calibration alike. `refusal` is set only when the path is not a regular file.
// Both empty: there is no such file.
struct DefaultCalibrationStore {
    std::filesystem::path path;
    std::string refusal;
};
DefaultCalibrationStore work_root_calibration_store(const std::filesystem::path& work_root);

// heat_gap_max_ns is the one stored measurement that depends on the heat period. A slower heat feed than the measured
// one (measured_under.histogram_period_s) widens the gap by the difference; a faster one keeps the measured gap.
LivePolicyRecord at_heat_period(const LivePolicyRecord& record, int64_t period_s);

// The active record of this identity, strictly: the first bad row, old-form row or file problem throws. For the writer's check of
// what it wrote. No record of the identity means no calibration.
std::optional<LivePolicyRecord> read_live_policy_record(const std::filesystem::path& cache, const nlohmann::json& identity);

// What a serving start reads: it never throws. `found` is the record of the identity when that row is good; `skipped` holds the
// reason for each row that was refused (the other rows still count); `old_form_rows` counts rows stored before the identity form,
// which are not read (bc-serve calibration-migrate converts them); `store_problem` is set when the file as a whole cannot be used
// (unreadable or not TOML), and the file is left as it is.
struct LivePolicyRead {
    std::optional<LivePolicyRecord> found;
    std::vector<std::string> skipped;
    size_t old_form_rows = 0;
    std::string store_problem;
};
LivePolicyRead read_live_policy_rows(const std::filesystem::path& cache, const nlohmann::json& identity);
// The command that converts `store`; an empty directory is written as a placeholder for the operator to fill.
std::string live_policy_migrate_command(const std::filesystem::path& store, const std::filesystem::path& model_root = {},
                                        const std::filesystem::path& layouts = {});

// Recompute all policy values when the expert stride, helper budgets or calibrated readings change.
// Provenance is keyed by the full manifest JSON Pointer, one record per leaf.
struct DerivedLivePolicy {
    nlohmann::json policy;
    nlohmann::json provenance;
    std::string note;   // one log line: which record, what it was measured under, what it is derived for
};
DerivedLivePolicy derive_live_policy(const LivePolicyRecord& record, const Calibration& calibration,
                                     const CalibrationMatch& match, uint64_t expert_stride_bytes,
                                     const std::vector<uint64_t>& helper_budget_bytes);
std::optional<DerivedLivePolicy> derive_manifest_live_policy(const ManifestInputs& in,
    const bc::experts::Container& container, const nlohmann::json& spec,
    std::string* skipped_reason = nullptr);
// RHP16 in-session calibration: when this start has no usable record, may the helper calibrate instead? Returns the
// spec.handoff.placement.live_calibration block (the declared objectives only, nothing measured) when the start asked for
// auto-calibration (ManifestInputs::auto_calibrate), the layout is one the planner supports (heads then one tail), a
// calibration store that can be written is named, the heat feed is on, and the store holds no complete record for this
// identity. Otherwise nullopt, with the reason in *why when there is one. The block is not part of policy_identity,
// so the identity is the same with or without it.
std::optional<nlohmann::json> derive_manifest_live_calibration(const ManifestInputs& in, const nlohmann::json& spec,
                                                               std::string* why = nullptr);
} // namespace bc::serving

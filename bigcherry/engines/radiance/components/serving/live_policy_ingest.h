#pragma once
// RHP16: ingest the helper's one-line, measured calibration evidence into the TOML cache.
// No GPU or manifest-contract changes; caller supplies a strict v1 lab manifest.
#include <filesystem>
#include <optional>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace bc::serving {
// Where a measurement came from: plain text kept beside it, never used to find it.
struct LivePolicyProvenance {
    std::string source_plan_key, source_engine_build;
    std::string source_revision, run_id, host_facts_digest;
    nlohmann::json measured_under;   // policy_measurement_conditions of the measuring run
};
// The writer. One record an identity (policy_identity): a new measurement that is complete, or follows an incomplete one, becomes
// the active one and the current one moves to its `history`; a partial measurement beside a complete one goes to the history.
// Nothing stored is dropped. A store with rows in an old form is not written (convert it first).
void ingest_live_policy_record(const std::filesystem::path& log,
                               const std::filesystem::path& cache,
                               const std::string& key, const std::string& layout,
                               const std::string& objective,
                               const nlohmann::json& identity,
                               const LivePolicyProvenance& provenance);
// The strict single-line marker payload (JSON after RHP16_CALIBRATION_JSON ).
void ingest_live_policy_marker(const std::string& payload, const std::filesystem::path& cache,
                               const std::string& key, const std::string& layout,
                               const std::string& objective,
                               const nlohmann::json& identity,
                               const LivePolicyProvenance& provenance);
// Everything the primitive needs, taken from one strict serving manifest (no lab-run checks).
struct LivePolicyTarget {
    std::string plan_key, layout, objective;
    nlohmann::json identity;
    LivePolicyProvenance provenance;
};
LivePolicyTarget live_policy_target_from_manifest(const std::filesystem::path& manifest);
// The text of a store with no record: the one header the strict reader accepts (an empty file is refused as having no schema_version).
inline constexpr const char* kEmptyCalibrationStore = "schema_version = 1\n";
// Make the named, existing store usable for a first record: a zero-byte file gets the empty-store header; a file with content is left alone.
void seed_empty_calibration_store(const std::filesystem::path& store);

} // namespace bc::serving

#pragma once
// RSC12 step 5: stable config identity for manifest reuse.
// Ephemeral admission facts and per-session identities are not part of this key.
#include "callback_boundary.h"

#include <cstdint>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace bc::serving::session {

struct StaticResolutionInputs {
    nlohmann::json effective_values;        // RSC12 resolved values; transport and S8 budgets are projected out
    std::vector<std::string> operator_sets; // original CLI overrides, excluding layout selection and transport
    nlohmann::json ordered_devices;         // BDF, architecture, ordinal, total VRAM; no free/claimable room
    std::string model_digest; // container_identity(): the container's size, header and tables, never its path or mtime
    std::string power_profile;
    nlohmann::json native_options = nlohmann::json::object(); // native YAML: stated option -> value text, plan-neutral ones removed
    nlohmann::json defaults = nlohmann::json::object(); // schema_defaults(): members at these do not count as inputs
    std::map<std::string, std::string> file_digests; // role -> content identity (never a path): config, site, calibration, heat, lab evidence
};

// The options a native YAML states that decide the plan: every stated option but the plan-neutral ones (native_plan_neutral.h).
nlohmann::json plan_native_options(const std::map<std::string, std::vector<std::string>>& stated);

// SHA-256 over RFC8785/JCS of these typed static inputs, with a version.
// Independent of the stored manifest's own digest and per-start execution record.
// A bounded-memory, domain-separated SHA-256 fingerprint over every file byte.
// Each ordered 1 MiB chunk contributes its hash, count and exact byte length.
std::string complete_file_identity(const std::filesystem::path& path);
// Same persisted chunked-file-v1 identity over bytes already read and authenticated.
std::string complete_file_identity_bytes(std::string_view bytes);

std::string static_resolution_key(const StaticResolutionInputs& in);
// One SHA-256 per named static input (effective values, operator sets, devices, model, power profile, each
// file), under the same projection as the key. Stored beside the key so a later miss can name which input moved
// without keeping any input's content.
std::map<std::string, std::string> static_input_digests(const StaticResolutionInputs& in);

struct StoredManifestIndex {
    std::string key;
    std::string manifest_filename;
    std::string digest;
    std::string model_digest; // binds immutable manifest to original model; never a digest lookup cache
    std::string s8_digest; // optional full hash of the original writer's native P1/P2 replay evidence
    struct NativeMeasurement {
        std::string attempt_id;
        std::string sha256;
    };
    std::optional<NativeMeasurement> native_measurement;
    std::string directory; // the run directory holding the manifest; empty when it sits beside this index
    std::map<std::string, std::string> input_digests; // static_input_digests() of the key; optional, diagnostic only
};
// One index per named config in the work root's named-config store: the most recent measured manifest, reached
// from any later run directory. A different static key is a miss. Anything wrong with the store is a miss too:
// the caller measures and replaces it. Original v2 bytes remain immutable, indexed only by digest.
std::filesystem::path named_store_index(const std::filesystem::path& work_root, const std::string& key);
// Copy the manifest, its S8 evidence and attestation, and its measuring attempt's plan cache into the store directory
// beside the index (<index dir>/<key>/, replacing that key's earlier copy), then point the index at it.
void publish_stored_measurement(const std::filesystem::path& index, StoredManifestIndex entry,
                                const std::filesystem::path& manifest);
StoredManifestIndex read_stored_index(const std::filesystem::path& index);
void write_stored_index(const std::filesystem::path& index, const StoredManifestIndex& entry);

// Why a start did or did not reuse the stored plan. Decided at the one lookup boundary (and, for the last two,
// where the session then tries the stored plan); never carries file contents.
enum class PlanReuseOutcome {
    hit,                   // the stored manifest is present, intact and was written for these static inputs
    absent,                // no stored entry yet
    index_unreadable,      // the stored entry is damaged or not an ordinary file
    static_key_changed,    // written for other static inputs; changed_inputs names which, when recorded
    manifest_missing,      // the entry's manifest is gone or not an ordinary file
    integrity_mismatch,    // the manifest's bytes differ from what the entry recorded
    carried_plan_unusable, // the stored plan is not replayable and its measurement cannot be carried either
    live_admission_refused, // the stored plan is intact but this start's live admission refused it
    carried                // the same release runs from another location than the one that wrote the stored manifest:
                           // not replayed (it embeds that location), its measurement is sealed again here
};
const char* plan_reuse_outcome_name(PlanReuseOutcome outcome);

struct PlanReuse {
    PlanReuseOutcome outcome = PlanReuseOutcome::absent;
    std::filesystem::path manifest;          // set for a hit
    std::vector<std::string> changed_inputs; // static_key_changed: bounded names of the inputs that differ
    bool inputs_recorded = true;             // static_key_changed: false when the entry predates per-input digests
    std::string detail;                      // the refusal or reason text for the last two outcomes
};
// Inputs named in one line; the rest are counted.
inline constexpr size_t kReuseLineInputs = 8;
// The single stderr line for this outcome, without a newline: "bc-serve: stored plan reused ..." for a hit,
// "bc-serve: stored plan carried ..." for a carry, "bc-serve: no stored plan reused (<reason>); measuring" otherwise.
std::string plan_reuse_line(const PlanReuse& reuse);
nlohmann::json plan_reuse_json(const PlanReuse& reuse);

// Looks the named config's entry up against this start's static key. Whatever is wrong with the store is a
// classified miss, never an error: the caller measures and replaces it. `current_inputs` (static_input_digests)
// lets a key change name the inputs that moved.
PlanReuse lookup_stored_manifest(const std::filesystem::path& index, const std::string& static_key,
                                 const std::map<std::string, std::string>& current_inputs = {});

// RSC51: the two terms of a host pool that only the engine can state, as the last published measurement of a named
// config had them. The store's index is keyed by the static inputs, so this record is keyed by the config's name: it
// survives the key change that makes a start measure again. A hint for the first pool of that measurement and nothing
// else: it enters no plan key, manifest or provenance.
struct PoolTerms {
    std::string model_digest;  // container_identity() of the model they were measured with
    int64_t embedding_bytes = 0, staging_bytes = 0;
};
std::filesystem::path pool_terms_path(const std::filesystem::path& work_root, const std::string& config);
void write_pool_terms(const std::filesystem::path& path, const PoolTerms& terms);
// Empty for an absent or damaged record, a negative or missing term, or another model's.
std::optional<PoolTerms> read_pool_terms(const std::filesystem::path& path, const std::string& model_digest);

} // namespace bc::serving::session

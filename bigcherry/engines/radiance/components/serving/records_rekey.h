#pragma once
// One-time conversion of the named-config store from the model's stat identity (canonical path, size, mtime) to its container
// identity, so that moving a model keeps its stored plan. Run explicitly (bc-serve records-rekey) while each model is still at the
// path and mtime it was measured with; serving never computes the old identity. Delete this once every store has been converted.
#include "stored_manifest_cache.h"

#include <filesystem>
#include <string>

namespace bc::serving::session {

// The identity stored entries were keyed by before this conversion.
std::string stat_model_identity_before_rekey(const std::filesystem::path& model);

enum class RekeyOutcome { rekeyed, would_rekey, already_new, no_stored_plan };
const char* rekey_outcome_name(RekeyOutcome outcome);

// Moves the entry at old_index to new_index: a copy of the stored measurement whose attestation names new_key and new_model_digest.
// The old entry is removed only after the new one is written. `new_model_input` is this start's "model_artifact" input digest.
RekeyOutcome rekey_stored_measurement(const std::filesystem::path& old_index, const std::filesystem::path& new_index,
                                      const std::string& new_key, const std::string& new_model_digest,
                                      const std::string& new_model_input, bool dry_run);

}  // namespace bc::serving::session

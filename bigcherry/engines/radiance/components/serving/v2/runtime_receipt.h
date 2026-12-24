#pragma once
// Inactive S13 runtime receipt: separates the immutable S10 v2 manifest
// spec.handoff.placement.live_policy_state startup decision from actual runtime
// policy degradation / placement-stopped evidence. No v1 activation and no
// production linkage. Bounded snapshots are derived only from authoritative
// worker_epoch.h PlacementControl/PlacementJournal telemetry; missing evidence
// is fail-closed and never reported as successful runtime policy.
#include "serving_types.h"
#include "v2/error.h"
#include "../../kernel-shared/mailbox/moe_remote_shm.h"

#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::serving::v2 {

struct RuntimeSnapshot {
  std::string manifest_digest;
  uint64_t epoch = 0;
  uint64_t owner_generation_digest = 0;
  std::string owner_generation_digest_hex;
  uint32_t state = 0;
  uint32_t fault_code = 0;
  uint32_t fault_actor = 0;
  uint64_t transaction_id = 0;
  uint32_t cleanup_fault = 0;
  uint32_t cleanup_actor = 0;
  bool placement_stopped = false;
  bool degraded = false;
};

// One typed producer. The caller must supply the genuine worker_epoch
// PlacementControl and the matching current journal; no fallback fields or
// aliases are accepted. Missing, zero, mismatched or stale telemetry fails
// closed.
Result<nlohmann::json> publish_runtime_receipt(
    const std::string& run_id,
    const LivePolicyStartup& startup_decision,
    const std::string& manifest_content_digest,
    uint64_t epoch,
    uint64_t owner_generation_digest,
    const r3::moe_shm::PlacementControl& control,
    const r3::moe_shm::PlacementJournal& journal);

// Read the actual worker transport. Its control seqlock encloses both control
// and journal; a torn or unsealed observation must be refused.
Result<nlohmann::json> publish_live_runtime_receipt(
    const std::string& run_id,
    const LivePolicyStartup& startup_decision,
    const std::string& manifest_content_digest,   // evidence: the receipt records the manifest it ran under
    const std::string& segment_name,              // identity: the owner-selected segment the serving helpers created
    const void* mapping,
    size_t mapped_bytes);

} // namespace bc::serving::v2

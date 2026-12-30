#pragma once
/* Start-up check of a live engine memory plan against the manifest's expected one (spec §5.2, amendment 5; RSC08
 * acceptance). Typed, structured: invalid input is BC_CFG_INVALID_VALUE, stable drift BC_CFG_PLAN_MISMATCH, and a
 * live split that cannot hold what the plan requires BC_CFG_ADMISSION_REFUSED. The shared vectors in
 * docs/design/serving-manifest-v2/admission-vectors.json are the cases it must reproduce. */
#include "error.h"
#include "serving_types.h"

#include <cstdint>
#include <string_view>
#include <vector>

namespace bc::serving::v2 {

/* The KV share the refit raises toward: max(one full-length session's KV, ceil(kv_ceiling * ppm / 10^6)), without a
 * product past 2^63. A preference, not a requirement: no start is refused for a smaller pool. */
int64_t kv_preferred(int64_t kv_ceiling, int64_t kv_one_session, int64_t kv_backing_floor_ppm);

/* Host bytes one retained token costs, rounded up: what a retention target in tokens is turned into a host KV tier
 * size with (P1, S8). A tier slot holds every rank's part of an entry (host_kv_tier, RSC26), so its density is the
 * tier's own. kv_one_session is one rank's pool and understates it by the other ranks' shards; it serves only a model
 * with no tier slot, whose tier is 0 anyway. 0 when the plan gives no density. */
inline int64_t host_kv_bytes_per_token(const EnginePlan& plan, int64_t context_tokens) {
    const auto up = [](int64_t bytes, int64_t tokens) {
        return bytes > 0 && tokens > 0 ? (bytes - 1) / tokens + 1 : int64_t{0};
    };
    if (plan.host_kv_tier.slot_bytes > 0) return up(plan.host_kv_tier.slot_bytes, plan.host_kv_tier.block_tokens);
    return up(plan.kv_one_session.bytes, context_tokens);
}

/* The unowned expert bytes the host pool has to hold. An engine card whose VRAM keeps every expert beside one full-length
 * session of KV (the preferred share, kv_preferred) and its fixed weights and staging needs none of them from the pool:
 * 0 then. Otherwise all of them, as before: a card that cannot hold every expert (a layout with helpers, one with more
 * experts than the card has room for) sizes the pool exactly as it always did. The room is the plan's own stable terms,
 * so it does not depend on the pool the plan was measured with. */
int64_t unowned_experts_beyond_vram(const EnginePlan& plan, int64_t unowned_bytes, int64_t engine_ranks,
                                    int64_t kv_backing_floor_ppm);

/* The kv_backing_floor.fraction_ppm range, [0, 1000000): the one validator for the manifest's calibration value. */
Status check_kv_backing_floor_ppm(int64_t kv_backing_floor_ppm);

/* What an admitted start-up had to spare, and the resolved KV budget against one full-length session's KV. For the
 * engine's one start-up line; meaningful after check_engine_plan admitted. */
struct AdmissionMargins {
    int64_t required_total;   // statics + live experts + live stage + resolved KV
    int64_t claimable;        // live
    int64_t kv_resolved;      // live
    int64_t kv_one_session;
};
AdmissionMargins admission_margins(const EnginePlan& expected, const EnginePlan& live);

/* Refit elastic weights/KV to exact MiB pools, the KV share raised toward
 * kv_preferred as far as the experts can give above their floor.
 * Independent pool rounding must fit live claimable bytes; the measured
 * expert floor is never spent to make room, and a split that took the experts
 * below it (one session too large to fit beside it) is raised back to it. */
struct ServingPools {
    int64_t experts_bytes;
    int64_t kv_bytes;
    int64_t weights_mib;
    int64_t kv_mib;
};
// Per-rank scratch sizing for --plan-memory only. Keep the original pair in the plan key.
struct MeasurementPool {
    int64_t pool_mib;
    int64_t floor_bytes;
};
MeasurementPool measurement_pool(int64_t pool_mib, int64_t claimable, int64_t statics,
                                 int64_t stage, int64_t one_session, int64_t floor, int64_t unit);

Result<ServingPools> refit_serving_pools(int64_t claimable, int64_t statics,
                                                int64_t experts, int64_t stage,
                                                int64_t expert_floor, int64_t kv,
                                                int64_t kv_one_session, int64_t kv_ceiling,
                                                int64_t kv_backing_floor_ppm);

// A per-card budget has already placed this rank's experts. Retain that
// residency, including spare slots, when raising the common cache target.
struct RankPoolInput {
    int64_t claimable, statics, resident, spare, cache_ceiling;
    bool all_resident = true;
};
Result<std::vector<ServingPools>> refit_rank_pools(
    const std::vector<RankPoolInput>& ranks, int64_t stage, int64_t kv,
    int64_t one_session, int64_t ceiling, int64_t ppm);

/* S5's host allocation admission, measured at the same pre-weight decision.
 * No guessed RAM/pin cap or byte constants: call only with a readable bound
 * and the remaining allocations actually requested. */
Status check_host_room(std::string_view resource, int64_t available_bytes,
                       int64_t headroom_bytes,
                       const std::vector<std::pair<std::string, int64_t>>& components);

/* Checks, in order: every VRAM term a byte count (invalid value); stable facts by exact
 * equality - host consumers (name, bytes, residence, inventory), checkpoints, one session's KV, host_pool_mib, statics,
 * KV ceiling, card count and largest expert unit, card capacity as a minimum (plan
 * mismatch); then admission on the live split - experts >= the live expert_floor, claimable >= statics + experts + stage +
 * kv_resolved (admission refused). */
Status check_engine_plan(const EnginePlan& expected, const EnginePlan& live, std::string_view device_bdf = {});

}  // namespace bc::serving::v2

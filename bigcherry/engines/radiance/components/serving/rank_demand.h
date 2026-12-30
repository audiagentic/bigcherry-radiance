#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace bc::serving {

struct EngineRankGpuDemand {
    std::string bdf;
    int64_t required_bytes = 0;
    int64_t fixed_bytes = 0;
    int64_t claimable_bytes = 0;
    // The engine's expert plane on this rank and the aligned bytes of one routed expert's shard there (RUM36; the unit is 0 for
    // a dense model, which has none). Both or neither: a record from before they existed has neither and cannot size an
    // engine reservation.
    std::optional<int64_t> expert_plane_bytes;
    std::optional<int64_t> expert_unit_bytes;
    // This rank's own routed experts and how many of those bytes its final weights pool is sure to hold: all of them, or
    // 0 when they do not all fit with their spare slots (NCK27). Both or neither, as above.
    std::optional<int64_t> engine_expert_bytes;
    std::optional<int64_t> engine_expert_resident_bytes;
    std::string evidence;
};

struct EngineRankDemand {
    int64_t resident_other_bytes = 0;
    // Resolved by the actual engine placement planner during --plan-memory.
    // Missing only in older explicit-placement records; auto must not guess.
    std::optional<std::string> ngram_placement;
    // The context length the engine decided for a config that states no max-model-len (RSC42); absent when it states one.
    std::optional<uint32_t> context_tokens;
    std::vector<EngineRankGpuDemand> gpu;
};

/* Decode rad0011's exact per-engine-rank demand wire and bind it to selected BDF order. */
// Seal the actual native engine tier. An auto intent may be resolved only by
// the engine's authenticated --plan-memory rank receipt, never inferred by
// the writer from a default or a BigCherry host-memory heuristic.
std::string admitted_ngram_placement(const EngineRankDemand& measured, bool has_pinned_ngram,
                                     const std::string& requested);

/* Whether every engine rank reports that its final pool holds all of its experts (NCK27). False when any rank says less, has
 * none, or carries no such facts. */
bool every_rank_holds_its_experts(const EngineRankDemand& measured);

/* Whole expert slots reported on one rank, including any capacity limit imposed by the engine. */
std::optional<uint64_t> measured_expert_slots(const EngineRankGpuDemand& gpu);

/* How many routed experts every rank can hold at once: the smallest floor(plane / unit) over the ranks (tensor-parallel puts
 * each expert on every rank). Throws, naming "remeasure", when a rank carries no expert-plane facts. */
uint64_t engine_resident_units(const EngineRankDemand& measured);

/* What the first, ordinary measure of a start says about holding experts on the engine ranks (RUM36 slice 2). `derived`: every rank
 * can hold `units` (> 0) routed experts, so the start measures once more with them reserved. `no_room`: the smallest rank
 * holds none (a dense model, or a plane smaller than one unit); `facts_missing`: a rank carries no expert-plane facts. Both of
 * those seal the first measure as it is, which is exactly the single-pass plan; so does `helper_would_be_empty`: with `units`
 * reserved the owner planner leaves a helper no expert, and such a helper can be neither started nor measured (RSC51). The reason is only ever read from the receipt:
 * there is no constant and no per-model switch. `measure_refused` and `room_shrank` are the reasons the remeasure with experts reserved
 * was given up for the single-pass plan (it failed, or it no longer holds the reserved count). */
enum class EngineFirstReason { derived, no_room, facts_missing, measure_refused, room_shrank, helpers_hold_all, helper_would_be_empty };
struct EngineFirstDerivation {
    EngineFirstReason reason = EngineFirstReason::facts_missing;
    uint64_t units = 0;
};
EngineFirstDerivation derive_engine_first(const EngineRankDemand& measured);
/* Bound a derived reservation by the model. Reserving every routed expert would leave the declared helpers none, which the
 * owner selector refuses: when the ranks have room for all `routed`, the helpers keep as many as the first measure gave them
 * (`helper_held`, their budgets' own answer) and the engine reserves the rest, so it holds the hottest and the helpers the
 * coldest. `helpers_hold_all`: they held every one, so there is nothing to reserve and the first measure is the plan. */
EngineFirstDerivation bound_engine_first(EngineFirstDerivation derived, uint64_t routed, uint64_t helper_held);
/* A head's measured selection provides the bytes per startable expert. The
 * retry lets those heads fill first, then releases one unit per empty helper.
 * The caller verifies that the resulting owner map really starts every helper. */
struct HelperExpertRoom {
    uint64_t budget_bytes;
    uint64_t assigned_bytes;
    uint64_t assigned_units;
};
std::optional<uint64_t> reduce_engine_reservation(uint64_t units, uint64_t required_local,
                                                  const std::vector<HelperExpertRoom>& helpers);
const char* engine_first_reason_name(EngineFirstReason reason);

EngineRankDemand decode_engine_rank_demand(const nlohmann::json& record,
                                           const std::vector<std::string>& ordered_bdfs,
                                           const std::string& where);

}  // namespace bc::serving

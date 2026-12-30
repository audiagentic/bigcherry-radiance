#pragma once
#include <cstdint>
#include "host_kv_setting.h"
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::serving {

// A limit of the ledger refuses the plan. With HostPoolShortage, the preflight and the engine's room refusal it sends a
// predicted host pool back to the configured one (RSC51); any other failure of a writer ends the start.
struct HostLedgerRefused : std::runtime_error { using std::runtime_error::runtime_error; };

// Refuse unrepresentable host accounting before an aggregate can wrap.
inline uint64_t host_bytes_add(uint64_t a, uint64_t b, const std::string& name) {
    if (b > std::numeric_limits<uint64_t>::max() - a)
        throw std::runtime_error("host memory plan refused: " + name + " overflow");
    return a + b;
}
inline uint64_t host_bytes_mul(uint64_t a, uint64_t b, const std::string& name) {
    if (b && a > std::numeric_limits<uint64_t>::max() / b)
        throw std::runtime_error("host memory plan refused: " + name + " overflow");
    return a * b;
}

// Contract uint ceiling: integers exactly representable by binary64.
inline constexpr int64_t kWireUintMax =
    (int64_t{1} << std::numeric_limits<double>::digits) - 1;

/* How a host consumer holds its memory, which decides the limits it counts against:
 *   pinned   driver-pinned memory a card reads (a userptr mapping): MemAvailable, every memory cgroup and the
 *            amdgpu pin cap; RLIMIT_MEMLOCK does not count it
 *   mlocked  an mlock()ed copy: MemAvailable, every memory cgroup and RLIMIT_MEMLOCK (unless CAP_IPC_LOCK)
 *   pageable ordinary memory: MemAvailable and every memory cgroup */
enum class Residence { pinned, mlocked, pageable };

struct HostConsumer {
    std::string name;
    uint64_t bytes = 0;
    Residence residence = Residence::pageable;
    std::string from;   // the function that sized it: "engine plan (rad0011: size_checkpoint_store)", ...
    std::string remedy; // what an operator can change to shrink it, named in a refusal; "" for none
};

/* The engine's checkpoint store: pinned linear-state snapshots it sizes itself at start-up from the room the plan
 * leaves (size_checkpoint_store). The ledger plans its size before the host KV tier takes the rest. */
struct CheckpointStore {
    uint64_t slot_bytes = 0, floor_slots = 0, want_slots = 0;
    std::string from;
    // calibration.checkpoint_share: "want" plans want_slots; "floor" plans floor_slots; "tier_first" gives the host KV
    // tier its calibrated target first and the store the remainder, up to the slot target; "resumable" plans want_slots
    // for the running sessions and half the bytes of the cached pages (VRAM and tier) for the conversations they hold.
    std::string share = "want";
    std::string share_from;
    uint64_t cache_vram_bytes = 0;   // the paged KV held in VRAM, counted in host bytes
    uint64_t target_slots = 0;       // tier_first: optional total for retained conversations, including the running want
};

/* The bytes of snapshots a store holds beyond the running sessions' for `vram` bytes of pages and a tier of `tier`, when
 * tier and these snapshots share `room`: half the pages' bytes. */
uint64_t idle_store(uint64_t room, uint64_t vram, uint64_t tier);
struct TierSplit {
    uint64_t tier = 0, idle = 0;
};
/* The tier (up to `target`) and the extra snapshots sized together: both as wanted when they fit, else equal shares of
 * the room, and what the snapshots leave goes back to the tier. */
TierSplit split_store(uint64_t room, uint64_t vram, uint64_t target, uint64_t minimum);

struct LedgerInputs {
    nlohmann::json host_facts;               // detect()'s "host" object
    uint64_t reserve_mib = 0;                // memory.host_reserve_mib
    std::vector<HostConsumer> consumers;     // every planned host consumer except checkpoints and the host KV tier
    CheckpointStore checkpoints;
    bool retention_keep = true;              // service.retention: keep finished sessions in the host KV tier
    uint64_t min_tier_bytes = 0;             // below this the tier holds no complete block: it is 0
    uint64_t tier_target_bytes = 0;          // calibration.host_kv_tier.target_mib (tier_first), or the tier's size (resumable)
    bool split_tier = false;                 // resumable: tier_target_bytes is a wish, to be sized with the store (split_store)
    uint64_t pin_margin_bytes = 0;           // resumable: left free under the pin cap by all it hands out: the engine re-reads the room
};

struct Ledger {
    uint64_t host_kv_mib = 0;
    uint64_t checkpoint_slots = 0;
    nlohmann::json explain;                  // limits, consumers, checkpoints, reserve, tier and why
    uint64_t pinned_room_bytes = 0;           // shared by any remaining pool and the KV tier
};

/* The host RAM plan: every consumer, the checkpoint store and the reserve against each limit it counts under; the
 * host KV tier takes the room left. The store is planned at its calibrated share (want by default); when that would
 * leave the tier less than its minimum allocation it shrinks toward its floor first, and only then does the tier
 * fall to 0. Refuses (with the largest consumer named) when the consumers, the floor and the reserve do not fit. */
Ledger host_ledger(const LedgerInputs& in);

/* Evaluate a fixed amount or measured cache/session multiplier, then cap by room,
 * checkpoint-backed history and exact wire bytes. No concurrency or pool-plus-one
 * minimum; require one complete block. slot_bytes already sums every rank. */
struct HostKvDemand {
    uint64_t slot_bytes = 0, block_tokens = 0;  // the plan's host_kv_tier
    uint64_t checkpoint_slots = 0, max_context = 0;  // 0 slots: no snapshot requirement
    uint64_t pool_tokens = 0; // measured paged VRAM cache, host slot_bytes already aggregate all ranks
};
struct HostKvSize {
    uint64_t mib = 0;
    std::string why;
};
HostKvSize size_host_kv(const HostKvDemand& demand, uint64_t room_mib,
                        const nlohmann::json& setting, const std::string& auto_expression);

/* The request for a tier that nothing states: "auto" where it asks for more than `fixed_mib`, else `fixed_mib`. What the
 * two ask for is compared before free memory and checkpoints limit either. */
nlohmann::json unstated_host_kv(const HostKvDemand& demand, uint64_t fixed_mib, const std::string& auto_expression);

}  // namespace bc::serving

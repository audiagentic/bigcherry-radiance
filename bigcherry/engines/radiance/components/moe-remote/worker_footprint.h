#pragma once
// The helper's own device memory besides its expert arena (RAD49): the prepared lanes, the two pointer-table banks, the frozen
// runtime slot map and the one incoming expert slot. One card-free definition for the worker (moe_remote_gpu.h sizes and checks
// its allocations against it) and for bc-serve (serving.cpp derives a layout's omitted budget-mib from it), so the expert budget
// the owner planner fills is the one the helper can hold: budget = card VRAM - archs.yaml reserve-mib - fixed_bytes(...).
//
// Not in it: the kernel plugins' per-lane scratch (the plugin sizes it at run time) and the HIP context and code objects; the
// arch's reserve-mib covers those, and the worker's start-up check (worker_slot_pool.h check_device_memory) still compares the
// whole of it with the card's real free VRAM.
#include "moe_remote_shm.h"
#include "worker_generation_tables.h"

#include <algorithm>
#include <string>
#include <stdexcept>
#include <array>
#include <cstdint>
#include <vector>

namespace r3::worker_footprint {

 using r3::moe_shm::kSmallClasses;

/* The model shape the buffers are sized from. */
struct Shape {
    uint64_t layers = 0, experts = 0, hidden = 0, intermediate = 0, top_k = 0, act_group = 0;
};
/* The lanes a helper prepares: the small classes' fixed row counts, the large lane's capacity, and which lanes are open. */
struct Lanes {
    std::array<uint32_t, kSmallClasses> small_rows{};
    uint32_t small_count = 0, large_rows = 0;
    std::vector<bool> open;
    bool prequeue = false;      /* the small lanes pre-queue: their tables are counted */
};

/* Lanes this helper serves: its own slots, slot_of(helper_index, r, world) for every engine rank r; a small class beyond `classes`
 * has none. With power save off the worker opens every protocol lane (r3_moe_worker.cpp lanes_open). */
inline std::vector<bool> served_lanes(uint32_t helper_count, uint32_t helper_index, uint32_t world, uint32_t classes,
                                      bool power_save = true) {
    using namespace r3::moe_shm;
    v26::Counts count{};
    if (helper_index >= helper_count || classes > kSmallClasses ||
        v26::counts_for({helper_count, world}, &count) != v26::Refusal::None)
        return {};
    std::vector<bool> s(count.lanes);
    for (uint32_t lane = 0; lane < count.lanes; ++lane) {
        const uint32_t slot = lane % count.slots;
        const bool mine = !power_save || slot_helper(slot, world) == helper_index;
        s[lane] = mine && !(lane_is_small(lane, count.slots) &&
                            lane_class(lane, count.slots) >= classes);
    }
    return s;
}

/* The small-lane classes a helper prepares (RAD12): its lanes/small_lanes list (up to kSmallClasses positive values, ascending;
 * anything else throws), else the one
 * class of handoff.small_rows within the large lane's capacity. The worker takes its classes from here, and bc-serve the
 * footprint it derives a budget with, from the same helper settings. */
struct SmallClasses {
    std::array<uint32_t, kSmallClasses> rows{};
    uint32_t count = 0;
};
inline SmallClasses small_classes(const std::vector<uint32_t>& small_lanes, uint32_t small_rows, uint32_t max_rows) {
    SmallClasses c;
    if (small_lanes.empty()) {
        c.rows[0] = std::min(small_rows, max_rows);
        c.count = 1;
    } else {
        if (small_lanes.size() > kSmallClasses)
            throw std::invalid_argument("small_lanes takes at most " + std::to_string(kSmallClasses) + " row thresholds");
        for (uint32_t v : small_lanes) {
            if (v == 0 || (c.count && v <= c.rows[c.count - 1]))
                throw std::invalid_argument("small_lanes must be positive and strictly ascending");
            c.rows[c.count++] = v;
        }
    }
    return c;
}

/* The lanes a helper prepares from its lane settings, the way r3_moe_worker opens them (power save: its own slots only). */
inline Lanes lanes_for(const SmallClasses& classes, uint32_t max_rows, uint32_t helpers, uint32_t index, uint32_t world,
                       bool power_save, bool prequeue = false) {
    Lanes l;
    l.prequeue = prequeue && power_save;   /* a helper pre-queues only on lanes of its own */
    l.small_rows = classes.rows;
    l.small_count = classes.count;
    l.large_rows = max_rows;
    l.open = served_lanes(helpers, index, world, classes.count, power_save);
    return l;
}

/* The lane's chunk counters cover its configured capacity, not the protocol maximum. This one C++17
 * formula sizes allocation, clearing and footprint accounting alike. */
constexpr uint64_t chunk_counter_bytes(uint64_t rows) {
    return ((rows + r3::moe_shm::kCombineChunkRows - 1) / r3::moe_shm::kCombineChunkRows) * sizeof(uint32_t);
}

/* One lane's work buffers (moe_remote_gpu.h ensure_lane_buffers: the sampled request's expert counts, the row mask, the compare path's
 * staged activation, its stats, publish limit and, on the large lane, the chunk counters) for `rows` rows. The native pass's own
 * routing, gate/up, middle and down buffers belong to its program and are counted by the plugin scratch, not here. */
inline uint64_t lane_bytes(const Shape& s, uint64_t rows, bool large) {
    const uint64_t H = s.hidden, E = s.experts;
    uint64_t n = 0;
    n += E * 4 + rows;                            /* counts, row mask */
    n += rows * H * 2;                            /* bf16 activations */
    n += rows * H + rows * (H / s.act_group) * 4; /* exact E4M3 activations and their scales */
    n += 3 * sizeof(uint64_t) + sizeof(uint32_t); /* stats, publish limit */
    if (large) n += chunk_counter_bytes(rows);
    return n;
}

/* CPU-testable allocation contract shared by the GPU lane preparer and the stub-allocator test.
 * Scratch is plugin-owned and excluded; all other per-lane buffers are requested here. */
template <typename Work>
inline bool ensure_lane_buffers(Work& w, const Shape& s, uint64_t rows, bool large) {
    const uint64_t E = s.experts, H = s.hidden, G = s.act_group;
    return w.d_counts.ensure(E * sizeof(uint32_t)) &&
           w.d_rowmask.ensure(rows) &&
           w.d_act.ensure(rows * H * sizeof(uint16_t)) &&
           w.d_aq.ensure(rows * H) &&
           w.d_as.ensure(rows * (H / G) * sizeof(uint32_t)) &&
           w.d_stats.ensure(3 * sizeof(uint64_t)) &&
           w.d_publish_limit.ensure(sizeof(uint32_t)) &&
           (!large || w.d_chunk_cnt.ensure(chunk_counter_bytes(rows)));
}

/* One pre-queued small lane's device tables (moe_remote_gpu.h prepare_prequeue): an address for each claimed table entry
 * (at most four planes an expert), its source for every layer, one live flag for each layer's expert and a state word. */
constexpr uint64_t kExpertPlanes = 4;
inline uint64_t prequeue_table_bytes(const Shape& s) {
    const uint64_t entries = kExpertPlanes * s.experts;
    return sizeof(void*) * entries * (s.layers + 1) + uint64_t(s.layers) * s.experts + sizeof(uint32_t);
}

/* Every open lane's work buffers (the plugin scratch is not included; see the header comment). */
inline uint64_t lanes_bytes(const Shape& s, const Lanes& l) {
    using namespace r3::moe_shm;
    uint64_t n = 0;
    const uint32_t slots = uint32_t(l.open.size() / kClasses);
    if (!slots || l.open.size() != size_t(slots) * kClasses) return UINT64_MAX;
    for (uint32_t lane = 0; lane < l.open.size(); ++lane) {
        if (!l.open[lane]) continue;
        const uint32_t cls = lane_class(lane, slots);
        if (cls < kSmallClasses && cls >= l.small_count) continue;
        const uint64_t cap = cls < kSmallClasses ? l.small_rows[cls] : l.large_rows;
        n += lane_bytes(s, cap, cls == kSmallClasses);
    }
    return n;
}

/* The open small lanes: each size class once for every engine card. These are the lanes that pre-queue. */
inline uint32_t open_small_lanes(const Lanes& l) {
    using namespace r3::moe_shm;
    const uint32_t slots = uint32_t(l.open.size() / kClasses);
    if (!slots || l.open.size() != size_t(slots) * kClasses) return 0;
    uint32_t n = 0;
    for (uint32_t lane = 0; lane < l.open.size(); ++lane) {
        const uint32_t cls = lane_class(lane, slots);
        n += l.open[lane] && cls < kSmallClasses && cls < l.small_count;
    }
    return n;
}
inline uint64_t prequeue_bytes(const Shape& s, const Lanes& l) {
    return l.prequeue ? open_small_lanes(l) * prequeue_table_bytes(s) : 0;
}

/* The two generation banks of per-layer pointer tables (DeviceLayerTables: four parity pairs and the slot-map pointer) and their
 * per-parity expert tables. */
constexpr uint64_t kDeviceLayerTablesBytes = 9 * sizeof(void*);
inline uint64_t pointer_bank_bytes(const Shape& s) {
    return uint64_t(r3::worker_tables::kGenerations) *
           (s.layers * kDeviceLayerTablesBytes + s.layers * 2u * 4u * (s.experts / 2u) * sizeof(void*));
}
inline uint64_t slot_map_bytes(const Shape& s) { return s.layers * s.experts * sizeof(uint16_t); }

/* An expert slot's stride bound from its device-layout bytes: the worker rounds each of its four planes (gate/up and down, code
 * and scale) to 256 bytes (moe_remote_gpu.h arena_round), so the stride is at most the bytes plus 4 x 255. */
constexpr uint64_t kPlaneRound = 256;
inline uint64_t stride_bound(uint64_t expert_bytes) { return expert_bytes + 4 * (kPlaneRound - 1); }

/* The helper's device memory besides its expert arena: lanes, their pre-queue tables, pointer banks, slot map and one
 * incoming slot of `stride`. */
inline uint64_t fixed_bytes(const Shape& s, const Lanes& l, uint64_t stride) {
    return lanes_bytes(s, l) + prequeue_bytes(s, l) + pointer_bank_bytes(s) + slot_map_bytes(s) + stride;
}

/* The expert budget a card can hold: what the arch reserve leaves of its VRAM, less the helper's own fixed memory; 0 when that
 * leaves nothing. */
inline uint64_t expert_budget_bytes(uint64_t card_bytes, uint64_t reserve_bytes, uint64_t fixed) {
    if (card_bytes <= reserve_bytes) return 0;
    const uint64_t avail = card_bytes - reserve_bytes;
    return avail > fixed ? avail - fixed : 0;
}

}  // namespace r3::worker_footprint

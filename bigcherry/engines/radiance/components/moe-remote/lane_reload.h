/* RSC57: when a small lane's queue is reloaded. A queue of a card without MES can fail to start packets it was given after
 * it had been empty; a reload starts them. Pure: the calls are the caller's. */
#pragma once
#include "lane_stall.h"
#include <algorithm>
#include <cstdint>
#if defined(__HIPCC__) || defined(__CUDACC__)
#define R3_LANE_RELOAD_HD __host__ __device__
#else
#define R3_LANE_RELOAD_HD
#endif

namespace r3 { namespace lane_reload {

/* What a front stores: its arm generation and its sequence, one 64-bit store. */
R3_LANE_RELOAD_HD constexpr uint64_t stamp(uint32_t generation, uint32_t sequence) { return (uint64_t(generation) << 32) | sequence; }

/* Whether no front of arm `generation` at or past `sequence` has stored the word. */
constexpr bool behind(uint64_t word, uint32_t generation, uint32_t sequence) {
    return uint32_t(word >> 32) != generation ? int32_t(uint32_t(word >> 32) - generation) < 0
                                              : int32_t(uint32_t(word) - sequence) < 0;
}

/* The wait after which an unstarted front is not waiting for anything normal: the larger of the slowest reload and the
 * slowest publication to release measured here. A lane that has not measured a release yet (its first request) gets the
 * wait lane_stall.h calls a stall. 0 with no reload timed: no net (a card with MES, or no reload call). */
constexpr uint64_t bound_us(uint64_t slowest_reload, uint64_t slowest_release) {
    const uint64_t release = slowest_release ? slowest_release : r3::lane_stall::kStallMs * 1000u;
    return slowest_reload ? (slowest_reload > release ? slowest_reload : release) : 0;
}

/* A reload call that failed is tried again after another wait; after this many in a row the lane cannot be freed. */
constexpr uint32_t kFailedCalls = 3;

/* One lane's watch on its oldest open request. */
struct Watch {
    uint32_t sequence = 0;          /* 0: nothing watched */
    uint64_t since_us = 0;
    uint64_t slowest_release = 0;
    bool released = false, freed = false;
    uint32_t failed = 0;            /* reload calls of the net that failed, in a row */

    /* The oldest open request, first seen at `now_us`. */
    void open(uint32_t seq, uint64_t now_us) {
        if (seq == sequence) return;
        sequence = seq;
        since_us = now_us;
        released = freed = false;
    }
    /* Its front was released, or it was answered. A request the net had to free counts for nothing. */
    void release(uint64_t now_us) {
        if (!sequence || released || freed) return;
        released = true;
        slowest_release = std::max<uint64_t>(slowest_release, std::max<uint64_t>(1, now_us - since_us));
    }
    /* The net's reload call returned, `ok` or not. A request counts as freed only by a call that succeeded. True when
     * the calls have failed too often and the helper is to stop. */
    bool reloaded(bool ok, uint64_t now_us) {
        if (ok) { freed = true; failed = 0; return false; }
        since_us = now_us;
        return ++failed >= kFailedCalls;
    }
    /* The call did nothing and did not fail (no such call in this build, or a card with MES): wait the bound again. */
    void waited(uint64_t now_us) { since_us = now_us; }
    bool overdue(uint64_t now_us, uint64_t slowest_reload) const {
        const uint64_t bound = bound_us(slowest_reload, slowest_release);
        return sequence && !released && !freed && bound && now_us - since_us > bound;
    }
};

}} // namespace r3::lane_reload
#undef R3_LANE_RELOAD_HD

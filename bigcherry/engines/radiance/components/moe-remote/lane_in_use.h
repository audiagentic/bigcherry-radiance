/* RSC56 section 15 step B: which of a slot's small lanes works ahead. Only that lane keeps requests queued before they
 * are published; the others queue a request when it arrives. An armed lane costs the lane that is working time on the
 * card. Pure: the calls are the caller's. */
#pragma once
#include <cstdint>

namespace r3 { namespace lane_in_use {

constexpr uint32_t kClasses = 4;

/* One slot's small lanes, by size class. Not thread safe. */
struct Choice {
    uint32_t main = 0;                /* the smallest class at a start: one client's steps */
    uint32_t total = 0, seen[kClasses] = {};

    /* `n` requests of class `cls` finished. After `window` of them (two steps' worth) the class that took more than half
     * becomes the main one; with no such class the main one stays. */
    uint32_t finished(uint32_t cls, uint32_t n, uint32_t window) {
        if (cls >= kClasses) return main;
        seen[cls] += n;
        total += n;
        if (total < window) return main;
        for (uint32_t c = 0; c < kClasses; ++c)
            if (seen[c] > total / 2) main = c;
        for (uint32_t& s : seen) s = 0;
        total = 0;
        return main;
    }
};

/* Whether a lane queues request `next` now, `done` being its last finished one and `published` the engine's last: the
 * main lane up to `depth` requests ahead, any other lane only what has been published. With one small lane it is the main
 * one for good (every completion is its class's), and this is the rule it had before. */
constexpr bool queue_now(uint32_t next, uint32_t done, uint32_t depth, bool main, uint32_t published) {
    return next - done - 1u < depth && (main || static_cast<int32_t>(next - published) <= 0);
}

/* The waits a lane queued ahead, released inside a burst. `lane` gives done() (the last finished request), limit(n)
 * (publish nothing above n) and drain() (wait for the stream). The engine may write request_sequence meanwhile, so it
 * is left alone: the limit, which the waiting kernel checks, ends the waits. A front released before it saw the limit
 * still publishes, so the last finished request is read again after the drain and the claim is told of it (limit, then
 * drain again) before the limit may be opened. `done` gets the request the lane goes on after. False on a failed call. */
template <class Lane>
bool release(Lane& lane, uint32_t* done) {
    const uint32_t last = lane.done();
    if (!lane.limit(last) || !lane.drain()) return false;
    const uint32_t now = lane.done();
    if (now != last && (!lane.limit(now) || !lane.drain())) return false;
    *done = now;
    return true;
}

}} // namespace r3::lane_in_use

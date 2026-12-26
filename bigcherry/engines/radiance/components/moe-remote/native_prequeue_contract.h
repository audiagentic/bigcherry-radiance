#pragma once
#include <cstdint>
#include <limits>

namespace r3::native_prequeue {

/* What a helper's preparation came to (RSC54). Until a lane's claim is taken nothing is owned, so a refused step leaves that
 * lane on the stock path, which rebinds its weights every step. A claim cannot be given back: a failure after one is a
 * fault of the helper. */
enum class Prepared { On, NotUsed, Fault };
inline Prepared prepared(bool claimed_lane_failed, uint32_t lanes_on) {
    return claimed_lane_failed ? Prepared::Fault : lanes_on ? Prepared::On : Prepared::NotUsed;
}

// A table claim is valid only for a stable resident generation. The worker
// holds the owning Runner and its resident views until the stream has drained.
class Claim {
public:
    bool arm(uint32_t bank, uint64_t epoch, bool stable, bool valid_bank) {
        if (armed_ || !stable || !valid_bank || !epoch) return false;
        bank_ = bank;
        epoch_ = epoch;
        last_queued_ = 0;
        limit_ = std::numeric_limits<uint32_t>::max();
        cancelling_ = false;
        drained_ = false;
        armed_ = true;
        return true;
    }
    // Live placement: after a move commits, the same claim serves the new resident generation. Only a drained, idle
    // claim may retarget (nothing queued against the old tables is still in flight, nothing is cancelling), the epoch
    // must advance, and the new generation must be stable and name a valid bank. The queue sequence restarts, as it
    // does on arm. Anything else leaves the old generation armed and unchanged.
    bool retarget(uint32_t bank, uint64_t epoch, bool stable, bool valid_bank) {
        if (!armed_ || cancelling_ || !drained_ || !stable || !valid_bank || epoch <= epoch_) return false;
        bank_ = bank;
        epoch_ = epoch;
        last_queued_ = 0;
        return true;
    }
    bool enqueue(uint32_t sequence) {
        if (!armed_ || cancelling_ || !sequence ||
            (last_queued_ && sequence <= last_queued_)) return false;
        last_queued_ = sequence;
        drained_ = false;
        return true;
    }
    bool matches(uint32_t bank, uint64_t epoch) const {
        return armed_ && bank == bank_ && epoch == epoch_;
    }
    bool cancel(uint32_t last_published) {
        // Nothing queued since arm or retarget (last_queued_ 0) bounds nothing: the ring's published sequence runs on
        // across a retarget, and a park or forced drain then must still hold at it.
        if (!armed_ || (last_queued_ && last_published > last_queued_)) return false;
        cancelling_ = true;
        limit_ = last_published;
        drained_ = false;
        return true;
    }
    bool may_publish(uint32_t sequence) const {
        return armed_ && (!cancelling_ || sequence <= limit_);
    }
    void stream_drained() { drained_ = true; }
    bool resume() {
        if (!armed_ || !cancelling_ || !drained_) return false;
        // Park/drain discarded waits queued above the publication fence.
        // The worker will queue those same sequence numbers on reopen.
        last_queued_ = limit_;
        cancelling_ = false;
        limit_ = std::numeric_limits<uint32_t>::max();
        return true;
    }
    bool release() {
        if (!armed_ || !drained_) return false;
        armed_ = false;
        return true;
    }
    uint32_t limit() const { return limit_; }
    bool armed() const { return armed_; }
private:
    uint32_t bank_ = 0;
    uint64_t epoch_ = 0;
    uint32_t last_queued_ = 0;
    uint32_t limit_ = std::numeric_limits<uint32_t>::max();
    bool armed_ = false;
    bool cancelling_ = false;
    bool drained_ = false;
};
} // namespace r3::native_prequeue

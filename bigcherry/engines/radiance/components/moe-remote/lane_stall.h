#pragma once

// RSC57: what a large lane's thread is doing, read by another thread of the helper when the engine's request is not
// served. A large lane's thread stores its stage and the last request number it took; a small lane's thread, awake
// anyway, compares them with the engine's request word and says so once. Host only, no device work, no includes of
// the worker: r3_lane_stall_test builds it alone.
#include <atomic>
#include <cstdint>
#include <mutex>

namespace r3::lane_stall {

enum class Stage : uint32_t { Waiting, Preparing, Launched, Combining, Draining, Collecting };

inline const char* stage_name(Stage s) {
    static constexpr const char* names[] = {"waiting", "preparing", "launched", "combining", "draining", "collecting"};
    return names[static_cast<uint32_t>(s)];
}

/* A large request takes milliseconds; the engine gives up after 60 s. */
constexpr uint64_t kStallMs = 2000;
/* The least time between two looks of one helper. */
constexpr uint64_t kLookMs = 100;

struct Seen { uint32_t asked = 0, taken = 0; Stage stage = Stage::Waiting; };

class Watch {
public:
    /* The lane's own thread. */
    void set(Stage s) { stage_.store(s, std::memory_order_relaxed); }
    void take(uint32_t sequence) {
        set(Stage::Preparing);
        taken_.store(sequence, std::memory_order_release);
    }
    /* Any other thread, with the engine's request word. True once for each state that has lasted kStallMs: a request
     * the thread has not taken, or one it took and has not finished. A look older than the last one
     * is dropped, with its request word, and changes nothing. */
    bool poll(uint32_t asked, uint64_t now_ms, Seen* seen) {
        std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
        if (!lock || now_ms < last_) return false;
        last_ = now_ms;
        const uint32_t taken = taken_.load(std::memory_order_acquire);
        const Stage stage = stage_.load(std::memory_order_relaxed);
        const bool behind = static_cast<int32_t>(asked - taken) > 0;
        if (!behind && stage == Stage::Waiting) { open_ = false; return false; }
        /* One state is one pair of numbers: a stage that moves on within a request does not restart the clock. */
        if (!open_ || asked != asked_ || taken != taken_seen_) {
            open_ = true;
            reported_ = false;
            asked_ = asked;
            taken_seen_ = taken;
            since_ = now_ms;
            return false;
        }
        if (reported_ || now_ms - since_ < kStallMs) return false;
        reported_ = true;
        *seen = {asked, taken, stage};
        return true;
    }

private:
    std::atomic<Stage> stage_{Stage::Waiting};
    std::atomic<uint32_t> taken_{0};
    std::mutex mu_;
    bool open_ = false, reported_ = false;
    uint32_t asked_ = 0, taken_seen_ = 0;
    uint64_t since_ = 0, last_ = 0;
};

/* The one gate to a helper's looks, shared by the threads that take them: one look at a time, at least kLookMs apart,
 * its time read with the gate held. So looks are in order, and a second sample of a queue is kLookMs after the first. */
class Gate {
public:
    /* `clock` gives milliseconds; `look(now)` runs when one is due and no other thread is looking. */
    template <class Clock, class Look>
    void pass(Clock&& clock, Look&& look) {
        if (clock() < next_.load(std::memory_order_relaxed)) return;   /* not due: no lock in the idle spin */
        std::unique_lock<std::mutex> lock(mu_, std::try_to_lock);
        if (!lock) return;
        const uint64_t now = clock();
        if (now < next_.load(std::memory_order_relaxed)) return;
        next_.store(now + kLookMs, std::memory_order_relaxed);
        look(now);
    }

private:
    std::mutex mu_;
    std::atomic<uint64_t> next_{0};
};

}  // namespace r3::lane_stall

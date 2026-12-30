/* trace_record.h -- records the shape of real KV cache traffic for offline replay (RSC67). Off unless --kv-trace is
 * given. The file holds numbers only: no text, token ids or hashes.
 *
 * A line per event, times in microseconds since the start, `step` the scheduler's step counter:
 *
 *   H 1 key=value ...                          the engine's sizes and rules
 *   A t step req prompt_tokens P N             arrival, once accepted
 *   L t step req hit_tokens resume_tokens      a real admission; a preempted request has several
 *   S t step req position                      a snapshot wanted at `position` tokens, kept or not
 *   T t step req                               first token
 *   F t step req total_tokens status P N       release (may trail the free of its blocks by some steps)
 *   D t dropped=n                              events lost to a full queue
 *   Z t reason=size|io                         recording stopped
 *
 * `P N` is a chain of blocks: it continues block P (0: from the start), then N blocks not seen before, numbered on
 * from the last new one. A request that ends before admission has A and F and no L.
 * The optional H fields checkpoint_policy, copy_limit and copy_beside name the engine's retention policy
 * and copy limits for flushes and beside a step. A copy_limit of zero means the copy pump was off.
 * The optional prefill_governor field names the running prompt order. The trace's admission events
 * already reflect the governor's admission gate.
 *
 * The callers hold the scheduler's lock, so a call only copies its ids into a queue bounded in bytes; a writer thread
 * hashes, numbers and writes. Nothing blocks or fails a request. */
#pragma once

#include "mem/prefix.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace bc::kv_trace {

class Recorder {
public:
    struct Options {
        std::string dir;              /* created files are mode 0600 */
        int64_t max_bytes = 0;        /* the file and the writer's block numbers together */
        int64_t queue_bytes = 0;      /* ids waiting for the writer */
        int32_t block_tokens = 0;
        std::vector<std::string> header;   /* each written after "H 1 " */
    };

    /* Null, with `error` set, where the file cannot be made. */
    static std::unique_ptr<Recorder> open(const Options& options, std::string* error);
    ~Recorder();

    void arrival(int64_t step, uint64_t id, const std::vector<int32_t>& prompt,
                 const std::vector<rad::MMContentKey>& keys);
    void admission(int64_t step, uint64_t id, int64_t hit_tokens, int64_t resume_tokens);
    void snapshot(int64_t step, uint64_t id, int64_t position);
    void first_token(int64_t step, uint64_t id);
    /* `reply` is the part of the sequence past the prompt that reached the KV. */
    void release(int64_t step, uint64_t id, const int32_t* reply, size_t n_reply, int status);

    bool recording() const { return on_.load(std::memory_order_relaxed); }
    /* Waits for the queue to be written. For tests and the stop path. */
    void flush();
    const std::string& path() const { return path_; }

private:
    struct Event {
        char kind = 0;
        uint64_t id = 0;
        int64_t t_us = 0, step = 0, a = 0, b = 0;
        std::vector<int32_t> tokens;
        std::vector<rad::MMContentKey> keys;
        size_t bytes() const {
            return sizeof(Event) + tokens.size() * sizeof(int32_t) + keys.size() * sizeof(rad::MMContentKey);
        }
    };
    /* What the writer keeps of a request between its arrival and its release. */
    struct Live {
        uint64_t req = 0;
        rad::BlockHash tail;            /* the last whole block of the prompt */
        uint64_t tail_number = 0;
        int64_t tokens = 0;             /* prompt tokens */
        std::vector<int32_t> partial;   /* the prompt's tokens past that block */
        std::vector<rad::MMContentKey> keys;
        int64_t bytes() const {
            return (int64_t)(sizeof(Live) + partial.size() * sizeof(int32_t) + keys.size() * sizeof(rad::MMContentKey));
        }
    };

    Recorder() = default;
    void push(Event&& e);
    void run();
    void write(Event& e);
    /* Numbers the whole blocks of `tokens`, which follow `tail`; returns "P N". */
    std::string chain(const std::vector<int32_t>& tokens, int64_t first_token_index,
                      const std::vector<rad::MMContentKey>& keys, rad::BlockHash* tail, uint64_t* tail_number,
                      size_t* used);
    void line(const std::string& text);
    void stop(const char* reason);
    int64_t now_us() const;

    Options options_;
    std::string path_;
    std::FILE* file_ = nullptr;
    int64_t start_us_ = 0, written_ = 0;

    std::mutex mu_;
    std::condition_variable wake_, drained_;
    std::vector<Event> queue_;
    size_t queued_bytes_ = 0;
    uint64_t dropped_ = 0;
    bool closing_ = false, busy_ = false;
    std::atomic<bool> on_{false};

    /* Writer thread only. */
    std::unordered_map<rad::BlockHash, uint64_t, rad::BlockHashHash> numbers_;
    std::unordered_map<uint64_t, Live> live_;
    int64_t live_bytes_ = 0;   /* a request whose end was dropped stays in live_, so it counts */
    uint64_t next_block_ = 1, next_req_ = 1;

    std::thread writer_;
};

}  // namespace bc::kv_trace

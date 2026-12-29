#pragma once

// R3_MOE_WORKER_COMBINE (RAD18, RAD23, RAD49): helper 0 adds the helpers' bf16 rows on the CPU so the layer's consumer rank
// reads one row a token over its link instead of one a helper (a one-rank engine is always the consumer; behind TP the
// consumer alternates by layer, and each consumer rank has its own CombineSignal, CombineChunks and combine plane). The sum is written as fp16: the same two bytes as one bf16 row, but rounded 8x
// finer, since a bf16 sum measurably worsened KLD (RAD18 2026-10-23: p99 +0.275). A row with a value outside fp16 range
// is marked kCombineFallback in its first element and the engine reads that row from the two helper planes instead.
// Helper 0 combines on its large-lane thread chunk by chunk while the helpers' GPUs still write (RAD42), spinning with a
// yield on the chunk words only inside a combined step; the pool's workers sleep on futex words between jobs.
// Included only by r3_moe_worker.cpp, after worker_container.h (stopping()).

#include <functional>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <ctime>
#include "combine_f16.h"

namespace {


/* futex wait on a process-private word with a timeout, so a stop request is seen without polling the word. */
inline void combine_futex_wait(uint32_t* p, uint32_t expected, long timeout_ms, bool shared) {
    timespec ts{timeout_ms / 1000, (timeout_ms % 1000) * 1000000L};
    (void)::syscall(SYS_futex, p, shared ? FUTEX_WAIT : FUTEX_WAIT_PRIVATE, expected, timeout_ms > 0 ? &ts : nullptr,
                    nullptr, 0);
}
inline void combine_futex_wake(uint32_t* p, bool shared) {
    (void)::syscall(SYS_futex, p, shared ? FUTEX_WAKE : FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

// CPU-side combine ticket, read from the existing Request/control metadata.
struct CombineIdentity {
    uint64_t epoch;
    uint32_t slot, generation, participants;
};
inline bool combine_ticket_valid(const CombineIdentity& t,uint32_t helpers) {
    return t.epoch && t.slot<2 && t.generation &&
        helpers>=2 && helpers<=r3::moe_shm::kCombineMaskBits &&
        (t.participants&1u) &&
        !(t.participants & ~((1u<<helpers)-1u));
}
// The first field of a helper's request that does not match the step, with what was read and what the step requires; `field`
// is null when the request matches.
struct CombineMismatch {
    const char* field = nullptr;
    uint64_t got = 0, want = 0;
};
inline CombineMismatch combine_request_mismatch(const r3::moe_shm::Request& first,
                                  const r3::moe_shm::Request& other,
                                  const r3::moe_shm::PlacementControl& active,
                                  uint32_t rows,uint32_t sequence,uint32_t helper,uint32_t segment_world,uint32_t segment_slots) {
    // The consumer publishes helper k's request in slot_of(k, consumer, world), every
    // request of the step stamped with the same world and consumer (RAD49).
    // row_base comes from the same activation pointer for every helper in a pass.
    using namespace r3::moe_shm;
    if (!sequence) return {"published sequence", 0, 1};
    const uint32_t own = slot_of(0,first.consumer,first.world);
    if (!segment_world || first.world != segment_world) return {"helper 0 world", first.world, segment_world};
    if (first.slot != own || first.slot >= segment_slots) return {"helper 0 slot", first.slot, own};
    if (slot_consumer(first.slot,first.world) != consumer_of(first.layer,first.world))
        return {"helper 0 layer's consumer", consumer_of(first.layer,first.world), slot_consumer(first.slot,first.world)};
    if (first.consumer != slot_consumer(first.slot,first.world))
        return {"helper 0 consumer", first.consumer, slot_consumer(first.slot,first.world)};
    const struct { const char* field; uint64_t got, want; } same[] = {
        {"sequence", other.sequence, sequence},
        {"slot", other.slot, slot_of(helper,first.consumer,first.world)},
        {"world", other.world, first.world},
        {"consumer", other.consumer, first.consumer},
        {"rows", other.rows, rows},
        {"layer", other.layer, first.layer},
        {"row base", other.row_base, first.row_base},
        {"hidden", other.hidden, first.hidden},
        {"placement epoch", other.placement_epoch, first.placement_epoch},
        {"generation slot", other.generation_slot, first.generation_slot},
        {"active epoch", first.placement_epoch, active.active_epoch},
        {"active generation slot", first.generation_slot, active.active_slot},
    };
    for (const auto& f : same)
        if (f.got != f.want) return {f.field, f.got, f.want};
    return {};
}
inline void combine_report_mismatch(uint32_t helper, const CombineMismatch& m) {
    std::fprintf(stderr, "r3_moe_worker: combine stopped: helper %u's request does not match: %s is %llu, the step requires %llu\n",
                 helper, m.field, (unsigned long long)m.got, (unsigned long long)m.want);
}

/* The calling thread plus persistent workers; a job is split into token chunks taken from a counter. Workers sleep on
 * gen_ between jobs; the caller sleeps on busy_ until the last worker finishes. */
class CombinePool {
public:
    explicit CombinePool(uint32_t threads) {
        for (uint32_t i = 1; i < threads; ++i) workers_.emplace_back([this] { run(); });
    }
    ~CombinePool() {
        __atomic_store_n(&quit_, 1u, __ATOMIC_RELEASE);
        __atomic_fetch_add(&gen_, 1u, __ATOMIC_ACQ_REL);
        combine_futex_wake(&gen_, false);
        for (auto& t : workers_) t.join();
    }
    /* mask[t]: bit k set when helper k wrote row t. Rows with no bit are not read by the engine. */
    bool combine(const uint16_t* const* src, uint32_t nsrc, uint16_t* out, const uint8_t* mask, uint32_t rows, uint32_t hidden,
                 const CombineIdentity& ticket) {
        if (!combine_ticket_valid(ticket,nsrc) || !src || !out || !mask || !hidden || !rows)
            return false;
        nsrc_ = nsrc; for (uint32_t k = 0; k < nsrc; ++k) src_[k] = src[k];
        out_ = out; mask_ = mask; rows_ = rows; hidden_ = hidden;
        __atomic_store_n(&next_, 0u, __ATOMIC_RELAXED);
        __atomic_store_n(&busy_, (uint32_t)workers_.size(), __ATOMIC_RELAXED);
        __atomic_fetch_add(&gen_, 1u, __ATOMIC_RELEASE);
        combine_futex_wake(&gen_, false);
        work();
        for (uint32_t b; (b = __atomic_load_n(&busy_, __ATOMIC_ACQUIRE)) != 0;)
            combine_futex_wait(&busy_, b, 0, false);
        return true;
    }

private:
    static constexpr uint32_t kChunk = 32;
    void work() {
        for (;;) {
            const uint32_t t0 = __atomic_fetch_add(&next_, kChunk, __ATOMIC_RELAXED);
            if (t0 >= rows_) return;
            const uint32_t t1 = std::min(rows_, t0 + kChunk);
            for (uint32_t t = t0; t < t1; ++t) {
                const uint8_t m = mask_[t];
                if (!m) continue;   /* no helper row: the engine does not read it */
                const uint64_t at = (uint64_t)t * hidden_;
                const uint16_t* rowp[r3::moe_shm::kCombineMaskBits];
                for (uint32_t k = 0; k < nsrc_; ++k) rowp[k] = src_[k] + at;
                if (combine_row_f16(rowp, nsrc_, m, out_ + at, hidden_)) out_[at] = r3::moe_shm::kCombineFallback;
            }
        }
    }
    void run() {
        /* Start from the generation before any job (0, set before the workers exist), not from a load here: a worker that
         * starts after the first combine() has already bumped gen_ would otherwise take that job as seen and sleep, and
         * the caller would wait on busy_ forever (combine_pool_test). */
        uint32_t seen = 0;
        for (;;) {
            uint32_t g;
            while ((g = __atomic_load_n(&gen_, __ATOMIC_ACQUIRE)) == seen) combine_futex_wait(&gen_, seen, 0, false);
            seen = g;
            if (__atomic_load_n(&quit_, __ATOMIC_ACQUIRE)) return;
            work();
            if (__atomic_sub_fetch(&busy_, 1u, __ATOMIC_ACQ_REL) == 0) combine_futex_wake(&busy_, false);
        }
    }
    std::vector<std::thread> workers_;
    uint32_t gen_ = 0, next_ = 0, busy_ = 0, quit_ = 0;
    const uint16_t* src_[r3::moe_shm::kCombineMaskBits] = {};
    uint32_t nsrc_ = 0;
    uint16_t* out_ = nullptr;
    const uint8_t* mask_ = nullptr;
    uint32_t rows_ = 0, hidden_ = 0;
};

struct CombineStats {
    uint64_t steps = 0;
    double combine_us = 0.0;
};

/* Helper 0's own large-lane stream as the combining thread sees it: still running, finished, or failed. */
enum class OwnStream { Running, Drained, Failed };

/* Helper 0, right after queueing its own large-lane request q0 (before its stream sync): if the engine asked for a combine
 * on this step, combine chunk by chunk (RAD42). For each chunk of kCombineChunkRows rows it waits until every helper with a
 * request this step, helper 0 included, has published the chunk (Header::chunks.seq, stored by their reduce kernels), sums
 * it into the consumer's combine plane (combine_index) and publishes chunks.done[c]; the engine's add kernel takes each chunk as it lands. Once every chunk
 * is out it checks the other helpers' requests completed and publishes combine.done. The waits spin with a yield: they last
 * only while this step's helpers run (helper 0's own GPU is busy then too), never between bursts. Nothing else watches
 * helper 0's own kernels while this thread waits (its stream sync comes after), so it asks `own` every so often. False
 * on a protocol mismatch, a helper fault, a failed own stream, a chunk its drained stream never marked, or a stop. */
/* Yields between two looks at helper 0's own stream: a query takes the runtime's lock. */
constexpr uint32_t kOwnStreamCheckSpins = 4096;

inline bool combine_step(void* map, const r3::moe_shm::Request* q0, uint32_t helpers, CombinePool* pool,
                         std::vector<uint8_t>* mask, CombineStats* st, const std::function<OwnStream()>& own = {}) {
    using namespace r3::moe_shm;
    auto* h = static_cast<Header*>(map);
    const uint32_t g = q0->combine_generation;
    if (!g) return true;
    /* The consumer rank this step's rows are for; its own signal, chunk words and plane (RAD49). */
    const uint32_t consumer = q0->consumer, world = q0->world;
    if (consumer >= h->rank_count || world != h->rank_count || consumer >= world) {
        std::fprintf(stderr, "r3_moe_worker: combine stopped: helper 0's request names consumer %u of %u ranks\n", consumer, world);
        return false;
    }
    CombineSignal& cs = h->combine[consumer];
    CombineChunks& ch = h->chunks[consumer];
    const uint32_t rows = cs.rows;
    PlacementControl active{};
    if (!placement_snapshot(map,&active)) return false;
    uint32_t participants=0;
    for (uint32_t i=0;i<helpers && i<kCombineMaskBits;++i)
        if (cs.seq[i]) participants|=1u<<i;
    const CombineIdentity ticket{q0->placement_epoch,q0->generation_slot,g,participants};
    if (!combine_ticket_valid(ticket,helpers)) {
        std::fprintf(stderr, "r3_moe_worker: combine stopped: no valid ticket: epoch %llu, generation slot %u, participants 0x%x of %u helpers\n",
                     (unsigned long long)ticket.epoch, ticket.slot, ticket.participants, helpers);
        return false;
    }
    /* Helper 0 against itself (its rows are compared with the signal's below) and against the active placement. */
    if (const CombineMismatch m = combine_request_mismatch(*q0,*q0,active,q0->rows,q0->sequence,0,h->rank_count,h->slot_count); m.field) {
        combine_report_mismatch(0, m);
        return false;
    }
    if (const uint32_t asked = load(&cs.request); asked != g) {
        std::fprintf(stderr, "r3_moe_worker: combine stopped: the signal asks for generation %u, helper 0's request is generation %u\n", asked, g);
        return false;
    }
    if (cs.lane[0]!=lane_of(slot_of(0,consumer,world),kSmallClasses,h->slot_count)) {
        std::fprintf(stderr, "r3_moe_worker: combine stopped: the signal names lane %u for helper 0\n", cs.lane[0]);
        return false;
    }
    if (helpers < 2 || helpers > kCombineMaskBits || rows == 0 || rows > h->max_rows || q0->rows != rows ||
        cs.seq[0] != q0->sequence) {
        std::fprintf(stderr, "r3_moe_worker: combine stopped: the combine request does not match helper 0's request: "
                             "rows %u (request %u, at most %u), sequence %u (request %u), %u helpers\n",
                     rows, q0->rows, h->max_rows, cs.seq[0], q0->sequence, helpers);
        return false;
    }
    const Request* q[kCombineMaskBits] = {q0};
    uint32_t seq[kCombineMaskBits] = {q0->sequence};
    for (uint32_t k = 1; k < helpers; ++k) {
        const uint32_t lanek = cs.lane[k], seqk = cs.seq[k];
        if (!seqk) continue;   /* no request from helper k this step: it contributes no rows */
        const Request* qk = lane_request(map, lanek, seqk);
        if (lanek >= h->counts.lanes || lane_class(lanek,h->slot_count)!=kSmallClasses ||
            lanek % h->slot_count != slot_of(k, consumer, world) || !qk) {
            std::fprintf(stderr, "r3_moe_worker: combine stopped: helper %u's lane does not match\n", k);
            return false;
        }
        /* Helper 0 is released by its own lane while the engine is still writing the other helpers' requests, and a
         * request's sequence is written before the publish fence. Only the lane's request_sequence says the request is
         * whole, the word helper k itself waits on: read nothing of it before that. */
        while (load(&h->lane[lanek].request_sequence) != seqk) {
            if (stopping() || load(&h->helper_fault)) return false;
            std::this_thread::yield();
        }
        if (const CombineMismatch m = combine_request_mismatch(*q0,*qk,active,rows,seqk,k,h->rank_count,h->slot_count); m.field) {
            combine_report_mismatch(k, m);
            return false;
        }
        q[k] = qk;
        seq[k] = seqk;
    }
    /* Which helpers wrote which rows: from the route lists, which the engine wrote before releasing the requests. */
    std::memset(mask->data(), 0, rows);
    const uint16_t* planes[kCombineMaskBits] = {};
    for (uint32_t k = 0; k < helpers; ++k) {
        planes[k] = ptr<uint16_t>(map, h->result_offset[result_index(slot_of(k, consumer, world), consumer)]);
        if (!q[k]) continue;
        const Route* r = ptr<Route>(map, q[k]->route_offset);
        for (uint32_t j = 0; j < q[k]->route_count; ++j) {
            const int32_t t = r[j].token;
            if (t < 0 || (uint32_t)t >= rows) {
                std::fprintf(stderr, "r3_moe_worker: combine stopped: a route token outside the step\n");
                return false;
            }
            (*mask)[(uint32_t)t] |= (uint8_t)(1u << k);
        }
    }
    uint16_t* out = ptr<uint16_t>(map, h->result_offset[combine_index(consumer,h->slot_count)]);
    const uint32_t hid = h->hidden;
    std::chrono::steady_clock::duration waited{}, combined{};
    for (uint32_t c = 0, r0 = 0; r0 < rows; ++c, r0 += kCombineChunkRows) {
        const uint32_t n = std::min(kCombineChunkRows, rows - r0);
        const auto tw = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < helpers; ++k) {
            if (!q[k]) continue;
            for (uint32_t spins = 1; load(&ch.seq[k][c]) != seq[k]; ++spins) {
                if (stopping() || load(&h->helper_fault)) return false;
                if (own && spins % kOwnStreamCheckSpins == 0) {
                    const OwnStream state = own();
                    /* Read the word again after a drained answer: the mark may have landed just before it. */
                    if (state == OwnStream::Failed ||
                        (state == OwnStream::Drained && k == 0 && load(&ch.seq[0][c]) != seq[0])) {
                        std::fprintf(stderr, "r3_moe_worker: combine stopped: helper 0's own kernels %s before chunk %u\n",
                                     state == OwnStream::Failed ? "failed" : "finished without marking", c);
                        return false;
                    }
                }
                std::this_thread::yield();
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const uint16_t* src[kCombineMaskBits] = {};
        for (uint32_t k = 0; k < helpers; ++k) src[k] = planes[k] + (uint64_t)r0 * hid;
        if (!pool->combine(src, helpers, out + (uint64_t)r0 * hid,
                           mask->data() + r0, n, hid, ticket)) return false;
        std::atomic_thread_fence(std::memory_order_release);
        store(&ch.done[c], g);
        const auto t1 = std::chrono::steady_clock::now();
        waited += t0 - tw;
        combined += t1 - t0;
    }
    /* every other helper's request finished cleanly (its rows are all in; its done word follows its last chunk) */
    for (uint32_t k = 1; k < helpers; ++k) {
        if (!q[k]) continue;
        const uint32_t lanek = cs.lane[k];
        while (load(&h->lane[lanek].done_sequence) != seq[k]) {
            if (stopping() || load(&h->helper_fault)) return false;
            std::this_thread::yield();
        }
        if (q[k]->status != 0) {
            std::fprintf(stderr, "r3_moe_worker: combine stopped: helper %u's request failed (%d)\n", k, q[k]->status);
            return false;
        }
    }
    // Admission cannot flip until this lane and its combined result are
    // consumed. Detect a violated barrier before publishing terminal done.
    PlacementControl finish{};
    if (!placement_snapshot(map,&finish) ||
        finish.active_epoch!=ticket.epoch || finish.active_slot!=ticket.slot ||
        load(&cs.request)!=ticket.generation)
        return false;
    store(&cs.done, g);
    st->combine_us += std::chrono::duration<double, std::micro>(combined).count();
    {   /* R3_MOE_WORKER_TRACE (RAD40): this step's waits for chunks and its combine time, on helper 0's request */
        const auto us = [](auto d) { return (uint64_t)std::min<int64_t>(UINT32_MAX, std::chrono::duration_cast<std::chrono::microseconds>(d).count()); };
        const_cast<Request*>(q0)->stage_trace[2] = us(waited) | (us(combined) << 32);
    }
    ++st->steps;
    return true;
}

} // namespace

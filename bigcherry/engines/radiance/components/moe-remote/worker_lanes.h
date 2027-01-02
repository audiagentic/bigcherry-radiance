#pragma once

#include <mutex>
// Included only by r3_moe_worker.cpp, after worker_container.h, worker_combine.h and worker_harness.h.
//
// The GPU serving loop: one thread per lane this helper serves. A slot's main small lane (lane_in_use.h) pre-queues
// kQueueDepth requests at its fixed row count; its other small lanes queue a request when it arrives; a large lane is
// sized to each request on arrival. RAD20: with power save, small lanes arm their
// pre-queued waits only inside an engine burst (Header::burst odd) and release and drain them when it ends (park),
// so no wait is pending between bursts and the GPU idles; a pending wait keeps a gfx1100 MEC busy at ~95 W (FINDINGS).
//
// Lifetime: the Lanes object references the segment, the GPU runner and the combine state, all of which outlive it.
// stop_and_join() publishes the stop (fault word, burst stop bit, park flags, wakes) before joining, so no thread can
// stay blocked on a futex or a drain.
#include "worker_policy_effect.h"
#include "worker_service_stats.h"
#include "lane_stall.h"
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>
#include "lane_reload.h"
#include "lane_in_use.h"
#include <atomic>

/* Block until the engine is inside an inference burst (Header::burst odd) or asks this lane to drain
 * (LaneSignal::drain_request). The engine stores the drain request before it moves the burst word (ending a burst,
 * or adding 2 to an idle word), so a waiter that sleeps on the old word wakes and then sees the request. False once
 * this helper is stopping. */
inline bool wait_burst(r3::moe_shm::Header* h, uint32_t lane) {
    using namespace r3::moe_shm;
    for (;;) {
        const uint32_t b = load(&h->burst);
        if ((b & kBurstStop) || stopping()) return false;
        if ((b & 1u) || __atomic_load_n(&h->lane[lane].drain_request, __ATOMIC_ACQUIRE)) return true;
        if (futex_wait(&h->burst, b) < 0 && errno != EINTR && errno != EAGAIN) {
            std::fprintf(stderr, "r3_moe_worker: futex_wait(burst): %s\n", std::strerror(errno));
            request_stop();
            return false;
        }
    }
}

/* The engine's large-lane rows added on the CPU by helper 0 (RAD18, worker_combine.h); the other helpers signal their syncs. */
struct Combine {
    bool on = false;
    std::unique_ptr<CombinePool> pool;   /* helper 0 only */
    std::vector<uint8_t> mask;
    CombineStats stats;
    /* Behind TP helper 0 has one large lane a consumer rank (RAD49), and each lane thread combines its own steps. The
     * consumers' steps follow each other through the engine's all-reduce, so this lock is uncontended; it keeps the
     * shared pool and mask single-user even so. */
    std::mutex mu;
};

class Lanes {
public:
    static constexpr uint32_t kQueueDepth = 4;

    Lanes(r3::moe_shm::Header* h, void* map, void* dev_map, r3_moe_gpu::Runner& gpu, const SmallClasses& classes,
          const WorkerConfig& cfg, const std::vector<bool>& served, Combine& combine)
        : h_(h), map_(map), dev_map_(dev_map), gpu_(gpu), classes_(classes), cfg_(cfg), served_(served),
          combine_(combine), threads_(h->counts.lanes), stats_(h->counts.lanes), watch_(h->counts.lanes),
          large_(h->counts.lanes), stall_sample_(h->counts.lanes),
          service_(h->counts.lanes, h->slot_count, r3::moe_shm::kSmallClasses), use_(h->slot_count) {}
    Lanes(const Lanes&) = delete;
    Lanes& operator=(const Lanes&) = delete;
    /* Any path out of the serving scope stops the lanes first: a plain join could wait on a lane still serving. */
    ~Lanes() {
        for (const auto& t : threads_)
            if (t.joinable()) { stop_and_join(); break; }
    }


    /* One thread per served lane. A thread that cannot start stops and joins the ones that did. */
    bool start() {
        /* Fixed before any thread starts: the lanes whose thread waits for the engine's rows. */
        for (uint32_t lane = 0; lane < h_->counts.lanes; ++lane)
            large_[lane] = served_[lane] && !is_small_loop(lane);
        if (classes_.count > 1)
            std::fprintf(stderr, "r3_moe_worker: %u small lanes a slot (rows %u to %u): the main one queues ahead, "
                         "starting with rows %u; the others queue a request when it arrives\n", classes_.count,
                         classes_.rows[0], classes_.rows[classes_.count - 1], classes_.rows[0]);
        try {
            for (uint32_t lane = 0; lane < h_->counts.lanes; ++lane)
                if (served_[lane])
                    threads_[lane] = std::thread([this, lane, &context = r3_serving::runner()] {
                        r3_serving::RunnerBinding bound(context);
                        if (gpu_.use_device()) run(lane);
                        else request_stop();
                    });
        } catch (const std::exception& e) {
            std::fprintf(stderr, "r3_moe_worker: lane thread: %s\n", e.what());
            stop_and_join();
            return false;
        }
        return true;
    }

    /* Stopping (a signal or a failed lane): fail the engine's waits and wake every waiter of this helper before
     * joining anything, so no fault path depends on a join completing. */
    void stop_and_join() {
        using namespace r3::moe_shm;
        request_stop();
        (void)__atomic_fetch_or(&h_->burst, kBurstStop, __ATOMIC_ACQ_REL);
        (void)futex_wake(&h_->burst);
        for (uint32_t lane = 0; lane < h_->counts.lanes; ++lane)
            if (served_[lane]) store(&h_->lane[lane].park, 0u);
        raise_fault(h_, fault_by_helper(cfg_.helper_index));   /* after the park flags; wakes every engine CPU wait (Header::notify) */
        join();
    }

    /* After stop_and_join(): the per-lane, per-class and timing report; returns requests/rows/routes/us totals. */
    void report(uint64_t* req, uint64_t* rows, uint64_t* routes, double* us) const {
        using namespace r3::moe_shm;
        uint64_t samples = 0;
        double sampled_us = 0.0;
        for (uint32_t lane = 0; lane < h_->counts.lanes; ++lane) {
            *req += stats_[lane].req;
            *rows += stats_[lane].rows;
            *routes += stats_[lane].routes;
            samples += stats_[lane].samples;
            sampled_us += stats_[lane].sample_us;
            gpu_.stage_report(lane, stats_[lane].samples);
        }
        for (uint32_t c = 0; c < classes_.count; ++c) {
            uint64_t r = 0, n = 0;
            for (uint32_t k = 0; k < h_->slot_count; ++k) { r += stats_[lane_of(k, c, h_->slot_count)].req; n += stats_[lane_of(k, c, h_->slot_count)].rows; }
            std::fprintf(stderr, "r3_moe_worker: small lane class %u (rows <= %u): requests %llu (%llu rows)\n", c,
                         classes_.rows[c], (unsigned long long)r, (unsigned long long)n);
        }
        for (uint32_t lane = 0; classes_.count > 1 && lane < h_->counts.lanes; ++lane)
            if (served_[lane] && r3::moe_shm::lane_is_small(lane, h_->slot_count))
                std::fprintf(stderr, "r3_moe_worker: lane %u (rows <= %u): %llu requests as main lane, %llu as side lane, "
                             "%llu releases\n", lane, classes_.rows[r3::moe_shm::lane_class(lane, h_->slot_count)],
                             (unsigned long long)stats_[lane].as_main, (unsigned long long)stats_[lane].as_side,
                             (unsigned long long)stats_[lane].releases);
        for (uint32_t k = 0; classes_.count > 1 && k < h_->slot_count; ++k)
            std::fprintf(stderr, "r3_moe_worker: slot %u: main lane changed %llu times\n", k, (unsigned long long)use_[k].changes);
        uint64_t lr = 0, ln = 0;
        for (uint32_t k = 0; k < h_->slot_count; ++k) { lr += stats_[lane_of(k, kSmallClasses, h_->slot_count)].req; ln += stats_[lane_of(k, kSmallClasses, h_->slot_count)].rows; }
        std::fprintf(stderr, "r3_moe_worker: large-lane requests %llu (%llu rows)\n", (unsigned long long)lr,
                     (unsigned long long)ln);
        gpu_.reload_report();
        service_.report(stderr, classes_.rows.data());
        if (samples && *req) *us = (sampled_us / (double)samples) * (double)*req;
        std::fprintf(stderr, "r3_moe_worker: GPU timing samples=%llu sampled=%.1f ms avg=%.1f us\n",
                     (unsigned long long)samples, sampled_us / 1000.0, samples ? sampled_us / (double)samples : 0.0);
    }

private:
    struct Stats {
        uint64_t req = 0, rows = 0, routes = 0, samples = 0;
        double sample_us = 0.0;
        uint64_t as_main = 0, as_side = 0, releases = 0;   /* small lanes, RSC56: written by the lane's own thread */
    };

    bool is_small_loop(uint32_t lane) const {
        return gpu_.native_prequeue(lane) && r3::moe_shm::lane_is_small(lane, h_->slot_count);
    }
    /* RSC57: from the small lanes' idle spins, through one gate (lane_stall.h). A large lane's thread that has not taken or not
     * finished the engine's request for 2 s is named once, with its stage and (helper 0) the combine words. */
    void watch_large() {
        gate_.pass([] {
            return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        }, [this](uint64_t ms) { look_at_large(ms); });
    }
    /* One look, with the gate held. */
    void look_at_large(uint64_t ms) {
        using namespace r3::moe_shm;
        /* RSC57: the second sample of a standing queue, the next look, so kLookMs or more after the first; a busy
         * stream lock is tried again. */
        for (uint32_t lane = 0; lane < h_->counts.lanes; ++lane) {
            if (stall_sample_[lane] && gpu_.reload_stalled(lane, stall_sample_[lane] - 1u)) stall_sample_[lane] = 0;
        }
        for (uint32_t lane = 0; lane < h_->counts.lanes; ++lane) {
            r3::lane_stall::Seen s;
            if (!large_[lane] || !watch_[lane].poll(load(&h_->lane[lane].request_sequence), ms, &s)) continue;
            std::fprintf(stderr, "r3_moe_worker: large lane %u stalled for 2 s: engine asked %u, thread took %u (%s), "
                         "stage %s, burst word %u\n", lane, s.asked, s.taken, s.asked != s.taken ? "not taken" : "not finished",
                         r3::lane_stall::stage_name(s.stage), load(&h_->burst));
            /* RSC57: the lane's own queue with packets it has not started is reloaded, once a request (poll is true once);
             * while combining too, as helper 0's own queue may be the stopped one. */
            uint64_t queued = 0, started = 0;
            if ((s.stage == r3::lane_stall::Stage::Launched || s.stage == r3::lane_stall::Stage::Draining ||
                 s.stage == r3::lane_stall::Stage::Combining) &&
                gpu_.lane_queue_state(lane, &queued, &started) && started < queued) {
                stall_sample_[lane] = started + 1u;
            }
            for (uint32_t i = 0; i < h_->counts.lanes; ++i) {
                uint64_t written = 0, read = 0;
                if (served_[i] && gpu_.lane_queue_state(i, &written, &read))
                    std::fprintf(stderr, "r3_moe_worker: lane %u queue written %llu read %llu\n", i,
                                 (unsigned long long)written, (unsigned long long)read);
            }
            if (combine_.on && cfg_.helper_index == 0)
                for (uint32_t c = 0; c < h_->rank_count; ++c)
                    std::fprintf(stderr, "r3_moe_worker: combine of consumer %u: request %u, done %u\n", c,
                                 load(&h_->combine[c].request), load(&h_->combine[c].done));
        }
    }

    /* RSC56 section 15 step B. A slot's choice of main lane, fed by its small lanes' completions. */
    struct SlotUse {
        std::mutex mu;
        r3::lane_in_use::Choice choice;
        std::atomic<uint32_t> main{0};
        uint64_t changes = 0;   /* of the main lane */
    };
    void count_finished(uint32_t lane, uint32_t n) {
        SlotUse& use = use_[lane % h_->slot_count];
        (is_main_lane(lane) ? stats_[lane].as_main : stats_[lane].as_side) += n;
        std::lock_guard<std::mutex> lock(use.mu);
        const uint32_t next = use.choice.finished(r3::moe_shm::lane_class(lane, h_->slot_count), n, 2u * gpu_.layers());
        use.changes += next != use.main.load(std::memory_order_relaxed);
        use.main.store(next, std::memory_order_relaxed);
    }
    bool is_main_lane(uint32_t lane) const {
        return use_[lane % h_->slot_count].main.load(std::memory_order_relaxed) ==
               r3::moe_shm::lane_class(lane, h_->slot_count);
    }
    /* Release the waits a lane has queued ahead, inside a burst (lane_in_use.h). The stream is then drained and the
     * queue empty. */
    bool release_ahead(uint32_t lane, uint32_t* next, uint32_t* done_seen) {
        using namespace r3::moe_shm;
        struct {
            Lanes& l;
            uint32_t lane;
            uint32_t done() const { return load(&l.h_->lane[lane].done_sequence); }
            bool limit(uint32_t n) { return l.gpu_.set_publish_limit(lane, n); }
            bool drain() { return l.gpu_.sync_lane(lane); }
        } ops{*this, lane};
        uint32_t now = 0;
        if (!r3::lane_in_use::release(ops, &now) || !collect(lane, now)) return false;
        gpu_.reload_lane(lane, "release");
        if (!gpu_.set_publish_limit(lane, UINT32_MAX)) return false;
        gpu_.drop_lane_sample(lane);
        gpu_.arm_lane(lane);   /* the same sequences are queued again: the released fronts' stamps do not count */
        if (seq_after(now, *done_seen)) count_finished(lane, now - *done_seen);
        *done_seen = now;
        *next = now + 1u;
        ++stats_[lane].releases;
        return true;
    }

    void join() {
        for (auto& t : threads_) if (t.joinable()) t.join();
    }
    /* A lane thread's entry: nothing escapes it; any failure stops the helper. */
    void run(uint32_t lane) noexcept {
        try {
            is_small_loop(lane) ? run_small(lane) : run_large(lane);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "r3_moe_worker: lane %u: %s\n", lane, e.what());
            request_stop();
        } catch (...) {
            std::fprintf(stderr, "r3_moe_worker: lane %u: unknown exception\n", lane);
            request_stop();
        }
    }
    bool collect(uint32_t lane, uint32_t done) {
        const uint64_t samples_before=stats_[lane].samples;
        const double sampled_before=stats_[lane].sample_us;
        const bool ok=gpu_.collect_lane_timing(lane, done, &stats_[lane].sample_us, &stats_[lane].samples);
        // Service totals for every sampled request, with or without the placement policy (worker_service_stats.h):
        // only a request this call just read adds to them, and nothing here touches the device.
        if(ok && stats_[lane].samples>samples_before) {
            if(r3::moe_shm::lane_is_small(lane, h_->slot_count))
                service_.record_small(lane, stats_[lane].sample_us-sampled_before);
        }
        return ok;
    }
    /* Every lane ends here: drain the stream and read the device-side counters. */
    void finish(uint32_t lane) {
        uint64_t s[3]{};
        if (!gpu_.sync_lane(lane) || !gpu_.lane_stats(lane, s)) { request_stop(); return; }
        stats_[lane].req = s[0];
        stats_[lane].rows = s[1];
        stats_[lane].routes = s[2];
    }

    uint64_t drain_requested(uint32_t lane) const {
        return __atomic_load_n(&h_->lane[lane].drain_request, __ATOMIC_ACQUIRE);
    }
    /* ACK one closure after this lane's stream drained, then sleep on Header::notify until the engine clears the
     * request at reopen (it notifies after clearing). Outside every serving spin. */
    void acknowledge_drain(uint32_t lane, uint64_t closure) {
        using namespace r3::moe_shm;
        /* After the lane's stream is drained, publish the identity of its last completed request (epoch/slot) for the
         * engine's quiescence check, once per drain rather than on every completion. */
        auto drain = [&] { return gpu_.sync_lane(lane) && publish_done_identity(map_, lane); };
        if (!acknowledge_lane_drain(h_->lane[lane], closure, drain)) {
            request_stop();
            return;
        }
        notify(h_);
        for (;;) {
            const uint32_t generation = load(&h_->notify);
            if (stopping() || drain_requested(lane) != closure) return;
            /* A faulted placement never reopens: stop rather than stay parked (the engine's next pass fails closed). */
            if (load(&h_->helper_fault)) { request_stop(); return; }
            if (futex_wait(&h_->notify, generation) < 0 && errno != EINTR && errno != EAGAIN) {
                std::fprintf(stderr, "r3_moe_worker: futex_wait(notify): %s\n", std::strerror(errno));
                request_stop();
                return;
            }
        }
    }

    /* Large lane: wait for the engine's request word, read its rows, launch that size. The engine publishes from GPU
     * code, which cannot wake a futex, so inside a burst this thread spins on the word; between bursts it sleeps. */
    void run_large(uint32_t lane) {
        using namespace r3::moe_shm;
        bool served = false;
        std::chrono::steady_clock::time_point idle_since{};
        for (uint32_t next = 1; !stopping();) {
            if (seq_after(next, load(&h_->lane[lane].request_sequence))) {
                if (!(load(&h_->burst) & 1u)) {
                    /* Outside a burst only: the engine holds the word even while it asks for a drain, after
                     * admission closed and every parent retired, so no request is outstanding. This thread owns
                     * combine_step too; reaching here proves its CPU jobs have returned as well as its stream. */
                    if (const uint64_t closure = drain_requested(lane)) {
                        acknowledge_drain(lane, closure);
                        continue;
                    }
                    /* RSC57: the stream is drained; a queue that then sits empty may not start its next packets. */
                    if (served) gpu_.reload_lane(lane, "sleep");
                    served = false;
                    if (!wait_burst(h_, lane)) break;
                } else if (served) {
                    /* RSC57: the queue also sits empty inside a burst (a long decode). Reload once after 100 times the
                     * slowest reload measured, at most 1 % of the idle time; layers that follow each other never pay. */
                    const uint64_t slowest = gpu_.slowest_reload_us();
                    if (slowest && std::chrono::steady_clock::now() - idle_since > std::chrono::microseconds(100 * slowest)) {
                        gpu_.reload_lane(lane, "idle");
                        served = false;
                    }
                }
                std::this_thread::yield();
                continue;
            }
            auto& watch = watch_[lane];
            watch.take(next);
            const Request* q = lane_request(map_, lane, next);
            const uint32_t rows = load(&q->rows);
            capture_request(map_, q, lane, next);
            trace_dump(map_, lane, next - 1u, gpu_.host_stages(lane, next - 1u));
            /* Every large request is timed by stage: they are few, and the engine cannot send the next one until it
             * has merged this one, so waiting here costs nothing. */
            if (const int rc = gpu_.enqueue_lane(map_, dev_map_, lane, next, rows, true); rc != 0) {
                std::fprintf(stderr, "r3_moe_worker: large lane %u seq %u rows %u failed rc=%d\n", lane, next, rows, rc);
                request_stop();
                break;
            }
            watch.set(r3::lane_stall::Stage::Launched);
            /* R3_MOE_WORKER_COMBINE (RAD42): helper 0 combines chunk by chunk while its own GPU and the others still write. */
            if (combine_.on && cfg_.helper_index == 0 && !lane_is_small(lane, h_->slot_count) &&
                ![&] {
                    watch.set(r3::lane_stall::Stage::Combining);
                    std::lock_guard<std::mutex> lock(combine_.mu);
                    return combine_step(map_, q, cfg_.helper_count, combine_.pool.get(), &combine_.mask, &combine_.stats,
                                        [&] {
                                            const hipError_t e = gpu_.query_lane(lane);
                                            return e == hipSuccess ? OwnStream::Drained
                                                 : e == hipErrorNotReady ? OwnStream::Running : OwnStream::Failed;
                                        });
                }()) {
                raise_fault(h_, fault_by_helper(cfg_.helper_index));   /* the engine's waits for the chunks and combine.done fail now */
                request_stop();
                break;
            }
            watch.set(r3::lane_stall::Stage::Draining);
            if (!gpu_.sync_lane(lane)) { request_stop(); break; }
            watch.set(r3::lane_stall::Stage::Collecting);
            if (!collect(lane, next)) { request_stop(); break; }
            served = true;
            idle_since = std::chrono::steady_clock::now();
            watch.set(r3::lane_stall::Stage::Waiting);
            if (++next == 0) {
                std::fprintf(stderr, "r3_moe_worker: large lane %u sequence space exhausted\n", lane);
                request_stop();
                break;
            }
        }
        finish(lane);
    }

    void run_small(uint32_t lane) {
        worker_cpu::place_this_thread(cfg_.cpu_set_auto);   /* PWR03: small lanes only (worker_cpu.h) */
        using namespace r3::moe_shm;
        const uint32_t rows = classes_.rows[lane_class(lane, h_->slot_count)];
        uint32_t next = 1, done_seen = 0;
        auto queue_one = [&]() -> bool {
            if (next == 0) {
                std::fprintf(stderr, "r3_moe_worker: lane %u sequence space exhausted\n", lane);
                return false;
            }
            if (const int rc = gpu_.enqueue_lane(map_, dev_map_, lane, next, rows, (next & 63u) == 0); rc != 0) {
                std::fprintf(stderr, "r3_moe_worker: lane %u enqueue seq %u failed rc=%d\n", lane, next, rc);
                return false;
            }
            ++next;
            if (next == 0) {   /* the last sequence is queued; fail now rather than on the next call */
                std::fprintf(stderr, "r3_moe_worker: lane %u sequence space exhausted\n", lane);
                return false;
            }
            return true;
        };
        /* The main lane queues ahead; any other lane only what the engine has published. */
        auto fill = [&]() -> bool {
            while (!stopping() && r3::lane_in_use::queue_now(next, done_seen, kQueueDepth, is_main_lane(lane),
                                                             load(&h_->lane[lane].request_sequence)))
                if (!queue_one()) return false;
            return true;
        };
        uint32_t* park = &h_->lane[lane].park;
        bool armed = false, first_arm = true;
        bool served = false;   /* since the last reload of an empty queue */
        std::chrono::steady_clock::time_point idle_since{};
        /* RSC57: reload the empty queue at a park; the watch is the net behind it (lane_reload.h). */
        r3::lane_reload::Watch front;
        const auto us_now = [] {
            return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        while (wait_burst(h_, lane)) {
            /* The burst word is held even during a drain, so wait_burst returned for the request. */
            if (const uint64_t closure = drain_requested(lane)) {
                if (armed && park_lane(lane, park, next, &done_seen, true) == Park::Failed) break;
                armed = false;
                acknowledge_drain(lane, closure);
                continue;
            }
            if (!armed) {
                next = done_seen + 1u;
                /* The queue has been empty since start-up, and the first request has no release to time the net by. */
                if (first_arm) { gpu_.reload_lane(lane, "first"); first_arm = false; }
                gpu_.arm_lane(lane);
                front = {0, 0, front.slowest_release};
                if (!fill()) { request_stop(); break; }
                armed = true;
            }
            /* Serve the burst: collect each completion, keep kQueueDepth requests queued. */
            while (!stopping()) {
                if (load(&h_->helper_fault)) { request_stop(); break; }
                const uint32_t done = load(&h_->lane[lane].done_sequence);
                if (!seq_after(done, done_seen)) {
                    const bool ahead = seq_after(next - 1u, load(&h_->lane[lane].request_sequence));
                    if (ahead && !is_main_lane(lane)) {   /* another lane took over */
                        if (!release_ahead(lane, &next, &done_seen)) { request_stop(); break; }
                        front = {0, 0, front.slowest_release};
                        served = false;
                        continue;
                    }
                    /* An empty queue, as a lane that is not the main one has between requests: reload it once after a
                     * long wait, as the large lane does (RSC57). */
                    if (served && next - 1u == done_seen && !is_main_lane(lane)) {
                        const uint64_t slowest = gpu_.slowest_reload_us();
                        if (slowest && std::chrono::steady_clock::now() - idle_since > std::chrono::microseconds(100 * slowest)) {
                            gpu_.reload_lane(lane, "idle");
                            served = false;
                        }
                    }
                    /* What was published is queued before the burst's end is looked at: a park waits for it. */
                    if (!fill()) { request_stop(); break; }
                    if (!(load(&h_->burst) & 1u)) break;   /* the burst ended */
                    if (seq_after(load(&h_->lane[lane].request_sequence), done_seen)) {
                        const uint32_t oldest = done_seen + 1u;
                        const uint64_t now = us_now();
                        front.open(oldest, now);
                        if (!gpu_.front_behind(lane, 1u, oldest)) front.release(now);
                        else if (front.overdue(now, gpu_.slowest_reload_us()) &&
                                 load(&h_->lane[lane].done_sequence) == done_seen && gpu_.front_behind(lane, 0u, oldest)) {
                            std::fprintf(stderr, "r3_moe_worker: lane %u seq %u not started after %llu us: queue reload\n",
                                         lane, oldest, (unsigned long long)(now - front.since_us));
                            const auto did = gpu_.reload_lane(lane, "net");
                            if (did == r3_moe_gpu::Runner::Reload::NotHere) front.waited(now);
                            else if (front.reloaded(did == r3_moe_gpu::Runner::Reload::Done, now)) {
                                std::fprintf(stderr, "r3_moe_worker: lane %u seq %u: %u queue reloads failed, stopping\n",
                                             lane, oldest, front.failed);
                                request_stop();
                                break;
                            }
                        }
                    }
                    watch_large();
                    std::this_thread::yield();
                    continue;
                }
                if (!collect(lane, done)) { request_stop(); break; }
                if (front.sequence && !seq_after(front.sequence, done)) front.release(us_now());
                count_finished(lane, done - done_seen);
                done_seen = done;
                served = true;
                idle_since = std::chrono::steady_clock::now();
                trace_dump(map_, lane, done - 1u, gpu_.host_stages(lane, done - 1u));
                if (!fill()) { request_stop(); break; }
            }
            if (stopping()) break;
            if (drain_requested(lane)) continue;   /* the burst ended for a drain: park by force at the loop top */
            if (!cfg_.power_save) continue;   /* stay armed; wait_burst sleeps until the next burst or a drain */
            const Park p = park_lane(lane, park, next, &done_seen);
            if (p == Park::Failed) break;
            armed = p == Park::Reopened;
        }
        collect(lane, load(&h_->lane[lane].done_sequence));
        /* Stopping: release the pre-queued waits so the stream drains. */
        if (gpu_.native_prequeue(lane) &&
            !gpu_.set_publish_limit(lane, load(&h_->lane[lane].done_sequence))) request_stop();
        store(&h_->lane[lane].request_sequence, next - 1u);
        finish(lane);
    }

    enum class Park { Parked, Reopened, Failed };

    /* Park a small lane after its burst ended (Header::burst describes the handshake). Flag the drain, then re-check:
     * the engine opens a burst before it reads the flag, so either it waits for the drain or we see its burst and
     * stay armed (Reopened). The engine is idle and has every result, so each request it published is done. Release
     * the unconsumed waits (their ring slots hold older sequences, so the kernels see an invalid request, and the
     * publish limit stops them publishing), drain, restore the engine's last sequence and the limit, clear the flag.
     * Failed when stopping or on a GPU error. */
    Park park_lane(uint32_t lane, uint32_t* park, uint32_t next, uint32_t* done_seen, bool force = false) {
        using namespace r3::moe_shm;
        __atomic_store_n(park, kParkDraining, __ATOMIC_SEQ_CST);
        test_stop_at("park_drain", cfg_.helper_index);
        if (!force && (__atomic_load_n(&h_->burst, __ATOMIC_SEQ_CST) & 1u)) {
            store(park, 0u);
            notify(h_);   /* Header::notify: the engine sleeps on the generation word */
            return Park::Reopened;
        }
        const uint32_t last = load(&h_->lane[lane].request_sequence);
        while (!stopping() && load(&h_->lane[lane].done_sequence) != last) std::this_thread::yield();
        if (stopping()) return Park::Failed;
        if (!collect(lane, last) || !gpu_.set_publish_limit(lane, last)) { request_stop(); return Park::Failed; }
        store(&h_->lane[lane].request_sequence, next - 1u);
        if (!gpu_.sync_lane(lane)) { request_stop(); return Park::Failed; }
        /* RSC57: every park, forced or not, leaves the queue empty; the engine is idle, so nobody waits for this. */
        gpu_.reload_lane(lane, "park");
        if (!gpu_.set_publish_limit(lane, UINT32_MAX)) { request_stop(); return Park::Failed; }
        store(&h_->lane[lane].request_sequence, last);
        gpu_.drop_lane_sample(lane);
        *done_seen = last;
        store(park, 0u);
        notify(h_);   /* Header::notify: the engine sleeps on the generation word */
        return Park::Parked;
    }

    r3::moe_shm::Header* h_;
    void* map_;
    void* dev_map_;
    r3_moe_gpu::Runner& gpu_;
    const SmallClasses& classes_;
    const WorkerConfig& cfg_;
    const std::vector<bool>& served_;
    Combine& combine_;
    std::vector<std::thread> threads_;
    std::vector<Stats> stats_;
    std::vector<r3::lane_stall::Watch> watch_;
    std::vector<uint8_t> large_;
    r3::lane_stall::Gate gate_;
    std::vector<uint64_t> stall_sample_;   /* RSC57: read index + 1 of a large lane's queue seen standing */
    r3::service::Stats service_;
    mutable std::vector<SlotUse> use_;   /* one a slot: ranks x helpers, not bounded by the ring depth */
};

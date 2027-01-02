/* Scheduler/rank admission bridge and the owner of the engine's remote-MoE generation (abi/bc_moe_remote.h). Scheduler
 * changes state while ranks are parked; the existing barrier publishes issued_. current_ survives issue-ahead until host
 * completion. The coordinator owns admission. The generation is opened once by the engine after it claimed its instance
 * slots, handed to every consumer the engine builds, and closed (then destroyed) before the plugin library unloads. */
#pragma once
#include "bc_moe_remote.h"
/* BC_RSC61: whether a helper computes this rank's expert at decode, and a key that changes when that answer can. */
extern "C" int bc_moe_remote_unit_elsewhere(const BcMoeRemoteGeneration* g, int rank, int layer, int expert);
extern "C" uint64_t bc_moe_remote_elsewhere_key(const BcMoeRemoteGeneration* g);
#include "device/device.h"
#include <cstdio>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>

namespace rad { class Registry; }

class BcMoeRemoteAdmission {
    BcMoeRemoteGeneration* gen_ = nullptr;   /* owned: null when the manifest asks for no hand-off */
    bool clean_ = false;                     /* every bound ticket proved terminal: the stop was clean */
    std::string fault_text_;                 /* RUM31: the failed helper, named; the scheduler keeps the pointer */
    std::shared_ptr<void> runners_;          /* helpers running inside this process (ENG29); null when they are processes */
    BcMoeRemoteTicket current_{}, ahead_{}, issued_{};
    int ahead_status_ = 0;
    std::atomic<bool> finishing_{false}, stepper_finished_{false};
    std::mutex stepper_mu_;
    std::condition_variable stepper_cv_;
public:
    BcMoeRemoteAdmission() = default;
    BcMoeRemoteAdmission(const BcMoeRemoteAdmission&) = delete;
    BcMoeRemoteAdmission& operator=(const BcMoeRemoteAdmission&) = delete;
    ~BcMoeRemoteAdmission() { close(); }
    /* Open the generation on the loaded plugin's handle (null: none loaded) for the slots this engine claimed. */
    int open_engine(rad::Registry& registry, int slot_base, int ranks);
    int open(void* plugin_handle, int slot_base, int ranks, uint32_t capacity_limit) {
        close();
        return bc_moe_remote_open(plugin_handle, slot_base, ranks, capacity_limit, &gen_) < 0 ? RAD_E_STATE : RAD_OK;
    }
    int open_with(BcMoeRemoteOpenFn factory, int slot_base, int ranks, uint32_t capacity_limit) {
        close();
        return bc_moe_remote_open_with(factory, slot_base, ranks, capacity_limit, &gen_) < 0 ? RAD_E_STATE : RAD_OK;
    }
    /* Idempotent. Every consumer has stopped by now; a holder of the pointer after this is refused, not served. The engine's
     * own runners go last: a runner that stops first would read as a lost helper. */
    void close() { bc_moe_remote_destroy(gen_); gen_ = nullptr; clean_ = false; runners_.reset(); }
    BcMoeRemoteGeneration* generation() const { return gen_; }
    /* The fault stop (an error, or a drain that missed its deadline): interrupts every blocked wait. */
    void fault() { bc_moe_remote_fault(gen_); }
    /* RUM31: the reason of the requests a stopping engine takes down. A helper's failure is that reason, with `status`
     * set to a device error, and not the secondary error it caused; otherwise `generic`. */
    const char* stop_reason(int& status, const char* generic) {
        char why[96];
        if (fault_text_.empty() && bc_moe_remote_fault_reason(gen_, why, sizeof why) > 0) {
            fault_text_ = why;
            std::fprintf(stderr, "radiance: %s\n", why);
        }
        if (fault_text_.empty()) return generic;
        status = RAD_E_DEVICE;
        return fault_text_.c_str();
    }
    /* True once every bound ticket proved terminal (wait_finished succeeded): a clean stop, which never interrupts. */
    bool clean() const { return clean_; }
    int wait_finished(int64_t timeout_ms) {
        const int r = bc_moe_remote_wait_finished(gen_, timeout_ms);
        if (r >= 0) clean_ = true;
        return r;
    }
    void engine_step() { bc_moe_remote_engine_step(gen_); }
    void engine_idle() { bc_moe_remote_engine_idle(gen_); }
    // Engine::step_loop holds one scalar ahead batch, not a queue.
    static constexpr uint32_t kIssueAheadDepth = 1;
    template<class Scheduler, class Batch>
    // step_status (2.5.0): the step-wide/device build fault upstream's Scheduler::step(int*)
    // reports, forwarded to the engine loop so a failed build is not mistaken for idle.
    int step(bool issued, const Batch*& b, Scheduler& scheduler, int ranks, int* step_status = nullptr) {
        if (issued) {
            scheduler.promote_next();
            current_ = ahead_;
            ahead_ = {};
        } else {
            const int admission = bc_moe_remote_admit(gen_, &current_, 0, ranks);
            if (admission != 0) return admission < 0 ? RAD_E_STATE : admission;
            b = scheduler.step(step_status);
            if (!b) {
                if (bc_moe_remote_cancel(gen_, current_) < 0) return RAD_E_STATE;
                current_ = {};
            } else if (bc_moe_remote_bind(gen_, current_, b->step) < 0) return RAD_E_STATE;
        }
        issued_ = current_;
        if (b && (!step_status || *step_status >= 0)) engine_step();
        return RAD_OK;
    }
    int before_pass(int rank, void* stream) const {
        return bc_moe_remote_before_pass(gen_, rank, issued_, stream);
    }
    bool try_ahead(int ranks) {
        ahead_status_ = RAD_OK;
        if (finishing()) return false;
        const int rc = bc_moe_remote_admit(gen_, &ahead_, 1, ranks);
        ahead_status_ = rc < 0 ? RAD_E_STATE : RAD_OK;
        return rc == 0;
    }
    int ahead_status() const { return ahead_status_; }
    template<class Batch>
    int bind_ahead(const Batch* b) {
        if (!b) {
            if (bc_moe_remote_cancel(gen_, ahead_) < 0) return RAD_E_STATE;
            ahead_ = {};
            return RAD_OK;
        }
        if (bc_moe_remote_bind(gen_, ahead_, b->step) < 0) return RAD_E_STATE;
        issued_ = ahead_;
        return RAD_OK;
    }
    BcMoeRemoteTicket issued_ticket() const { return issued_; }
    /* After mark_step_end, before issue_ahead: covers scheduler-issued
     * resolve/checkpoint work and lane-joined model/draft passes.
     * Each parent owns distinct events; step_end_ is never copied as proof.
     * No current-device switch: rank_done launches its seal kernel and
     * records its event on the rank's own engine stream, and the AQL backend
     * dispatches both on that stream's device (hipLaunchKernel resolves the
     * kernel for the stream's ordinal; rad_event_record enqueues a barrier on
     * the stream). */
    template<class Ranks>
    int seal(const Ranks& ranks) {
        if (!current_.ticket_id) return RAD_OK;
        for (const auto& r : ranks)
            if (bc_moe_remote_rank_done(gen_, r->index, current_, r->ctx.stream()) < 0) return RAD_E_DEVICE;
        return RAD_OK;
    }
    int host_done() { return bc_moe_remote_host_done(gen_, current_); }
    template<class OnError>
    int drain(const std::atomic<int>& status, const char* model, OnError on_error) {
        if (status.load(std::memory_order_acquire) < 0 || !finish()) return RAD_OK;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(stop_budget_ms());
        if (!wait_stepper_finished(deadline)) {
            fault();
            stop_timeout(model);
        }
        const int rc = status.load(std::memory_order_acquire);
        if (rc < 0) return rc;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (wait_finished(left > 0 ? left : 0) < 0) return on_error();
        engine_idle();
        return RAD_OK;
    }
    [[noreturn]] static void stop_timeout(const char* model);
    bool finish() {
        if (!bc_moe_remote_finish_admission(gen_)) return false;
        finishing_.store(true, std::memory_order_release);
        return true;
    }
    bool finishing() const { return finishing_.load(std::memory_order_acquire); }
    bool stepper_finished() const { return stepper_finished_.load(std::memory_order_acquire); }
    void note_stepper_finished() {
        { std::lock_guard<std::mutex> lock(stepper_mu_); stepper_finished_.store(true, std::memory_order_release); }
        stepper_cv_.notify_all();
    }
    /* The plugin's stop bound (0 with no generation). */
    int64_t stop_budget_ms() const { return bc_moe_remote_stop_budget_ms(gen_); }
    /* Wait for the stepper to finish, until `deadline`: a condition wait, not a poll. */
    bool wait_stepper_finished(std::chrono::steady_clock::time_point deadline) {
        std::unique_lock<std::mutex> lock(stepper_mu_);
        return stepper_cv_.wait_until(lock, deadline, [&] { return stepper_finished_.load(std::memory_order_acquire); });
    }
};

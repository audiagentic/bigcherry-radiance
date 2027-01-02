#pragma once
// The state of one expert runner: its immutable, validated settings, its card, its stop word and its diagnostics flags.
// The helper process holds one; several can live in one process (ENG29). Every thread that runs a runner's code is bound
// to it first (RunnerBinding); deep call sites use settings() and runner(), which abort on an unbound thread.
#include "../serving/v2/helper_settings.h"
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>

namespace r3_serving {
struct RunnerContext {
    explicit RunnerContext(bc::serving::HelperSettings value, int card = 0, int instance = 0)
        : settings(std::move(value)), device(card), slot(instance) {}
    RunnerContext(const RunnerContext&) = delete;
    RunnerContext& operator=(const RunnerContext&) = delete;

    const bc::serving::HelperSettings settings;
    const int device;                            // HIP ordinal; the helper process sees only its own card, as 0
    const int slot;                              // instance slot (rad_engine_claim): shared code keeps per-slot state
    std::atomic<uint32_t> stop_word{0};          // worker_container.h: non-zero ends the runner; futex-woken
    std::atomic<uint64_t> stop_cause{0};         // worker_stop_cause.h: who asked first
    std::atomic<uint32_t> report_requested{0};   // print the placement report at the next tick
    std::atomic<uint32_t> captures{0};           // request captures written (worker_harness.h)
    std::atomic<bool> attached{false};           // published in the mailbox; it now waits for the engine's maps
};
// Touched by signal handlers.
static_assert(std::atomic<uint32_t>::is_always_lock_free && sizeof(std::atomic<uint32_t>) == sizeof(uint32_t));
static_assert(std::atomic<uint64_t>::is_always_lock_free);

inline thread_local RunnerContext* bound_runner = nullptr;
inline RunnerContext& runner() {
    if (!bound_runner) {
        std::fputs("r3_moe_worker: runner state read on a thread bound to no runner\n", stderr);
        std::abort();
    }
    return *bound_runner;
}
inline const bc::serving::HelperSettings& settings() { return runner().settings; }

// Binds the calling thread to a runner for a scope.
class RunnerBinding {
public:
    explicit RunnerBinding(RunnerContext& context) : before_(std::exchange(bound_runner, &context)) {}
    ~RunnerBinding() { bound_runner = before_; }
    RunnerBinding(const RunnerBinding&) = delete;
    RunnerBinding& operator=(const RunnerBinding&) = delete;
private:
    RunnerContext* before_;
};
} // namespace r3_serving

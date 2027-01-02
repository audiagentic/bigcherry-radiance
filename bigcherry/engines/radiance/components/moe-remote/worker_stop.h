#pragma once
#include "worker_settings.h"
#include "worker_stop_cause.h"

#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

// Stopping one runner. The stop word is set by the signal handler and by any failing thread, and futex-woken so the runner's
// main thread sleeps on it instead of polling. A lock-free atomic store plus the raw futex syscall are async-signal-safe.

namespace {
inline bool stopping() { return r3_serving::runner().stop_word.load(std::memory_order_acquire) != 0; }
inline void wake_stopped(r3_serving::RunnerContext& context) {
    context.stop_word.store(1, std::memory_order_release);
    (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&context.stop_word), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}
/* The call site is recorded (first cause wins) so the stop line says who ended the runner. */
inline void request_stop(const char* file = __builtin_FILE(), int line = __builtin_LINE()) {
    auto& context = r3_serving::runner();
    r3::moe_shm::record_stop_site(context.stop_cause, file, line);
    wake_stopped(context);
}
/* From a signal handler, which may run on a thread of no runner: the process names the runner. */
inline void request_stop_signal(r3_serving::RunnerContext& context, int sig) {
    r3::moe_shm::record_stop_signal(context.stop_cause, sig);
    wake_stopped(context);
}
}  // namespace

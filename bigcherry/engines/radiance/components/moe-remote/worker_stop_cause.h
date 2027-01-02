#pragma once
// Who asked a helper to stop. The first cause wins and is printed with the stop line, so a clean stop (placement and journal faults both 0)
// names what ended it: a signal (and which), or the source line of the failing thread that called request_stop().
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

namespace r3::moe_shm {
/* bit 63: a signal (low bits the number); otherwise the call site: file pointer (a string literal, < 2^48) << 16 | line. 0: none yet. */
inline void record_stop_cause(std::atomic<uint64_t>& first, uint64_t cause) {
    uint64_t none = 0;
    (void)first.compare_exchange_strong(none, cause, std::memory_order_acq_rel);   // lock-free: safe in a signal handler
}
inline void record_stop_signal(std::atomic<uint64_t>& first, int sig) { record_stop_cause(first, (1ull << 63) | (uint64_t)(unsigned)sig); }
inline void record_stop_site(std::atomic<uint64_t>& first, const char* file, int line) { record_stop_cause(first, ((uint64_t)(uintptr_t)file << 16) | (uint64_t)(line & 0xffff)); }
inline std::string stop_cause_text(uint64_t cause) {
    if (!cause) return "none recorded (the main loop left on its own)";
    if (cause >> 63) return "signal " + std::to_string((int)(cause & 0xffffffffu));
    const char* file = reinterpret_cast<const char*>((uintptr_t)((cause & ~(1ull << 63)) >> 16));
    const char* base = std::strrchr(file, '/');
    return std::string("request_stop at ") + (base ? base + 1 : file) + ":" + std::to_string((unsigned)(cause & 0xffff));
}
static_assert(std::atomic<uint64_t>::is_always_lock_free);
}  // namespace r3::moe_shm

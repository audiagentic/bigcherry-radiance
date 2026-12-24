#pragma once
// RSC02: BDF-scoped post-measurement VRAM accounting. It records the pre-start
// counter noise and allows only that variance. At the deadline, a card still above that level is
// decided by ownership: released when no process holds more of it than before the start. C++17 only: shared headers must also remain consumable by the
// remote-MoE worker.
#include "callback_boundary.h"
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
namespace bc::serving::session::vram {
struct Refused : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Hardware {
    // Production reads the sysfs file; tests can replace this OS boundary.
    callback::Guarded<uint64_t(const std::filesystem::path&)> read_used;
    // The session owner services its stop socket while waiting; false cancels admission.
    callback::Guarded<bool(std::chrono::milliseconds)> wait;
};
struct Observation {
    uint64_t baseline_bytes = 0;  // highest observed pre-start usage
    uint64_t tolerance_bytes = 0; // observed baseline spread, never a fixed MiB fudge
    // VRAM the KFD processes held on this card before the start; empty when KFD accounting could not be read, which
    // leaves only the counter's level to decide.
    std::optional<uint64_t> held_bytes;
};
using Baseline = std::map<std::string, Observation>;
Baseline snapshot(const std::vector<std::string>& bdfs, const std::filesystem::path& root,
                  const Hardware& hardware);
// Bytes above the ceiling that no process owns, by BDF, for the cards released by ownership at the deadline; empty
// when every counter came back to its ceiling.
using Unowned = std::map<std::string, uint64_t>;
Unowned await_release(const Baseline& baseline, const std::filesystem::path& root,
                      std::chrono::milliseconds stop_timeout, const Hardware& hardware,
                      const std::string& who = "measuring helper");
} // namespace bc::serving::session::vram

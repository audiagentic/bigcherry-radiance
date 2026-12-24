#pragma once
// RHP16: the owner persists the helper's settled calibration record. The helper prints one RHP16_CALIBRATION_JSON line in
// its log; this watcher reads the log incrementally while the session serves, and ingests that one line into the
// calibration store with provenance taken from the owner's own running manifest. Off unless the session names a store.
// A store write failure is a warning, never a serving failure. A record the helper marks UNQUALIFIED (it rests on a timeout) is never
// ingested: the watcher writes it, with the reasons, to the sidecar `<store>.unqualified.toml` (overwritten per run) and says so.
#include "live_policy_ingest.h"
#include <cstdint>
#include <filesystem>
#include <optional>
#include <nlohmann/json.hpp>
#include <string>

namespace bc::serving {

class CalibrationWatch {
public:
    enum class State { waiting, stored, refused, unqualified };
    // `target` is the owner's running manifest's identity (live_policy_target_from_manifest).
    CalibrationWatch(std::filesystem::path helper_log, std::filesystem::path store, LivePolicyTarget target);
    // Read what the helper log gained since the last poll. At most one ingest ever happens: the first complete marker
    // line decides, later polls do nothing. Returns true exactly when this poll reached a decision.
    bool poll();
    State state() const { return state_; }
    // The sentence for the owner record or stderr: what was stored, or why not. Empty while waiting.
    const std::string& detail() const { return detail_; }
    const nlohmann::json& identity() const { return target_.identity; }
    // The sidecar for a record that is not stored because it is unqualified.
    std::filesystem::path unqualified_path() const { return std::filesystem::path(store_.string() + ".unqualified.toml"); }
    // The progress line for the owner log, or empty when none is due. The helper prints a status object at the cadence of its drift
    // progress; a line is due for the first object, whenever the number of present required fields changes, and otherwise once every
    // drift window (the helper's own `drift.capacity` objects), so the interval follows the helper's observation cadence and no literal.
    std::string take_status_line();

private:
    std::filesystem::path log_, store_;
    LivePolicyTarget target_;
    uint64_t offset_ = 0;
    std::string pending_;   // an unterminated trailing line, completed by a later poll
    State state_ = State::waiting;
    std::string detail_;
    nlohmann::json status_;                 // the newest status object
    uint64_t status_seen_ = 0;              // status objects since the last printed line
    size_t printed_present_ = SIZE_MAX;     // present required fields at the last printed line
    bool decide(const std::string& payload);
    bool decide_unqualified(const std::string& payload);
};

} // namespace bc::serving

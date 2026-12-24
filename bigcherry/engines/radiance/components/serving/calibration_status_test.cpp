#include "calibration_status.h"
#include "calibration_watch.h"
#include "live_policy.h"
#include <cassert>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

namespace sv = bc::serving;
using Json = nlohmann::json;

// A status object as the helper prints it: `present` of the required fields measured, the rest absent with a reason.
static Json status(size_t present, uint64_t capacity = 4) {
    Json measured = Json::object(), absent = Json::object();
    const auto& required = sv::live_policy_required_measurements();
    for (size_t i = 0; i < required.size(); ++i) {
        if (i < present) measured[required[i]] = 1000 + i;
        else absent[required[i]] = "reason for " + required[i];
    }
    absent["abort_quiescent_ns"] = "none observed";
    return Json{{"measured", measured}, {"absent", absent},
                {"drift", {{"intervals", 4}, {"capacity", capacity}, {"horizon_observations", 30},
                           {"overlap_nearest", 0.9}, {"overlap_farthest", 0.8}, {"half_life_observations", present == required.size() ? 77 : 0}}},
                {"transactions", {{"committed", 2}, {"tail_committed", 1}, {"aborts", 0}}},
                {"accepted_heat_deltas", 9},
                {"waiting", present == required.size() ? "" : "calibration waiting: x (y)"}};
}

static bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

int main() {
    const size_t n = sv::live_policy_required_measurements().size();
    // empty: nothing from the helper yet
    assert(sv::calibration_status_line(Json()) == "calibration status: no helper status yet");
    assert(sv::calibration_status_line(Json::object()) == "calibration status: no helper status yet");
    assert(sv::calibration_status_present(Json()) == 0);
    // partial: the present values, the absent reasons, the overlap against the half-overlap target, the stall words
    const std::string partial = sv::calibration_status_line(status(3));
    assert(has(partial, "required 3/" + std::to_string(n)));
    assert(has(partial, sv::live_policy_required_measurements()[0] + "=1000"));
    assert(has(partial, sv::live_policy_required_measurements()[n - 1] + " (reason for " + sv::live_policy_required_measurements()[n - 1] + ")"));
    assert(has(partial, "overlap nearest 0.900 farthest 0.800, half-overlap target 0.450: not crossed"));
    assert(has(partial, "transactions committed 2 (tail 1), aborts 0"));
    assert(has(partial, "stalled: calibration waiting: x (y)"));
    assert(!has(partial, "COMPLETE"));
    assert(!has(partial, "abort_quiescent_ns"));   // optional: never reported as a missing required field
    // complete: all required fields, the crossing named, no stall text
    const std::string done = sv::calibration_status_line(status(n));
    assert(has(done, "COMPLETE required " + std::to_string(n) + "/" + std::to_string(n)));
    assert(has(done, "crossed at 77 observations"));
    assert(!has(done, "stalled"));
    assert(!has(done, "absent ["));

    // the watch: the first object prints, repeats wait for a drift window (the helper's own capacity), a changed present count prints at once
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("bc-status-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const auto log = dir / "helper.log";
    const auto append = [&](const Json& j) { std::ofstream(log, std::ios::app) << "RHP16_CALIBRATION_STATUS_JSON " << j.dump() << "\n"; };
    sv::LivePolicyTarget target;
    sv::CalibrationWatch watch(log, dir / "store.toml", target);
    assert(!watch.poll());
    assert(watch.take_status_line().empty());                  // nothing read yet
    append(status(3));
    assert(!watch.poll());
    assert(has(watch.take_status_line(), "required 3/"));      // the first object
    for (int i = 0; i < 3; ++i) { append(status(3)); (void)watch.poll(); assert(watch.take_status_line().empty()); }   // 3 of 4: not yet
    append(status(3)); (void)watch.poll();
    assert(has(watch.take_status_line(), "required 3/"));      // the fourth completes a drift window (capacity 4)
    append(status(4)); (void)watch.poll();
    assert(has(watch.take_status_line(), "required 4/"));      // a newly present field prints at once
    assert(watch.state() == sv::CalibrationWatch::State::waiting);
    std::filesystem::remove_all(dir);
    return 0;
}

#pragma once
// The calibrate command's progress line. The helper prints RHP16_CALIBRATION_STATUS_JSON (worker_policy_calibration.h
// calibration_status) at the cadence of its drift progress; this turns one such object into the one line the owner log gets:
// which required record fields are present (with their values) and which are absent (with the reason), the drift overlap against
// the half-life crossing, the transactions and aborts seen, and the stall reason. The required fields are the list
// live_policy_record_complete uses; nothing here names a second list.
#include <nlohmann/json.hpp>
#include <string>

namespace bc::serving {

// `status` is the helper's object; null or empty gives the "no status yet" line.
std::string calibration_status_line(const nlohmann::json& status);
// How many required fields the object carries as measured.
size_t calibration_status_present(const nlohmann::json& status);

} // namespace bc::serving

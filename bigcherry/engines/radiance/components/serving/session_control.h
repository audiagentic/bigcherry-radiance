#pragma once
#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <nlohmann/json.hpp>

namespace bc::serving::session {
/* The control socket client: "status" or "stop". The owner's reply (JSON), or nothing when no owner answers. */
std::optional<nlohmann::json> control(const std::filesystem::path& run_dir, const std::string& command,
                                      std::chrono::milliseconds timeout);

/* The last session record in the run directory, if any. */
std::optional<nlohmann::json> read_record(const std::filesystem::path& run_dir);

} // namespace bc::serving::session

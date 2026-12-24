#pragma once
// S13 P1 producer: assembles strictly sourced engine/model, owner, host and GPU observations.
#include "manifest_writer.h"
#include "serving.h"
#include <filesystem>
#include <nlohmann/json.hpp>

namespace bc::serving::v2 {
// Assembles from sources in hand: engine_plan and rank_demand as JSON (the plan cache entry), the binaries, the retention
// target, the host-ledger margin and the run id. the session owner measures with it at every manifest it writes.
nlohmann::json produce_p1(const bc::serving::ManifestInputs& manifest_inputs,
                          const nlohmann::json& facts,
                          const std::filesystem::path& sys_root,
                          const nlohmann::json& sources);
}

#include "v2/p1_producer.h"

#include <cassert>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

int main() {
  const bc::serving::Resolved empty{};
  bc::serving::ManifestInputs manifest_inputs;
  manifest_inputs.resolved = empty;
  const nlohmann::json request = {
      {"engine_plan", nlohmann::json::object()},
      {"rank_demand", nlohmann::json::object()},
      {"engine_binary", "/does/not/exist/radiance"},
      {"helper_binary", ""},
      {"margin", {{"key", "host_ledger_margin.mib"}, {"source", "cache"},
                  {"evidence", "actual-P2-measurement"}, {"mib", 1}}},
      {"run_id", "native-start"}, {"retention_target_tokens", 128}, {"kv_backing_floor_ppm", 0}, {"pin_available_bytes", 1}};
  auto rejected = [&](const nlohmann::json& j, const std::string& reason) {
    try {
      (void)bc::serving::v2::produce_p1(manifest_inputs,nlohmann::json::object(),"/",j);
      assert(false && "invalid P1 request must refuse");
    } catch (const std::runtime_error& e) {
      assert(std::string(e.what()).find(reason) != std::string::npos);
    }
  };
  auto bad = request;
  bad.erase("engine_plan");
  rejected(bad, "missing or unknown");
  bad = request;
  bad["margin"]["source"] = "guess";
  rejected(bad, "seed or a calibration-cache value");
  bad = request;
  bad["margin"]["evidence"] = "";
  rejected(bad, "margin.evidence");
}

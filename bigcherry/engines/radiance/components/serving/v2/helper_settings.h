#pragma once
/* One helper process's settings: a flat, immutable projection of the manifest the shared v1 reader verified
 * (v2::load_manifest, then v2::helper_view: helper_common, the role's patch and the lab experiment's shape, spec §2.2).
 * Not a second schema: every value is read from a v1 field and nothing is defaulted here except the diagnostics that are
 * absent from a production manifest (their off state, which is the helper's unset behaviour). The owner computes it and
 * r3_moe_worker --settings-fd FD --role helperN reads it before any GPU work; a failure is a v2::ConfigError. */
#include "manifest.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace bc::serving {

struct WorkerHelper {
    uint32_t count = 0, index = 0, engine_ranks = 0;
    bool cpu = false, power_save = true, combine = false;
    uint32_t combine_min_rows = 256, combine_threads = 8;
    bool cpu_set_auto = true;
    bool prequeue_auto = true;   /* helper_common.runtime.prequeue: auto (use the native prequeue where it qualifies) or off */
};
struct WorkerHandoff {
    std::string shm, heat, heat_form, histogram, placement;
    uint32_t max_rows = 0, small_rows = 0;
    uint32_t histogram_period_s = 0;
    uint32_t moe_down_tile = 0;
    bool skip_owned = true;
    uint32_t engine_units = 0;   // RUM36: the hottest units the engine keeps; helpers rank the rest
};
struct HelperSettings {
    WorkerHelper helper;
    WorkerHandoff handoff;
    std::string role, model, radiance_home;
    bool measuring = false;   // the measuring start: its segment identity differs from the serving one (segment_identity)
    // Projection of existing v1 identity fields, not new manifest members.
    std::string plan_cache_key, layout, objective;
    bool lab_profile = false;
    std::string plugin, plugins, formats;   // plugins: the kernel libraries in selection order, comma-separated
    std::vector<uint64_t> budgets_mib, shares;
    std::vector<double> balance_speeds;
    std::vector<uint32_t> small_lanes;
    uint64_t budget_mib = 0;
    uint32_t moe_form = 0;
    bool vecio = true, sparse_act = true;
    bool native = true, fp16 = true, ahalf = true;
    bool balance = false;
    std::string capture, poison = "0", test_stop_at;
    uint32_t capture_every = 37, capture_max = 16, trace = 0;
    uint32_t moe_probe = 0;
    bool sweep_fast = false;
    /* Live placement (spec.handoff.placement.live_policy): present when the manifest runs the policy. */
    std::optional<v2::LivePolicy> live_policy;
    /* Live calibration (spec.handoff.placement.live_calibration): present when no policy exists yet and the helper derives it. */
    std::optional<v2::LiveCalibration> live_calibration;
    /* The lab's forced schedule and no-op epoch cycle (spec.experiment.placement); 0 epoch_cycle_s = off. */
    std::optional<v2::ForcedChurn> forced;
    uint32_t epoch_cycle_s = 0;
};

/* The settings of the helper with `role`, from a manifest that read_manifest accepted. BC_CFG_UNRESOLVED_REFERENCE when
 * no helper has the role. */
v2::Result<HelperSettings> helper_settings(const v2::Manifest& m, std::string_view role);
/* The owner-to-helper wire form: the struct itself as one JSON object on a sealed memfd (--settings-fd). The reader is the
 * helper's only parser of owner input: an unknown member, a missing member or an ill-typed value is refused naming its
 * field, and so are a role that is not "helperN", an index outside the helper count and a segment name that is not one. */
nlohmann::json helper_settings_to_json(const HelperSettings& s);
v2::Result<HelperSettings> helper_settings_from_json(const nlohmann::json& j);
/* The sealed descriptor of a start: read, then helper_settings_from_json. */
v2::Result<HelperSettings> read_helper_settings(int fd);

/* load_manifest (for the start `use` names: serving, or the measuring start), then helper_settings. */
v2::Result<HelperSettings> load_helper_settings(const std::filesystem::path& path, std::string_view role, v2::PlanUse use);

}  // namespace bc::serving

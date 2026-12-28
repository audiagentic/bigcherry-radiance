#pragma once
#include "calibration.h"
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>

#include "xbigcherry.h"

namespace bc::serving {

/* memory.host_kv_mib = auto or expression: the tier the measuring start is given (serving.cpp, resolve). */
inline constexpr uint64_t kHostKvProbeMib = 1;

/* The engine options the registry binds to a field of their own beyond the hand-written resolver keys (contract amendment 13):
 * one `section.name` key each (`sampling.temp`, `limits.max_body_mib`, ...), the manifest leaf it becomes, and its shape. Read
 * from the generated registry, so a field added there is a resolver key and a manifest leaf without another table. */
struct OptionField {
    std::string section, name, key, path, kind, doc;
    std::string env;          // the environment variable the field stands in for (amendment 14), or empty for a flag
    bool is_switch = false;   // the flag takes no value: the key's one value is "on"
};
const std::vector<OptionField>& engine_option_fields();
using Json = nlohmann::json;

struct Service {
    std::string objective, retention, quality;
    uint32_t max_sessions = 0, max_context = 0;
};
struct Layout {
    std::string name;
    std::vector<std::string> engine_cards;
    std::vector<std::string> helper_cards;
};
struct Memory {
    uint64_t host_pool_mib = 0, host_kv_mib = 0, host_reserve_mib = 0;
    std::vector<uint64_t> helper_budgets_mib;
};
// Shared launcher COMMON fields live outside the exact WorkerConfig struct.
struct Handoff {
    std::string shm, heat, heat_form, histogram, placement;
    uint32_t max_rows = 0, small_rows = 0;
    uint32_t histogram_period_s = 0;
    bool moe_down_tile = true, skip_owned = true;
};
// Exact field set of moe-remote/worker_config.h::WorkerConfig.
struct Helper {
    uint32_t count = 0, index = 0, engine_ranks = 0;
    bool cpu = false, power_save = true, combine = false;
    uint32_t combine_min_rows = 256, combine_threads = 8;
    bool cpu_set_auto = true;
};
struct Engine {
    std::string model, radiance_home, kernels, placement, ngram_placement;
    std::string kv_cache_dtype, rope_scaling, prefix_resume;
    uint32_t port = 0, tp = 0, max_num_seqs = 0, max_num_batched_tokens = 0;
    uint32_t checkpoint_interval = 0, num_speculative_tokens = 0, max_model_len = 0;
    uint64_t host_pool_mib = 0, prefix_cache_mib = 0, host_headroom_mib = 0;
    // Set only when an operator gave them (RSC11 A1); absent leaves radiance's own default.
    std::optional<std::string> tp_wire;
    bool no_prefix_cache = false;
    std::optional<uint32_t> gpu_headroom_mib;
};
struct Config {
    uint32_t schema_version = 1;
    Service service;
    Layout layout;
    Memory memory;
    Handoff handoff;
    Helper helper;
    Engine engine;
};
// The representable engine settings reported by the matched native parser.
struct NativeEngineSettings {
    uint32_t port, max_context, max_sequences, max_batched_tokens, checkpoint_interval;
    std::optional<uint32_t> speculative_tokens;   // unset: native "auto" depth, the engine decides
    std::vector<std::string> kernels;
    std::string placement, ngram_placement, kv_dtype, rope_scaling, prefix_resume;   // rope_scaling empty: model-defined
    bool prefix_cache;
    bool profile_ops = false;   // per-op timing (models.<id>.profile-ops): the runtime MTP replay guard exempts it
    std::optional<uint32_t> prefill_interleave;
    // The native tuning projection (kNativeTuningFields). The engine validates YAML;
    // the resolver validates the manifest field types and ranges.
    std::map<std::string, nlohmann::json> tuning;
    std::string kv_cache_method;   // the host KV tier's cache method as authored; empty: not stated
    // Every option the YAML states, flag -> its values as the YAML wrote them, one per occurrence (inspector report engine.options). The stored plan
    // is keyed on these but for native_plan_neutral.h.
    std::map<std::string, std::vector<std::string>> options;
    std::string overlap_size;   // as authored, empty when omitted
};
// One serving config as its native YAML states it, read by the engine's own parser through the device-free inspector
// (session.h inspect_config_file): the config name is the file stem. This replaces the RSC12 TOML catalogue as the
// resolver's source of a config's model, ranks, helpers, wire and BigCherry-owned settings.
struct InspectedConfig {
    std::string name;
    std::filesystem::path yaml_path;   // the file read; its directory's sibling heat/ holds @layouts/heat seeds
    std::string sha256;                // digest of the exact bytes the inspector parsed
    std::filesystem::path radiance_home;   // the canonical runtime home that parsed them (a start must keep it)
    std::string model;                 // as authored: absolute, or relative to the model root
    std::optional<std::string> tp_wire;
    XBigcherry x;
};
struct Options {
    std::filesystem::path sys_root = "/";
    // Directories holding NAME.yaml configs (--configs); empty: BIGCHERRY_CONFIGS. A release carries none (RSC52).
    std::vector<std::filesystem::path> configs;
    // The root a config's relative model path is under (--model-root); bc-serve reads no environment for it.
    std::filesystem::path model_root;
    // Internal session-owner context: no CLI flag. Only serve/replay populates
    // it, to derive mutable handoff.histogram under the run directory.
    std::filesystem::path run_dir;
    // The measuring helpers' card-memory records (helper_memory.h): a derived helper budget is no larger; empty: none.
    std::filesystem::path helper_memory;
    // A calibration cache (RHP12 refits) layered over the compiled-in seeds; empty: seeds only.
    std::filesystem::path calibration_cache;
    // Why the work root's default store is not used ("" = no reason to give); calibration_cache is empty then.
    std::string calibration_refusal;
    // Typed decisions made by the session owner (selection, measured budgets, runtime paths).
    // Later decisions supersede earlier ones during measuring retries.
    std::vector<std::pair<std::string, Json>> decisions;
    // The config named by layout.name, read from its YAML: when set, it is the one config the resolver knows (the
    // catalogue readers are gone); the caller runs the inspector first. Empty only for tests of layout files.
    std::optional<InspectedConfig> inspected;
};
std::optional<std::string> session_string(const Options& options, const std::string& section, const std::string& key);
struct Resolved {
    Json host_kv_request; // validated authored fixed/auto/expression intent; values carry the numeric engine projection
    // Nothing stated memory.host_kv_mib: the writer then takes the larger of the default and
    // auto (ledger.h, unstated_host_kv). Not written to the manifest.
    bool host_kv_unstated = false;
    Config typed;
    Json values, provenance, facts, manifest;
    std::string hash;
    Json layout_calibration = Json::array();   // x-bigcherry.calibration of the layout read
};

// The release's seeds, the layout's own values (x-bigcherry.calibration) and the host's refits, for a resolved layout.
Calibration calibration_of(const Resolved& r, const std::filesystem::path& cache);

// handoff.live_moves: whether a serving start may apply a saved live-placement record (off by default, RUM57).
inline bool live_moves_on(const Resolved& r) {
    return r.values.is_object() && r.values.contains("handoff") &&
           r.values.at("handoff").value("live_moves", std::string("off")) == "on";
}

/* x-bigcherry.handoff.learned-placement (learned_placement.h). */
inline bool learned_placement_on(const Resolved& r) {
    return r.values.contains("handoff") && r.values.at("handoff").value("learned_placement", std::string("off")) == "on";
}
Json detect(const std::filesystem::path& root = "/");
// RSC38: host memory that a start can have back (kept caches in shared memory, which the owner drops before the engine
// starts). While one of these lives, detect() counts it as free, so a plan is sized as if the files were not there.
class ReclaimableHostMemory {
public:
    explicit ReclaimableHostMemory(uint64_t bytes);
    ~ReclaimableHostMemory();
    ReclaimableHostMemory(const ReclaimableHostMemory&) = delete;
    ReclaimableHostMemory& operator=(const ReclaimableHostMemory&) = delete;
};
Json json_schema();
// The resolver's schema defaults, {"section.key": value}. A member at its default says nothing a start did not already
// know, so stored-plan comparisons leave it out: adding a defaulted option changes no stored plan.
Json schema_defaults();
Resolved resolve(const Options& options, const Json& facts,
                 const NativeEngineSettings* native = nullptr);
/* The one named config of Options::inspected as a layout, with its file: {"layout": {name: table}, "source": {name: path},
 * "kind": {name: "config"}}. Refused when no config was read. */
Json load_layouts(const Options& options);
/* archs.yaml reserve-mib of a card type: the VRAM a card of it keeps free. */
uint64_t arch_reserve_mib(const std::string& arch);
} // namespace bc::serving

#pragma once
// Native YAML options that never change what the engine's measuring start (--plan-memory) finds: they are request
// policy, scheduling timing, sampling defaults, diagnostics or calibration inputs. Every OTHER option the YAML states is part
// of the stored-plan key (stored_manifest_cache.cpp, "native_options"), so an option nobody has classified is keyed:
// the cost of a wrong guess is one extra measurement, never a plan that no longer fits. Add an option here only with a
// reason a reader can check against the planner; the engine's own CTest (native_fleet_config_test, built with the engine) holds
// this list to the engine's option table (no stale entry, no duplicate, a reason on each).
#include <string_view>

namespace bc::serving {
struct PlanNeutralOption { std::string_view flag, reason; };
inline constexpr PlanNeutralOption kPlanNeutralOptions[] = {
    // sampling defaults and request shaping: applied per request after the plan
    {"--temp", "sampling default"}, {"--top-k", "sampling default"}, {"--top-p", "sampling default"},
    {"--min-p", "sampling default"}, {"--typical-p", "sampling default"}, {"--xtc-probability", "sampling default"},
    {"--xtc-threshold", "sampling default"}, {"--repeat-last-n", "sampling default: a window over the existing token row (sample/sampler.cpp), no buffer sized by it"},
    {"--repetition-penalty", "sampling default"}, {"--presence-penalty", "sampling default"},
    {"--frequency-penalty", "sampling default"}, {"--dry-multiplier", "sampling default"},
    {"--dry-base", "sampling default"}, {"--dry-allowed-length", "sampling default"},
    {"--dry-penalty-last-n", "sampling default: the tail of the existing row (sample/sampler.cpp), no buffer sized by it"}, {"--dry-sequence-breakers", "sampling default"},
    {"--default-max-tokens", "request default"}, {"--max-tokens-cap", "request cap"}, {"--max-n", "request cap, checked against the queue at admission (config.cpp), no allocation"},
    {"--max-stop-bytes", "request cap"}, {"--max-stop-strings", "request cap"},
    {"--max-queued-requests", "host admission queue depth (engine.cpp o.queue_depth; no device allocation)"},
    {"--thinking-token-budget", "chat policy"}, {"--reasoning-effort", "chat policy"},
    {"--reasoning-effort-map", "chat policy"}, {"--reasoning-format", "chat policy"},
    {"--override-chat-template", "chat text"}, {"--chat-template-kwargs", "chat text"},
    {"--generation-config", "sampling defaults file, read per request default"},
    {"--draft-hybrid", "scheduler.cpp selects a lookup or head proposal at runtime with the same planned draft depth"},
    // Queue timing does not affect memory allocation.
    {"--sched-max-wait-ms", "queue timing"}, {"--preempt-wait-ms", "queue timing"},
    // where and what by name: the listener is not memory, and the model is keyed by its file identity (model_artifact),
    // never by a path that differs between hosts and installs
    {"--served-model-name", "the name requests use"}, {"--port", "listener"}, {"--host", "listener"}, {"--model", "keyed by file identity"},
    {"--radiance-home", "which build runs the plan is provenance"},
    // diagnostics, KLD and calibration runs: they do not serve and never reach the plan
    {"--autodiagnose", "diagnostics"}, {"--diagnose", "diagnostics"}, {"--diagnose-baseline", "diagnostics"},
    {"--diagnose-concurrency", "diagnostics"}, {"--diagnose-corpus", "diagnostics"},
    {"--diagnose-prefill", "diagnostics"}, {"--diagnose-runs", "diagnostics"}, {"--diagnose-tokens", "diagnostics"},
    {"--kld-corpus", "KLD run"}, {"--kld-lora", "KLD run"}, {"--kld-lora-sources", "KLD run"},
    {"--kld-out", "KLD run"}, {"--kld-record", "KLD run"}, {"--kld-ref", "KLD run"}, {"--kld-top", "KLD run"},
    {"--calib-corpus", "calibration run"}, {"--calib-dir", "calibration run"}, {"--calib-layers", "calibration run"},
};
}  // namespace bc::serving

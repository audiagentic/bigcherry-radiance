#pragma once
/* RSC02: the serving session owner, dense and ordered-helper sessions.
 *
 * `bc-serve serve` is one foreground process that owns a whole serving session: it takes the session lock in
 * the run directory, makes the measured manifest (measuring first on a plan-cache miss), starts the engine from
 * that manifest in its own process group, waits for /health, sends the start canary, then answers `status` and
 * `stop` on a control socket in the run directory until a stop request, a signal or a child's exit. It then
 * stops every child in order (SIGINT, bounded wait, SIGKILL, bounded wait) and reports success only when every
 * child has verifiably exited. `bc-serve start` is `serve` detached (setsid), returning once the session is
 * running or has failed; `stop` and `status` talk to the owner over the socket only, never by signalling a
 * recorded PID (a PID can be reused).
 *
 * A child gets its configuration from its manifest only: its environment is the owner's, with every bigcherry
 * setting variable (R3_*, RAD_*, BC_*, BIGCHERRY_*) and every device-visibility variable removed, plus the
 * runtime's own (RADIANCE_HOME and the device visibility of its cards). Power is an interface for RSC02 step 4;
 * the lab modes and guards are step 3. The Python supervisor remains the behavioural reference through RSC11
 * S16. */
#include "session_limits.h"
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/types.h>

#include <nlohmann/json.hpp>

#include "callback_boundary.h"
#include "session_control.h"
#include "helper_vram.h"
#include "lab_experiment.h"
#include "serving.h"
#include "stored_manifest.h"
#include "v2/manifest.h"
#include "v2/native_config_snapshot.h"
#include "xbigcherry.h"
#include "v2/s10_inputs.h"

namespace bc::serving::power {
class SessionPower;
}

namespace bc::serving { struct NativeWriterRequest; }   // manifest_writer.h

namespace bc::serving::session {

using bc::serving::Timing;

class PinnedManifest; // a sealed, owner-held execution handoff, not a rewritten v2 manifest
struct NativeEngineLaunch;

using Env = std::map<std::string, std::string>;
// The shared C++17 callback boundary owns every injected callable; no second wrapper.
template <class Signature> using Callback = callback::Guarded<Signature>;

/* --- children
 * -------------------------------------------------------------------------------------------------- */

/* The environment a child starts with: `inherited` (the owner's, NAME=VALUE) without any bigcherry setting or
 * device-visibility variable, then `runtime` on top. */
Env child_environment(char** inherited, const Env& runtime);
// Capture the filtered owner environment plus explicit overrides once, for a multi-stage native admission path.
Env current_child_environment(const Env& runtime);

/* Start argv[0] (a path, never searched) in a new session and process group with exactly `env`, stdin from
 * /dev/null, stdout and stderr appended to `log`. The child waits before exec until `recorded(pid)` has
 * returned (the caller makes it durable there); when `recorded` throws, or this process dies first, the child
 * exits without running anything and the exception is rethrown. An optional working-directory fd is used with
 * fchdir only after registration; it remains close-on-exec. Throws, naming the program, on launch failure. */
pid_t spawn(const std::vector<std::string>& argv, const Env& env, const std::filesystem::path& log,
            const Callback<void(pid_t)>& recorded = {}, int inherited_manifest_fd = -1,
            int working_directory_fd = -1, const std::vector<int>& more_inherited_fds = {});

/* A child of this process: whether it is still running (reaps it when it has exited; its status goes to
 * `status`). */
bool running(pid_t pid, int* status = nullptr);

/* Stop a child's process group: `first` (SIGINT for the engine), up to `grace` for it to exit, then SIGKILL and
 * up to `grace` again. True only when the child has exited and been reaped and no process is left in its group.
 */
bool stop_child(pid_t pid, int first, std::chrono::milliseconds grace);

/* A process's start time (clock ticks since boot, /proc/PID/stat field 22): with the PID, it names one process
 * even after the PID is reused. Nothing when the process is gone. */
std::optional<uint64_t> start_time(pid_t pid);

/* The processes a session record lists that are still the same processes (PID and start time): an owner that
 * died without stopping them leaves them here. */
std::vector<nlohmann::json> alive_recorded(const nlohmann::json& record);
// RSC66: the recorded owner lives and is writing its kept cache before or during its stop.
bool saving_cache(const nlohmann::json& record);

/* --- the engine's HTTP endpoint
 * ---------------------------------------------------------------------------------- */

struct HttpReply {
    int status = 0;
    std::string body;
};
/* One HTTP/1.1 request to 127.0.0.1:port; nothing on a connection or protocol failure or after `timeout`. */
std::optional<HttpReply> http(int port, const std::string& method, const std::string& path,
                              const std::string& body, std::chrono::milliseconds timeout);

/* The start canary: a deterministic completion (temperature 0) whose text must contain `expect`,
 * case-insensitively. Nothing when it passes, else why it failed (transport, not a completion, or the answer).
 */
std::optional<std::string> canary(int port, const std::string& prompt, const std::string& expect,
                                  std::chrono::milliseconds timeout);

/* --- the session
 * ------------------------------------------------------------------------------------------------- */

/* The role order is manifest order: helper0 makes the shared segment, helper1 attaches to it.
 * Each helper starts with --settings-fd FD --role helperN (its typed settings, sealed); device visibility is environment-only. */
struct HelperStart {
    std::string role;
    std::vector<std::string> argv;
    Env runtime;
    std::shared_ptr<PinnedManifest> settings; // the helper's typed settings (sealed memfd), inherited as --settings-fd
};

/* What the plan step hands the owner: one manifest and all of its children. */
struct EngineStart {
    std::filesystem::path manifest; // durable writer/replay path, retained for receipts and indexing
    std::string stored_sha256; // original authenticated bytes, verified again against the pinned handoff
    std::shared_ptr<PinnedManifest>
        pinned_manifest;              // keeps a sealed file open across children; null on first start
    std::chrono::milliseconds canary_timeout{};   // the owner's, for the runtime guard's replay
    std::vector<std::string> argv;    // the engine binary, --config /proc/self/fd/N, --bc-admission-fd M; nothing else
    std::shared_ptr<PinnedManifest> config;     // the admitted raw YAML, sealed (--config)
    std::shared_ptr<PinnedManifest> admission;  // the engine admission document, sealed (--bc-admission-fd)
    std::vector<HelperStart> helpers; // ordered, prior to the engine
    Env runner_visibility;            // the engine's devices when it runs the helpers itself (ENG29); empty otherwise
    std::vector<std::string> runner_cards;   // those helpers' cards in helper order; empty when they are processes
    std::string handoff_shm;          // unique to this owner; non-empty only with helpers
    Env runtime;                      // RADIANCE_HOME, ROCR_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES
    int port = 0;
    // Captured by the owner immediately before the engine's pre-exec fork.
    // A previous session's heat file cannot satisfy this launch's guard.
    std::chrono::system_clock::time_point engine_launched_at{};
    nlohmann::json summary = nlohmann::json::object(); // what `status` reports about the selection
    // Generated by the owner at each serving engine spawn; never persisted in a manifest.
    std::string heat_session_nonce;
    // Native launches retain the admitted working directory and exact environment across child starts.
    std::shared_ptr<const NativeEngineLaunch> native_launch;
    // The admitted native YAML turns on per-op timing (models.<id>.profile-ops, as the engine's inspector parsed it):
    // the runtime MTP replay guard exempts the start, as it does a lab experiment's profile_ops.
    bool native_profile_ops = false;
    // Set when this start reused the work root's stored measurement: if the engine then fails to come up on that
    // plan, the owner drops the entry so the next start measures afresh.
    std::filesystem::path reused_store;
    // Learned placement is on: the route counts of this session's histogram go into this store once the engine is gone.
    std::filesystem::path learned_store;
    std::filesystem::path learned_histogram;
    // Why this start did or did not reuse the stored plan (plan_reuse_json), and the monotonic milliseconds the
    // planning phases took (yaml_inspect, runtime_identity, store_lookup, replay or measure). Both are recorded
    // once in the session record; empty for a start that has no named store.
    nlohmann::json plan_reuse = nlohmann::json::object();
    nlohmann::json phase_ms = nlohmann::json::object();
    std::uint64_t native_helper_resident_mib = 0; // measured by the owner, outside the engine's P1 record
    // A forced placement schedule (`quality` or `serve --lab-experiment`): the placement transactions the helper
    // must have committed when scoring ends or serving stops (steps x repeat); 0 for every other start.
    std::uint64_t forced_transactions = 0;
    std::uint64_t epoch_cycle_s = 0;   /* a lab run of the same-placement epoch cycle (RHP11): its period, with no schedule */
    std::uint64_t trace_level = 0;     /* a lab run of the helper lanes' request trace (ENG05): every Nth request */
    // Set only by a native preflight: the inspector's strict receipt for the admitted YAML (no child was started).
    nlohmann::json native_preflight_receipt = nlohmann::json::object();
    // The resolver's values after the admitted YAML is applied: what the serve path plans from.
    nlohmann::json native_preflight_values = nlohmann::json::object();
    std::string rekey_outcome, rekey_old_key, rekey_new_key;

    // The exact strict document that was admitted and will be consumed by this role.
    // Stored replay and fresh launches use a sealed descriptor; manifest remains the durable public path.
    std::filesystem::path execution_manifest() const;
    // The same document as a typed value: the one the owner admitted this run (no second read of its own file), or, for
    // an EngineStart built without one, the strict read of execution_manifest().
    std::shared_ptr<const v2::Manifest> admitted;
    v2::Result<v2::Manifest> admitted_manifest() const;
};

struct Canary {
    std::string prompt = "The capital of France is";
    std::string expect = "Paris";
};

/* Wait up to the given time while the owner answers its control socket; false once a stop is requested. */
using Wait = Callback<bool(std::chrono::milliseconds)>;

// A role is a compile-time authority class, distinct from the event/ledger
// label. Only CPU-only planning children are allowed before power admission.
enum class ChildKind : uint8_t { native_config_inspector, measuring_helper, measuring_engine };

/* The owner registers every planner child (including the CPU-only writer and native inspector)
 * before its pre-exec gate is released. Every child is reaped and journalled;
 * measuring and serving processes require durable power admission. */
struct Hooks {
    Wait wait;
    Callback<void(ChildKind kind, const std::string& role, pid_t pid, const std::filesystem::path& log)>
        started;
    Callback<void(pid_t pid)> ended;                     // the step verified this process's exit
    // The cards (PCI addresses) an engine child, measuring or serving, is about to take: called before it is launched, so
    // the owner can read their VRAM counters first and wait for them after (Session::card_sys_root).
    Callback<void(const std::vector<std::string>&)> engine_cards;
    Callback<void()> await_measurement_release;
    Callback<void(const std::string&)> selected_segment; // journal a unique helper segment before measuring
    // RSC38: a measuring pass is about to take real host memory for this draft: kept caches in its way go first.
    Callback<void(const v2::Manifest&, const std::filesystem::path& sys_root)> make_room;
    // Exactly one manifest-authenticated power admission, after the writer
    // resolves selected cards but before any measuring/serving child starts.
    // The path names the pinned file for the session record; the typed manifest is the S10 output the power plan comes from.
    Callback<v2::Status(const std::filesystem::path&, const v2::Manifest&, v2::PlanUse)> admit_power;
    // The work root's power-profiles.yaml ("" = no work root: only the stock profile). A serving start creates it, or
    // adds its missing `default`; anything else (explain) only reads.
    std::filesystem::path power_profiles_file;
    bool power_profiles_writable = false;
    // One owner-recorded bound for verified measuring-helper teardown AND counter release.
    std::chrono::milliseconds helper_stop_timeout{std::chrono::seconds(60)};
    std::chrono::milliseconds measuring_helper_timeout{Timing{}.measuring_helper_timeout};
    std::chrono::milliseconds measuring_engine_timeout{Timing{}.measuring_engine_timeout};
    // The config's x-bigcherry.limits, after each inspection: the owner's waits from here on.
    Callback<void(const nlohmann::json& section)> limits;
    // A phase with `helpers` helpers begins (a measuring pass, or the serving start): the owner publishes how long the
    // clients are to wait, and refuses a stated total below what the phases allow.
    Callback<void(bool measuring, std::size_t helpers)> phase;
    // Tests only (RSC51): sees each draft and measured writer request before the call.
    Callback<void(NativeWriterRequest&)> writer_request;
};

/* The plan step refused or could not make the manifest (the session ends with exit 97, nothing started for
 * serving). */
struct PlanFailed : std::runtime_error {
    using std::runtime_error::runtime_error;
};
// A stop request interrupted planning; the owner must still verify all child exits
// and restore power before reporting a clean stop. A real plan refusal remains PlanFailed.
struct PlanStopped : PlanFailed {
    using PlanFailed::PlanFailed;
};
struct ReplayFailed : PlanFailed {
    ReplayRefusal reason;
    ReplayFailed(ReplayRefusal why, const std::string& detail) : PlanFailed(detail), reason(why) {}
};

/* Step 4 power transaction boundary. Step 2 never writes device settings.
 * Both operations are optional as a pair: apply before measuring and restore only AFTER every child exited,
 * including a partially failed apply. Step 4 supplies the journaled implementation. */
struct PowerHook {
    // Compatible directly with step 4 SessionPower::begin()/finish(): both return v2::Status.
    // A returned failure must be observed, not discarded through a void callback.
    Callback<v2::Status()> apply;
    Callback<v2::Status()> restore;
    // An alternative to apply for actual SessionPower: the planner supplies a
    // strictly authenticated manifest before starting its measuring children.
    Callback<v2::Status(const std::filesystem::path&, const v2::Manifest&, v2::PlanUse)> begin_manifest;
    Callback<v2::Status(const std::filesystem::path&)> verify_serving;
    Callback<v2::Status(bool)> gfxoff_window; // false: floor; true: loaded idle
    Callback<void()> verified_exit;           // the owner calls only after verified child exit
};

// Bridge the actual step-4 transaction into the session owner's guarded
// Status-returning hooks. SessionPower must outlive serve().
PowerHook hooks_for_power_transaction(power::SessionPower& transaction);

struct QualityScore {
    // Score: `reference` is a recorded KL directory and `output` the report to write. Record: `corpus` is set,
    // `reference` is an existing empty directory the engine writes the reference into, and `output` is empty.
    std::filesystem::path reference, output, corpus;
    bool record() const { return !corpus.empty(); }
};
// The run directory's lock and control socket, passed from a start's first owner to its second: never released between
// them, so a stop sent in that gap reaches the second owner.
struct HeldControl {
    int lock = -1, listen = -1;
    std::filesystem::path socket;
    std::vector<std::string> warnings;   // why the first owner gave up, for the second one's start report
    HeldControl() = default;
    HeldControl(const HeldControl&) = delete;
    HeldControl& operator=(const HeldControl&) = delete;
    ~HeldControl();
};

struct Session {
    PowerHook power_hook;
    // Set: this owner may end in kMeasureAgain when the engine's plan check refuses a stored measurement, or when the
    // host has less free memory at the start than the plan was made for; it asks only after every child exited and power
    // was restored, and the answer says whether this process may still use the cards.
    Callback<bool()> may_measure_again;
    HeldControl* held_control = nullptr;   // set by serve_measuring_again
    std::optional<QualityScore> quality;   // foreground native-v3 score against a recorded reference
    // `serve --lab-experiment`: the owner checks the forced schedule at stop, and a stop before serving is a failure.
    bool lab_run = false;
    std::filesystem::path run_dir;
    // RSC38: the file this config's RAM cache is kept in over a swap (`serve --keep-cache-dir`), in a folder shared by
    // the models of one front. Empty paths disable the corresponding tier.
    std::filesystem::path keep_cache_file, keep_cache_disk_file;
    // Production owners publish the admitted manifest's native feature snapshot.
    // Fake-engine lifecycle tests explicitly opt in with a v2-shaped fixture.
    bool publish_feature_states = false;
    std::filesystem::path effective_store_root; // Named production starts only.
    bool strict_production_features = false;
    // Default off (empty). A calibration store path makes the owner watch helper 0's log for the one settled
    // RHP16_CALIBRATION_JSON line and ingest it there with provenance from its own running manifest.
    // A store write failure is a warning in the session record, never a serving failure.
    std::filesystem::path calibration_ingest_store;
    // Explicit native-serving diagnostic: per-pass HIP event phases under run_dir;
    // absent means no events, no file and no change to recording.
    bool step_phase_trace = false;
    // Explicit diagnostic (ENG23): the serving engine times every dispatch of one recorded pass in N on card 0 into
    // run_dir/dispatch-stamps.csv; 0 sets nothing. Measuring runs and helpers are never stamped.
    uint32_t dispatch_stamps = 0;
    Timing timing;
    Canary canary;
    // Cards released before `stop` answers. Just before an engine child (measuring or serving) is launched the owner reads
    // the VRAM counter of each card it takes, once per card and session (the baseline); once every child is verified gone
    // it waits until each of those cards is back to its baseline (vram::await_release: the baseline plus the idle noise
    // observed then; at the deadline,
    // a card still above that is released when it has stopped moving and no process holds more of it than before). Only the cards an engine takes are read, so a card nothing here uses can neither delay nor block a
    // start. `stop_grace` is a PER-STAGE allowance here, as it is for the children: each child's termination gets it, then
    // the card release gets it again (the stop client's own wait, 10 min in main.cpp, covers the engine and the helpers of
    // a tp3 session with room to spare at the 60 s default). Empty root: no wait (owner-only fakes).
    // `card_release` is the counter/wait seam the tests drive.
    std::filesystem::path card_sys_root;
    vram::Hardware card_release;
    // Optional post-canary runtime guard (MTP replay, live heat and policy).
    // The real CLI binds this; owner-only fakes can omit it.
    Callback<v2::Status(const EngineStart&, const std::filesystem::path& engine_log)> runtime_guard;
    // Actual live worker and heat checks, not the manifest's startup decision.
    Callback<v2::Status()> runtime_watch;
    // Injectable process boundary after the last authenticated byte check
    // but before fork/exec. Production leaves it empty; a test can replace
    // the operator's pathname at exactly the unsafe TOCTOU boundary.
    Callback<v2::Status(const EngineStart&)> before_gpu_start;
    // The plan step: runs with the session lock held, before any serving process starts (it may run measuring
    // starts of its own, registered through the hooks and stopped before it returns). Throws to refuse.
    Callback<EngineStart(const std::filesystem::path& run_dir, const Hooks& hooks)> plan;
};

// serve()'s result when the same start must run again (only with Session::may_measure_again).
inline constexpr int kMeasureAgain = -1;
// serve(), and when it ended in kMeasureAgain, exactly one more serve() of a freshly made session, which plans again:
// it measures where the stored entry was refused and removed, and sizes itself to the memory free now.
int serve_measuring_again(const Callback<Session()>& make);

/* The owner, in the foreground: 0 after a requested stop with every child exited; non-zero after a refusal, a
 * failed start, a child's exit while serving, or a child that could not be verified to exit. The session
 * record (run_dir/session.json) says which, with every event. */
int serve(const Session& session);

/* `serve` detached: re-executes `self_argv` (this bc-serve with `serve` and its options) in a new session, its
 * output in run_dir/owner.log, and waits up to `timeout` for the session to be running (0) or to have failed
 * (1). */
int start_detached(const std::vector<std::string>& self_argv, const std::filesystem::path& run_dir,
                   std::chrono::milliseconds timeout);

/* --- the engine-only plan step
 * ------------------------------------------------------------------------------------ */

struct ManifestRun {
    int exit = 0;
    std::string out, err;
};
/* A planning child's captured result (the native config inspector): run by the owner through `hooks.wait` (it keeps
 * answering its socket; a stop request ends the child and throws PlanFailed) and registered through
 * `hooks.started`/`ended` (an exit it cannot verify leaves the child the owner's to stop). The inspector calls the
 * same runner with its descriptors; this plain form is its card-free test seam. */
ManifestRun run_to_completion(const std::vector<std::string>& argv, const Env& env, const Hooks& hooks = {});

struct NativeConfigInspection {
    std::string snapshot_sha256;
    std::filesystem::path resolution_root;
    std::uint32_t abi_version = 0;
    bool step_phase_trace = false; // absent in older inspector reports: never assume support
    std::string model;
    std::string radiance_home;
    std::string listener_host;
    int tp = 0;
    std::optional<std::string> tp_wire;
    std::vector<int> cards;
    std::vector<std::string> rank_devices;
    NativeEngineSettings settings{};
    XBigcherry x_bigcherry;   // the file's BigCherry-owned section, decoded against the closed v1 schema
    v2::PowerSite power_site;           // per-card settings from power-profiles.yaml's devices (empty without them)
    v2::PowerProfiles power_profiles;   // the named power profiles, converted by the same engine and decoded strictly
    Json receipt;
};

/* Ask the matched Radiance binary to parse and resolve the admitted native YAML snapshot under its recorded
 * root. `native_environment` supplies the same explicit configuration environment selected for the later child;
 * it is never inferred from a mutable authored path. A supplied root fd is borrowed from the planner and checked
 * against the recorded path before and after the child. The inspector is owner-tracked and reaped before return. */
// The one ordered BDF -> child visibility mapping of an engine: ROCR_VISIBLE_DEVICES lists each rank's HIP ordinal in
// rank order, HIP_VISIBLE_DEVICES is 0..n-1. A BDF absent from the inventory is refused naming it.
/* `bc-serve helper-exec MANIFEST helperN [--measuring] -- WORKER [ARGS...]` (lab scripts running one helper alone). */
int helper_exec_command(int argc, char** argv);
/* The rules of the named profile `name` from the loaded profile file; empty rules for stock; a PlanFailed naming the file when
 * the name is not there. */
v2::S10PowerProfile selected_power_rules(const v2::PowerProfiles& loaded, const std::string& name);
Env engine_visibility(const std::filesystem::path& home, const std::vector<std::string>& cards, const Json& facts);
NativeConfigInspection inspect_native_config(const std::filesystem::path& engine,
                                             const NativeConfigSnapshot& snapshot,
                                             const Env& complete_environment, const Hooks& hooks = {},
                                             int resolution_root_fd = -1);
// Reads a serving config's native YAML through the engine's own parser, device-free: the inspector child runs with
// every GPU hidden (ROCR/HIP_VISIBLE_DEVICES=-1), so a start's first step needs no card and selects none. The result is
// the resolver's source of the config (ranks, helpers, wire, BigCherry-owned settings); the later inspect with the
// selected cards stays the admission check.
InspectedConfig inspect_config_file(const std::filesystem::path& engine, const std::filesystem::path& yaml,
                                    const std::filesystem::path& radiance_home, const std::filesystem::path& model_root,
                                    const std::filesystem::path& sys_root, const Hooks& hooks);
// The same for bytes already sealed in a snapshot (a stored manifest's admitted YAML): `name` and `yaml_path` label it.
InspectedConfig inspect_config_snapshot(const std::filesystem::path& engine, const NativeConfigSnapshot& snapshot,
                                        const std::string& name, const std::filesystem::path& yaml_path,
                                        const std::filesystem::path& radiance_home,
                                        const std::filesystem::path& sys_root, const Hooks& hooks,
                                        const Env& runtime_overrides = {},
                                        NativeConfigInspection* report = nullptr);

// A build-tree start's runtime home, derived from its engine: <build>/bin/radiance gives <build>/radiance_home, which must
// hold this very bc-serve (<home>/bin/bc-serve), so a start never mixes builds. Refused when the home is missing or this
// executable is not the one in it. The runtime home is a machine fact.
std::filesystem::path derive_build_runtime_home(const std::filesystem::path& self,
                                                const std::filesystem::path& engine_binary);

// Sets options.inspected for the named config: `yaml` when given, else NAME.yaml of the config sources. The runtime home
// is the home of this executable's build or installed prefix; the engine is
// `engine_binary` or <home>/../bin/radiance. A config with no YAML is refused.
void attach_inspected_config(Options& options, const std::string& name, const std::filesystem::path& yaml,
                             const std::filesystem::path& self, const std::filesystem::path& engine_binary,
                             const Hooks& hooks, const std::filesystem::path& resolution_root = {},
                             const Env& runtime_overrides = {}, const NativeConfigSnapshot* sealed = nullptr,
                             NativeConfigInspection* report = nullptr);

NativeConfigInspection inspect_and_reconcile_native_config(
    const std::filesystem::path& engine, const NativeConfigSnapshot& snapshot,
    const std::filesystem::path& selected_radiance_home, const std::filesystem::path& selected_model,
    const Env& complete_environment, const std::vector<std::string>& selected_engine_bdfs,
    int selected_tp, const Hooks& hooks = {}, int resolution_root_fd = -1);

// Private native YAML selection and runtime overrides, with no new CLI spelling.
// A stored replay consumes its embedded YAML and uses only the root and runtime settings here.
struct NativeAdmissionRequest {
    std::filesystem::path authored_yaml;
    std::filesystem::path resolution_root;
    Env runtime_overrides;
};

// What the operator asked of the power controller for this start and the evidence the resolver may use for it.
struct PowerRequest {
    bool apply = false;                 // --allow-power-apply
    v2::S10PowerEvidence evidence;      // probe (site overrides come from the config)
};

struct EnginePlanInputs {
    PowerRequest power;
    Options options;            // the resolver's inputs: layout, model root and session decisions
    std::filesystem::path self; // this bc-serve (writes the manifests)
    std::filesystem::path stored_manifest; // explicit immutable replay input (never a writer output)
    std::string named_config;              // explicitly selected new RSC12 config; enables static-key reuse
    std::filesystem::path work_root;       // the platform's work root (--work-root): holds the named-config store; empty: every start measures
    std::filesystem::path calibration_records_file; // real writer P2 source, part of static input key

    // OS/dependency seams: only the production default calls the real detector,
    // compiled-in resolver, model/build identity and live P1 probe. Tests supply
    // card-free facts but still call replay_stored_manifest through Session::plan.
    Callback<v2::P1LiveRoom(const v2::Manifest&, const nlohmann::json&)> replay_live_room;

    std::filesystem::path engine_binary;    // empty: <radiance_home>/../bin/radiance
    std::filesystem::path helper_binary;    // empty: <radiance_home>/helpers/r3_moe_worker
    std::optional<NativeAdmissionRequest> native_admission; // required by plan_engine_only; a stored replay may omit it
    // Offline admission check (`bc-serve explain CONFIG --native-config YAML`): resolve, inspect and reconcile the
    // admitted YAML exactly as a serve start does, then stop before the writer, the power admission and every
    // engine or helper child. It needs native_admission and takes no GPU.
    bool native_preflight = false;
    // With native_preflight: convert this config's stored plan to the container identity (records_rekey.h); true = dry run.
    std::optional<bool> rekey_dry_run = std::nullopt;
    bool step_phase_trace = false; // refuse unsupported requests before measuring or power admission
    bool quality_score = false; // this owner must be the admitted runtime home's executable
    // `quality` or foreground `serve` only: the forced placement schedule (`--lab-experiment FILE`). The manifest is then a
    // lab-profile one carrying it, measured afresh and never stored under the named config.
    std::optional<LabPlacementExperiment> lab_experiment;
    // `bc-serve calibrate`: the measured manifest asks the helper to calibrate the live policy (spec.handoff.placement.live_calibration).
    // False for every other start.
    bool auto_calibrate = false;
    vram::Hardware helper_vram;             // OS counter/readiness seam, never an admission override
};

/* Resolve a native config then publish its measured manifest (`native_admission` is required). On a cache miss bring
 * helpers up sequentially against the unmeasured manifest and measure with --plan-memory, recording helper RSS; if the
 * writer asks for another derived host pool, measure again with it (bounded). A stored plan for the same inputs is
 * reused or carried instead. */
EngineStart replay_stored_manifest(const EnginePlanInputs& given, const std::filesystem::path& run_dir,
                                   const Hooks& hooks);

EngineStart plan_engine_only(const EnginePlanInputs& given, const std::filesystem::path& run_dir,
                             const Hooks& hooks);

} // namespace bc::serving::session

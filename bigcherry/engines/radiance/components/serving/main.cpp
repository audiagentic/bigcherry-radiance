#include "front.h"
#include "serving.h"
#include "data_files.h"
#include "config_init.h"

#include "serving_codec.h"
#include "live_policy.h"
#include "live_policy_ingest.h"
#include "live_policy_migrate.h"
#include "records_migrate.h"
#include "manifest_power.h"
#include "lab_experiment.h"
#include "manifest_writer.h"
#include "owner_map.h"
#include "plan_cache.h"
#include "power_qualification.h"
#include "power_io.h"
#include "power_profile_file.h"
#include "rank_demand.h"
#include "sha256.h"
#include "config_loader.h"
#include "release_runtime.h"
#include "runtime_guards.h"
#include "sdk_check.h"
#include "session.h"
#include "effective.h"
#include "yaml_reader.h"
#include "v2/manifest.h"
#include "v2/p1_producer.h"
#include "v2/s8_rules.h"
#include <thread>
#include <algorithm>
#include <charconv>
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <limits>
#include <cstdlib>
#include <ctime>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using bc::serving::Json;
using bc::serving::Options;
namespace fs = std::filesystem;

// A release carries no layout (RSC52): the host names the folders.
constexpr const char* kNoLayouts = "no layouts folder: set BIGCHERRY_CONFIGS or pass --configs";
// Why NAME.yaml was not found: no folder named at all, or the folders that were searched.
std::string no_layout(const std::string& name, const std::vector<fs::path>& given) {
    std::string searched;
    for (const fs::path& dir : given) searched += (searched.empty() ? "" : ":") + dir.string();
    if (given.empty())
        if (const char* env = std::getenv("BIGCHERRY_CONFIGS")) searched = env;
    if (searched.empty()) return std::string(kNoLayouts);
    return "no " + name + ".yaml in " + searched;
}

void usage() {
    std::cout
        << "bc-serve\n"
           "  --detect [--json] [--sys-root DIR]\n"
           "  init [MODEL] --work-root DIR [--model-root DIR] [--configs DIR] [--name NAME] [--list]\n"
           "                     write an editable config for this host's cards from the layouts folder's configs\n"
           "  --schema\n"
           "  explain CONFIG [--json] [--configs DIR] [--model-root DIR]\n"
           "  --configs DIR       directories of NAME.yaml configs (repeatable; default BIGCHERRY_CONFIGS; a release\n"
           "                     carries none): a config is one native Radiance YAML with an x-bigcherry\n"
           "                     section; its name selects as layout.name\n"
           "  --model-root DIR    the directory a config's relative model path is under (none by default)\n"
           "  --calibration FILE  calibration cache over seeds, including RHP16 per-plan measurement records\n"
           "                      (default for serve/start/quality/explain: live-policy-calibration.toml in --work-root, if present)\n"
           "  records-rekey [--dry-run] CONFIG --work-root DIR --model-root DIR [explain's options]   (once per config, before its model\n"
           "      is moved: key its stored plan by the container, not path and mtime)\n"
           "  records-migrate --root DIR [--root DIR ...] [--apply]   (convert stored manifests written in an older form; dry run unless --apply)\n"
           "  calibration-migrate --store FILE [--model-root DIR] [--layouts-from DIR] [--dry-run]   (convert a store to the one row form; backs up first)\n"
           "No process is started by these commands.\n"
           "\n"
           "Serving sessions (RSC02; engine-only configs for now):\n"
           "  front --run-dir DIR --work-root DIR --model-root DIR [--configs DIR] [--host IPv4] [--port PORT]\n"
           "        [--api-key-env NAME] [--default KEY=CONFIG] [--hold PREFIX] [--allow-power-apply]\n"
           "        [--swap-wait DURATION] [--idle-stop DURATION]   (s, m, h; default listener 127.0.0.1:8080)\n"
           "        [--keep-cache ram|disk|off] [--keep-cache-overflow drop|disk] (defaults ram and drop)\n"
           "  serve CONFIG --run-dir DIR [--configs DIR] [--model-root DIR]\n"
           "         [--engine-binary PATH] [--allow-power-apply]\n"
           "         [--keep-cache-dir DIR]   keep the RAM cache in DIR over a stop and load it at the next start\n"
           "                     save the newest resumable prefixes that fit at shutdown\n"
           "         [--keep-cache-disk-dir DIR]   use disk alone or for overflow with --keep-cache-dir\n"
           "         [--lab-experiment FILE]  lab run, foreground serve only: apply FILE's forced placement schedule (as\n"
           "                     for quality) while serving, on a lab-profile plan measured afresh and never stored, with\n"
           "                     no power apply; at stop every step must have committed or the exit is nonzero. Or FILE holds only\n"
           "                     diagnostics.lanes.trace_level=N: the helper log traces every Nth request (ENG05)\n"
           "         [--native-config YAML --model-root DIR]  select native YAML for a v3 named start\n"
           "  calibrate CONFIG --run-dir DIR --calibration-store FILE [the serve options]\n"
           "                     lab, foreground: a serve whose helper calibrates the live placement policy and whose owner\n"
           "                     stores the settled record in FILE (an existing, empty-or-store ordinary file; no other store is\n"
           "                     read or written, and --calibration is not taken). Stop it with `stop` once the owner log says\n"
           "                     the record was stored\n"
           "         [--step-phase-trace]  per-rank HIP event trace (radiance-diag only); changes timing\n"
           "         [--dispatch-stamps N] card 0 start and end of every dispatch of one pass in N, into\n"
           "                     RUN/dispatch-stamps.csv; changes timing\n"
           "         pre-measure strict-v2 power admission, optional hardware write only with a profile that "
           "applies or the explicit\n"
           "         opt-in; own one session in the foreground: measured manifest (a named start "
           "reuses the last measured one of its config from the --work-root store, else measures), engine from it, /health, start canary, then serve until `stop`, a "
           "signal or a\n"
           "         child's exit; every child stopped and verified gone before it returns. Select the config "
           "with\n"
           "         positional CONFIG selects the RSC12 named config. Exit 0 stopped, "
           "96 canary, 97 plan, 98 busy\n"
           "         v3 reads NAME.yaml from --configs DIR, else BIGCHERRY_CONFIGS; --native-config YAML names another file.\n"
           "  --work-root DIR     the platform's work root: holds the named-config store, so a start reuses the\n"
           "                     last measured plan of its config; without it every start measures\n"
           "  explain CONFIG --native-config YAML --model-root DIR [--engine-binary PATH]\n"
           "         v3: also inspect and reconcile that YAML as a start does, offline (no engine or helper child, no GPU)\n"
           "  start  CONFIG (serve's options)   serve detached; returns once running (0) or failed (1)\n"
           "  quality CONFIG --native-config YAML --model-root DIR --run-dir DIR\n"
           "                 --kld-ref DIR --kld-out FILE [--lab-experiment FILE]   run a finite native KL score;\n"
           "                 the run writes owner-map.json (the helpers' initial experts) to its run dir; with\n"
           "                 --lab-experiment, FILE is a forced placement schedule (a JSON object holding\n"
           "                 `placement`, see docs/reference/engines/radiance/SERVING_MANIFEST.md) applied by helper0 during\n"
           "                 the score on a lab-profile plan measured afresh; the score fails unless every step committed\n"
            "  quality CONFIG --native-config YAML --model-root DIR --run-dir DIR\n"
            "                 --kld-record DIR --kld-corpus FILE   record a KL reference (DIR existing and empty)\n"
           "  power-recover --run-dir DIR --work-root DIR --run-id ID --processes-exited\n"
           "         Recover an unresolved native power journal with the cards idle.\n"
           "  stop   --run-dir DIR       ask the owner to stop; 0 once every child has exited\n"
           "  status --run-dir DIR [--json]   the owner's record: state, config, port, manifest, processes\n";
}

// This is host-local owner fencing, not a manifest/engine setting.
// Power journals, receipts and the owner lock live in one work root per host: BC_WORK_ROOT when the host sets it, else
// the one given.
fs::path shared_power_root(const fs::path& work_root) {
    const char* configured = std::getenv("BC_WORK_ROOT");
    const fs::path root = configured && *configured ? fs::path(configured) : fs::absolute(work_root);
    if (!root.is_absolute() || !fs::is_directory(root))
        throw std::runtime_error("BC_WORK_ROOT must be an existing absolute directory");
    return fs::canonical(root);
}

// Explicit native recovery; no fresh plan or alternate writer.
// No process but this one has the cards open. A missing or unreadable process list does not establish it.
bool cards_idle() {
    std::error_code ec;
    for (fs::directory_iterator it("/sys/class/kfd/kfd/proc", ec), end; !ec && it != end; it.increment(ec))
        if (it->path().filename() != std::to_string(::getpid()))
            return false;
    return !ec;
}

int power_recover_command(int argc, char** argv) {
    namespace ss = bc::serving::session;
    namespace power = bc::serving::power;
    fs::path run_dir, work_root;
    std::string run_id;
    bool confirmed = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&]() {
            if (++i >= argc) throw std::runtime_error(arg + " requires a value");
            return std::string(argv[i]);
        };
        if (arg == "--help" || arg == "-h") { usage(); return 0; }
        if (arg == "--run-dir" && run_dir.empty()) run_dir = need();
        else if (arg == "--work-root" && work_root.empty()) work_root = need();
        else if (arg == "--run-id" && run_id.empty()) run_id = need();
        else if (arg == "--processes-exited" && !confirmed) confirmed = true;
        else throw std::runtime_error("power-recover: unexpected or duplicate option " + arg);
    }
    if (run_dir.empty() || work_root.empty() || !confirmed ||
        run_id.empty() || run_id.size() > 128 ||
        run_id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
        throw std::runtime_error("power-recover requires --run-dir DIR --work-root DIR --run-id ID --processes-exited");
    const auto idle = cards_idle;
    const auto exited = [&] {
        const auto record = ss::read_record(run_dir);
        if (!record || !record->is_object() || record->value("schema_version", 0) != 1)
            return false;
        const auto owner = record->at("owner_pid").get<int64_t>();
        if (owner <= 1 || owner > std::numeric_limits<pid_t>::max())
            return false;
        // Even a reused owner PID refuses; no signals are sent.
        if (::kill(static_cast<pid_t>(owner), 0) == 0 || errno != ESRCH)
            return false;
        const auto& processes = record->at("processes");
        if (!processes.is_array()) return false;
        for (const auto& child : processes) {
            if (!child.is_object() || !child.contains("start_time") ||
                !child.at("start_time").is_number_unsigned() ||
                !child.contains("pid") || !child.contains("pgid"))
                return false;
            const auto pid = child.at("pid").get<int64_t>();
            const auto pgid = child.at("pgid").get<int64_t>();
            if (pid <= 1 || pid > std::numeric_limits<pid_t>::max() || pgid != pid)
                return false;
        }
        return ss::alive_recorded(*record).empty() && idle();
    };
    const auto shared = shared_power_root(work_root);
    if (fs::canonical(work_root) != shared)
        throw std::runtime_error("power-recover: --work-root must be BC_WORK_ROOT");
    const auto lock = bc::serving::power::detail::lock_power_owner(shared);
    power::LinuxHardware hardware("/");
    const auto root = fs::canonical(work_root) / "power";
    power::DiskRecords records(root / "journals", root / "receipts");
    const auto target = records.journal_path(run_id);
    const auto check_pending = [&](power::DiskRecords& owner) {
        const auto pending = owner.unresolved_journals();
        if (!pending) throw std::runtime_error(pending.error().message);
        for (const auto& path : pending.value())
            if (path != target)
                throw std::runtime_error("another unresolved power journal blocks recovery: " + path.string());
    };
    check_pending(records);
    // Re-check the owner lock and KFD idleness at every recovery write.
    const auto error = power::recover(target, hardware, records,
                                      [&] { return static_cast<bool>(lock) && idle(); }, exited);
    if (error) {
        std::cerr << "power-recover refused or failed: " << error->path << ": " << error->message << '\n';
        return 1;
    }
    std::cout << "power-recover: exact restoration verified; journal and receipt reconciled\n";
    return 0;
}

// The one default calibration store: the work root's. --calibration is the override; there is no search list.
void default_calibration_store(bc::serving::Options& opts, const std::filesystem::path& work_root) {
    if (!work_root.empty())
        opts.helper_memory = std::filesystem::absolute(work_root) / "cache" / "helper-memory.json";
    if (!opts.calibration_cache.empty()) return;
    const auto found = bc::serving::work_root_calibration_store(work_root);
    opts.calibration_cache = found.path;
    opts.calibration_refusal = found.refusal;
    if (!found.refusal.empty())
        std::cerr << "bc-serve: WARNING " << found.refusal << "; serving without live policy\n";
}

// RSC02: serve | start | stop | status
int session_command(const std::string& cmd, int argc, char** argv) {
    namespace ss = bc::serving::session;
    Options opts;
    fs::path run_dir, engine_binary, native_config, work_root, lab_experiment_file, keep_cache_dir, keep_cache_disk_dir;
    std::string config_name;
    std::optional<ss::QualityScore> quality;
    if (cmd == "quality") quality.emplace();
    bool record_requested = false;
    fs::path calibration_records;
    fs::path calibration_store;   // `calibrate` only: the store the run reads and writes its record to
    bool allow_power_apply = false;
    bool strict_production_features = false;
    bool step_phase_trace = false;
    uint32_t dispatch_stamps = 0;
    bool json = false;
    std::vector<std::string> passed; // the options as given, for `start` to hand to its detached `serve`
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&]() {
            if (i + 1 >= argc)
                throw std::runtime_error(arg + " requires a value");
            passed.push_back(arg);
            passed.push_back(argv[i + 1]);
            return std::string(argv[++i]);
        };
        const bool session_cmd = cmd == "serve" || cmd == "start" || cmd == "calibrate" || quality.has_value();
        if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        } else if (arg == "--run-dir") {
            run_dir = need();
        } else if (arg == "--json" && cmd == "status") {
            json = true;
        } else if (!session_cmd) {
            std::string message = cmd;
            message += ": unknown option ";
            message += arg;
            message += " (--run-dir";
            message += cmd == "status" ? ", --json)" : ")";
            throw std::runtime_error(message);
        } else if (arg == "--sys-root") {
            opts.sys_root = need();
        } else if (arg == "--configs") {
            opts.configs.emplace_back(need());
        } else if (arg == "--model-root") {
            opts.model_root = need();
        } else if (arg == "--calibration") {
            opts.calibration_cache = need();
        } else if (arg == "--calibration-store" && cmd == "calibrate") {
            calibration_store = need();
        } else if (arg == "--calibration-records") {
            calibration_records = need();
        } else if (arg == "--native-config") {
            native_config = need();
        } else if (arg == "--kld-ref" && quality && quality->reference.empty()) {
            quality->reference = need();
        } else if (arg == "--kld-out" && quality && quality->output.empty()) {
            quality->output = need();
        } else if (arg == "--keep-cache-dir" && (cmd == "serve" || cmd == "start") && keep_cache_dir.empty()) {
            keep_cache_dir = need();
        } else if (arg == "--keep-cache-disk-dir" && (cmd == "serve" || cmd == "start") && keep_cache_disk_dir.empty()) {
            keep_cache_disk_dir = need();
        } else if (arg == "--lab-experiment" && (quality || cmd == "serve") && lab_experiment_file.empty()) {
            lab_experiment_file = need();
        } else if (arg == "--kld-record" && quality && quality->reference.empty()) {
            quality->reference = need();
            record_requested = true;
        } else if (arg == "--kld-corpus" && quality && quality->corpus.empty()) {
            quality->corpus = need();
        } else if (!arg.empty() && arg.front() != '-' && config_name.empty()) {
            config_name = arg;
            passed.push_back(arg);
        } else if (arg == "--engine-binary") {
            engine_binary = need();
        } else if (arg == "--work-root") {
            work_root = need();   // the platform's work root: where the named-config store lives
        } else if (arg == "--allow-power-apply") {
            allow_power_apply = true;
            passed.push_back(arg);
        } else if (arg == "--strict-production-features") {
            strict_production_features = true;
            passed.push_back(arg);
        } else if (arg == "--step-phase-trace") {
            if (step_phase_trace) throw std::runtime_error("--step-phase-trace given twice");
            step_phase_trace = true;
            passed.push_back(arg);
        } else if (arg == "--dispatch-stamps") {
            if (dispatch_stamps) throw std::runtime_error("--dispatch-stamps given twice");
            const std::string value = need();
            if (value.empty() || value.size() > 6 || value.find_first_not_of("0123456789") != std::string::npos ||
                !(dispatch_stamps = static_cast<uint32_t>(std::stoul(value))))
                throw std::runtime_error("--dispatch-stamps takes N from 1 to 999999");
            passed.push_back(arg);
            passed.push_back(value);
        } else {
            std::string message = cmd;
            message += ": unknown option ";
            message += arg;
            throw std::runtime_error(message);
        }
    }
    if (run_dir.empty())
        throw std::runtime_error(cmd +
                                 ": --run-dir DIR is required (the session's lock, socket, record, logs)");
    if (!lab_experiment_file.empty() && !quality && allow_power_apply)
        throw std::runtime_error("serve --lab-experiment is a stock-power lab run: it takes no --allow-power-apply");
    // Read and checked whole before any plan, so a bad schedule never costs a measurement.
    std::optional<bc::serving::LabPlacementExperiment> lab_experiment;
    if (!lab_experiment_file.empty())
        lab_experiment = bc::serving::read_lab_placement_experiment(lab_experiment_file);
    if (!config_name.empty())
        opts.decisions.emplace_back("layout.name", config_name);
    run_dir = fs::absolute(run_dir);
    // The engine identity is stored under the work root: a start of an unchanged runtime does not hash it again.
    if (!work_root.empty()) bc::serving::set_engine_identity_store(fs::absolute(work_root));
    if (!work_root.empty()) bc::serving::set_host_data_dir(fs::absolute(work_root));   // this host's data file overrides
    if (cmd == "calibrate") {
        // A calibration run records into the named store and into no other: it neither takes --calibration nor falls back to the work root's.
        if (calibration_store.empty() || !opts.calibration_cache.empty())
            throw std::runtime_error("calibrate: --calibration-store FILE is required (and --calibration is not taken)");
        if (!fs::is_regular_file(calibration_store))
            throw std::runtime_error("calibrate: --calibration-store " + calibration_store.string() +
                                     " must be an existing ordinary file (create it empty first)");
        bc::serving::seed_empty_calibration_store(calibration_store);   // a zero-byte file is the documented start; the reader needs its header
        opts.calibration_cache = fs::absolute(calibration_store);
    } else if (cmd != "stop" && cmd != "status") default_calibration_store(opts, work_root);
    if (cmd == "stop") {
        std::chrono::milliseconds wait = bc::serving::Timing{}.stop_total(0);
        if (const auto r = ss::read_record(run_dir); r && r->contains("stop_wait_s"))
            wait = std::chrono::seconds(r->at("stop_wait_s").get<int64_t>());
        auto reply = ss::control(run_dir, "stop", wait);
        // RSC66: an owner writing a large kept cache records it, and takes longer than the wait it stated at its start.
        while (!reply) {
            const auto r = ss::read_record(run_dir);
            if (!r || !ss::saving_cache(*r)) break;
            std::this_thread::sleep_for(std::chrono::seconds(1));
            reply = ss::control(run_dir, "stop", wait);
        }
        if (!reply) {
            // No owner: nothing is stopped by a recorded PID (it can be reused). A process of the last session
            // that is still the same process (PID and start time) means its owner died without stopping it: not
            // stopped.
            const auto r = ss::read_record(run_dir);
            const auto alive = r ? ss::alive_recorded(*r) : std::vector<Json>{};
            if (!alive.empty()) {
                std::cerr << "stop failed: no session owner answers in " << run_dir.string()
                          << ", and its last session ("
                          << r.value_or(Json::object()).value("state", std::string("?")) << ") left running:\n";
                for (const auto& p : alive)
                    std::cerr << "  " << p.value("role", std::string("?")) << " pid " << p.at("pid") << ", log "
                              << p.value("log", std::string()) << '\n';
                return 1;
            }
            std::cout << "no session owner answers in " << run_dir.string()
                      << (r ? " (last session: " + r->value("state", std::string("?")) +
                                  "; none of its processes is running)"
                            : std::string())
                      << '\n';
            return 0;
        }
        if (reply->contains("cache_save"))
            std::cerr << "bc-serve: cache " << reply->at("cache_save").get<std::string>() << '\n';
        if (reply->value("ok", false)) {
            std::cout << "stopped\n";
            return 0;
        }
        std::cerr << "stop failed (" << reply->value("state", std::string("?")) << "):\n";
        for (const auto& e : reply->value("errors", Json::array()))
            std::cerr << "  " << e.get<std::string>() << '\n';
        return 1;
    }
    if (cmd == "status") {
        const auto reply = ss::control(run_dir, "status", std::chrono::seconds(5));
        if (json) {
            std::cout << (reply ? *reply : Json({{"ok", false}, {"state", "no_owner"}})).dump(2) << '\n';
            return reply ? 0 : 3;
        }
        if (!reply) {
            const auto r = ss::read_record(run_dir);
            std::cout << "no session running in " << run_dir.string()
                      << (r ? " (last session: " + r->value("state", std::string("?")) + ")" : std::string())
                      << '\n';
            if (r)
                for (const auto& p : ss::alive_recorded(*r))
                    std::cout << "  WARNING: its " << p.value("role", std::string("?")) << " pid "
                              << p.at("pid") << " is still running without an owner\n";
            return 3;
        }
        std::cout << "state    " << reply->value("state", std::string()) << '\n'
                  << "owner    pid " << reply->value("owner_pid", 0) << ", since "
                  << reply->value("started_at", std::string()) << '\n';
        if (reply->contains("selection") && reply->at("selection").is_object()) {
            const Json& s = reply->at("selection");
            std::cout << "config   " << s.value("config", std::string()) << " ("
                      << s.value("source", std::string()) << ")\n"
                      << "model    " << s.value("model", std::string()) << '\n'
                      << "cards    " << s.value("engine_cards", Json::array()).dump() << '\n';
        }
        if (reply->contains("port"))
            std::cout << "port     " << reply->at("port") << '\n';
        if (reply->contains("manifest"))
            std::cout << "manifest " << reply->at("manifest").get<std::string>() << '\n';
        if (reply->contains("effective"))
            std::cout << bc::serving::effective::summary(reply->at("effective"));
        if (reply->contains("expert_placement"))
            std::cout << bc::serving::expert_placement_table(reply->at("expert_placement"));
        else if (reply->contains("expert_placement_error"))
            std::cout << "Expert placement unavailable: " << reply->at("expert_placement_error").get<std::string>() << '\n';
        if (reply->contains("calibration_record")) {
            const auto& selected = reply->at("calibration_record");
            std::cout << "calibration " << selected.at("status").get<std::string>();
            if (selected.value("status", std::string()) == "selected")
                std::cout << " " << selected.value("kind", std::string()) << " for "
                          << bc::serving::policy_identity_text(selected.at("identity"));
            else
                std::cout << " " << selected.value("reason_code", std::string())
                          << ": " << selected.value("reason_detail", std::string());
            std::cout << '\n';
        }
        for (const auto& p : reply->value("processes", Json::array()))
            if (!p.value("exited", false))
                std::cout << "process  " << p.value("role", std::string()) << " pid " << p.value("pid", 0)
                          << ", log " << p.value("log", std::string()) << '\n';
        return 0;
    }
    // A released executable must reverify its current tag + entire install
    // before any plan or child can run. A detached start's child verifies again.
    const fs::path self = fs::read_symlink("/proc/self/exe");
    if (const auto refusal = bc::serving::sdk_refusal(self, bc::serving::current_sdk_environment()))
        throw std::runtime_error(*refusal);
    const auto prefix = bc::serving::installed_prefix(self);
    if (prefix) {
        const auto sdk = bc::serving::recorded_sdk_root(self);
        if (!sdk)
            throw std::runtime_error("installed release refusal: SDK provenance is absent");
        bc::serving::verify_installed_prefix(self, *sdk);
        const fs::path home = *prefix / "radiance_home";
        const fs::path trusted_engine = *prefix / "bin/radiance";
        if (!engine_binary.empty()) {
            std::error_code error;
            const fs::path selected = fs::canonical(engine_binary, error);
            if (error || selected != fs::canonical(trusted_engine))
                throw std::runtime_error(
                    "installed release refusal: engine binary differs from verified prefix");
        }
        engine_binary = trusted_engine;
        opts.decisions.emplace_back("engine.radiance_home", home.string());
    }
    if (native_config.empty() &&
        !config_name.empty() && (cmd == "serve" || cmd == "start" || cmd == "calibrate")) {
        // A config is its YAML: NAME.yaml of --configs, else of BIGCHERRY_CONFIGS. A release carries none (RSC52).
        if (const fs::path found = bc::serving::config_yaml_for(config_name, opts.configs);
            !found.empty())
            native_config = found;
    }
    if (!native_config.empty()) {
        if (config_name.empty() || opts.model_root.empty())
            throw std::runtime_error("--native-config requires a named CONFIG and --model-root DIR");
        if (!fs::is_regular_file(native_config) || !fs::is_directory(opts.model_root))
            throw std::runtime_error("--native-config and --model-root must name an existing file and directory");
    } else if (cmd == "serve" || cmd == "start" || cmd == "calibrate") {
        throw std::runtime_error(no_layout(config_name, opts.configs));
    }
    if (quality && step_phase_trace)
        throw std::runtime_error("--step-phase-trace is a serving-only diagnostic");
    if (quality && dispatch_stamps)
        throw std::runtime_error("--dispatch-stamps is a serving-only diagnostic");
    if (quality) {
        const bool scoring = !quality->output.empty();
        if (native_config.empty() || quality->reference.empty() || scoring == record_requested ||
            (record_requested && quality->corpus.empty()) || (!record_requested && !quality->corpus.empty()))
            throw std::runtime_error("quality requires named native YAML and either --kld-ref DIR --kld-out FILE "
                                     "(score) or --kld-record DIR --kld-corpus FILE (record)");
        quality->reference = fs::canonical(quality->reference);
        if (scoring) quality->output = fs::absolute(quality->output);
        if (record_requested) quality->corpus = fs::canonical(quality->corpus);
    }
    // A store from before the identity form is not read: say so once, with the command, and serve.
    if (!opts.calibration_cache.empty())
        if (const auto old = bc::serving::read_live_policy_rows(opts.calibration_cache, Json()).old_form_rows)
            std::cerr << "bc-serve: WARNING calibration store " << opts.calibration_cache.string() << " holds " << old
                      << " row(s) in an old form; they are not used and live policy starts uncalibrated. Run: "
                      << bc::serving::live_policy_migrate_command(opts.calibration_cache, opts.model_root,
                             native_config.parent_path())
                      << std::endl;
    if (cmd == "start") {
        std::vector<std::string> child = {self.string(), "serve"};
        child.insert(child.end(), passed.begin(), passed.end());
        // --run-dir as an absolute path: the detached owner does not share this shell's directory assumptions
        for (size_t i = 0; i + 1 < child.size(); ++i)
            if (child[i] == "--run-dir")
                child[i + 1] = run_dir.string();
        return ss::start_detached(child, run_dir, bc::serving::Timing{}.health_timeout);
    }
    ss::EnginePlanInputs inputs;
    inputs.options = opts;
    inputs.named_config = config_name;
    inputs.work_root = work_root;
    inputs.quality_score = quality.has_value();
    inputs.auto_calibrate = cmd == "calibrate";
    inputs.step_phase_trace = step_phase_trace;
    const bool lab_serve = lab_experiment.has_value() && !quality;
    inputs.lab_experiment = std::move(lab_experiment);
    inputs.calibration_records_file = std::move(calibration_records);

    inputs.self = self;
    inputs.engine_binary = engine_binary;
    if (!native_config.empty())
        inputs.native_admission = ss::NativeAdmissionRequest{native_config, opts.model_root, {}};
    // Hardware and durable records live through the entire foreground owner.
    // A real write needs a profile that applies (or the opt-in), settings inside the probed ranges and the work root's
    // owner lock. Without a work root (tests, one-off runs) the power records stay in the run directory.
    bc::serving::power::LinuxHardware hardware(opts.sys_root);
    const fs::path power_dir = work_root.empty() ? run_dir : fs::absolute(work_root) / "power";
    const fs::path receipts_dir = work_root.empty() ? run_dir / "power-receipts" : power_dir / "receipts";
    bc::serving::power::DiskRecords records(work_root.empty() ? run_dir / "power-journals" : power_dir / "journals",
                                            receipts_dir);
    inputs.power.apply = allow_power_apply;
    inputs.power.evidence.probe = [&hardware](const std::string& bdf) {
        const auto pci = bc::serving::power::PciAddress::parse(bdf);
        if (!pci) return bc::serving::v2::S10DeviceProbe{};
        const auto card = hardware.inspect(pci.value());
        return card ? bc::serving::power::probe_of(card.value()) : bc::serving::v2::S10DeviceProbe{};
    };
    bc::serving::power::LinuxSensor sensor(opts.sys_root / "sys");
    // A refused stored measurement runs this start once more, so the session is made, not just built: each attempt has
    // its own power transaction and lock. Quality and lab runs reuse nothing.
    const bool retryable = !quality && !lab_serve;
    const auto make_session = [&]() -> ss::Session {
    // Keep the fence until the native session owner and its transaction exit.
    auto power_lock = std::make_shared<bc::serving::power::detail::FileDescriptor>();
    auto power = std::make_shared<ss::ManifestPower>(
        hardware, records, sensor, [power_lock] { return static_cast<bool>(*power_lock); }, config_name);
    ss::Session session;
    session.power_hook.begin_manifest = [power, work_root, power_lock, &hardware, &records](const fs::path&, const bc::serving::v2::Manifest& plan, bc::serving::v2::PlanUse use) -> bc::serving::v2::Status {
        if (plan.spec.plan.power.mode == bc::serving::v2::PowerMode::kApply) {
            try {
                if (work_root.empty())
                    throw std::runtime_error("applying power settings requires --work-root");
                const auto root = shared_power_root(work_root);
                if (!fs::equivalent(root, work_root))
                    throw std::runtime_error("applying power settings requires --work-root matching BC_WORK_ROOT");
                if (*power_lock)
                    throw std::runtime_error("duplicate native power admission");
                *power_lock = bc::serving::power::detail::lock_power_owner(root);
                if (const auto failed = bc::serving::power::take_over(
                        hardware, records, [&] { return static_cast<bool>(*power_lock) && cards_idle(); }))
                    std::cerr << "bc-serve: leftover power settings not restored: " << failed->message << '\n';
            } catch (const std::exception& e) {
                return bc::serving::v2::make_error(bc::serving::v2::ConfigErrorCode::admission_refused,
                                                   "session.power", e.what());
            }
        }
        return power->begin(plan, use);
    };
    session.power_hook.verify_serving = [power](const fs::path& path) { return power->verify_serving(path); };
    session.power_hook.gfxoff_window = [power](bool idle) {
        return power->capture(idle ? bc::serving::power::WindowPhase::engine_loaded_idle
                                   : bc::serving::power::WindowPhase::no_process);
    };
    session.power_hook.verified_exit = [power] { power->children_verified(); };
    session.power_hook.restore = [power] { return power->finish(); };
    auto guards = std::make_shared<ss::RuntimeGuards>();
    const ss::Canary canary = session.canary;
    session.runtime_guard = [guards, canary](const ss::EngineStart& plan,
                                                      const fs::path& engine_log) -> bc::serving::v2::Status {
        ss::RuntimeGuards::Retry retry = [port = plan.port, canary, timeout = plan.canary_timeout]() -> bc::serving::v2::Status {
            if (const auto why = ss::canary(port, canary.prompt, canary.expect, timeout))
                return bc::serving::v2::make_error(bc::serving::v2::ConfigErrorCode::admission_refused,
                                                   "session.runtime.mtp.retry", *why);
            return std::nullopt;
        };
        return guards->startup(plan, engine_log, retry);
    };
    session.runtime_watch = [guards] { return guards->poll(); };
    session.run_dir = run_dir;
    if ((!keep_cache_dir.empty() || !keep_cache_disk_dir.empty()) && !lab_serve) {
        const std::string name = config_name.empty() ? native_config.stem().string() : fs::path(config_name).filename().string();
        if (!keep_cache_dir.empty())
            session.keep_cache_file = fs::absolute(keep_cache_dir) / (name + ".kv");
        if (!keep_cache_disk_dir.empty())
            session.keep_cache_disk_file = fs::absolute(keep_cache_disk_dir) / (name + ".kv");
    }
    session.card_sys_root = opts.sys_root;
    session.quality = std::move(quality);
    session.lab_run = lab_serve;
    if (cmd == "calibrate") session.calibration_ingest_store = opts.calibration_cache;
    session.publish_feature_states = true;
    if (!work_root.empty() && !lab_serve && !session.quality && (cmd == "serve" || cmd == "start"))
        session.effective_store_root = fs::absolute(work_root);
    session.strict_production_features = strict_production_features;
    session.step_phase_trace = step_phase_trace;
    session.dispatch_stamps = dispatch_stamps;
    session.plan = [inputs](const fs::path& rd, const ss::Hooks& given) {
        ss::Hooks hooks = given;
        if (!inputs.work_root.empty()) {
            hooks.power_profiles_file = fs::absolute(inputs.work_root) / "power-profiles.yaml";
            hooks.power_profiles_writable = true;
        }
        return ss::plan_engine_only(inputs, rd, hooks);
    };
    if (retryable)
        session.may_measure_again = [] { return true; };
    return session;
    };
    return ss::serve_measuring_again(make_session);
}

void explain(const bc::serving::Resolved& result) {
    std::cout << "layout: " << result.typed.layout.name << '\n';
    std::cout << "engine cards: " << result.typed.layout.engine_cards.size() << '\n';
    std::cout << "helpers: " << result.typed.layout.helper_cards.size() << '\n';
    std::cout << "manifest sha256: " << result.hash << '\n';
    for (auto it = result.provenance.begin(); it != result.provenance.end(); ++it) {
        auto key = it.key();
        const auto& meta = it.value();
        std::string group = key;
        auto dot = key.find('.');
        Json val = dot == std::string::npos ? result.values.at(key)
                                            : result.values.at(key.substr(0, dot)).at(key.substr(dot + 1));
        std::cout << key << " = " << val.dump() << "  [" << meta.at("origin").get<std::string>() << ", "
                  << meta.at("lifecycle").get<std::string>() << "] " << meta.at("source").get<std::string>()
                  << '\n';
    }
}

// RSC12 step 3: inspect the *same* detected facts, native config loader and
// resolver used by the session owner, without planning, starting children or
// loading Python layouts. A named config is a positional identity, not an
// alternative spelling of layout.name in a second CLI settings language.
int explain_command(int argc, char** argv) {
    Options opts;
    std::string name;
    bool json = false;
    fs::path native_config, engine_binary, work_root;
    // records-rekey reads a config exactly as explain does, then converts its stored plan.
    const bool rekey = std::string(argv[1]) == "records-rekey";
    bool dry_run = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&]() {
            if (i + 1 >= argc)
                throw std::runtime_error("explain: " + arg + " requires a value");
            return std::string(argv[++i]);
        };
        if (arg == "--help" || arg == "-h") {
            usage();
            return 0;
        } else if (arg == "--json") {
            json = true;
        } else if (arg == "--dry-run" && rekey) {
            dry_run = true;
        } else if (arg == "--configs") {
            opts.configs.emplace_back(need());
        } else if (arg == "--model-root") {
            opts.model_root = need();
        } else if (arg == "--native-config") {
            native_config = need();
        } else if (arg == "--engine-binary") {
            engine_binary = need();
        } else if (arg == "--work-root") {
            work_root = need();
        } else if (arg == "--calibration") {
            opts.calibration_cache = need();
        } else if (arg == "--sys-root") {
            opts.sys_root = need();
        } else if (!arg.empty() && arg.front() != '-') {
            if (!name.empty())
                throw std::runtime_error("explain: exactly one named CONFIG is required");
            name = arg;
        } else {
            throw std::runtime_error("explain: unknown option " + arg);
        }
    }
    if (name.empty())
        throw std::runtime_error("explain: a named CONFIG is required");
    opts.decisions.emplace_back("layout.name", name);
    namespace ss = bc::serving::session;
    const fs::path self = fs::read_symlink("/proc/self/exe");
    if (!work_root.empty()) bc::serving::set_engine_identity_store(fs::absolute(work_root));
    if (!work_root.empty()) bc::serving::set_host_data_dir(fs::absolute(work_root));   // this host's data file overrides
    default_calibration_store(opts, work_root);
    if (const auto prefix = bc::serving::installed_prefix(self)) {
        // An installed bundle binds its own runtime home and engine, as a start does.
        if (!engine_binary.empty() && fs::canonical(engine_binary) != fs::canonical(*prefix / "bin/radiance"))
            throw std::runtime_error("installed release refusal: engine binary differs from verified prefix");
        engine_binary = *prefix / "bin/radiance";
        opts.decisions.emplace_back("engine.radiance_home", (*prefix / "radiance_home").string());
    }
    if (rekey) {
        if (native_config.empty())
            native_config = bc::serving::config_yaml_for(name, opts.configs);
        if (native_config.empty() || work_root.empty())
            throw std::runtime_error("records-rekey: needs the config's YAML, --model-root and --work-root");
    }
    if (!native_config.empty() &&
        (opts.model_root.empty() || !fs::is_regular_file(native_config) || !fs::is_directory(opts.model_root)))
        throw std::runtime_error("explain: --native-config and --model-root must name an existing file and directory");
    // explain reads the work root's power profiles and writes nothing.
    ss::Hooks reading;
    if (!work_root.empty())
        reading.power_profiles_file = fs::absolute(work_root) / "power-profiles.yaml";
    // The config is its native YAML: read it, device-free, through the engine's parser before resolving.
    try {
        ss::attach_inspected_config(opts, name, native_config, self, engine_binary, reading);
    } catch (const ss::PlanFailed& error) {
        throw std::runtime_error(std::string("explain: ") + error.what());
    }
    const std::string cache_note = work_root.empty()
        ? "named-config store: off (no --work-root); every start measures"
        : "named-config store: " + work_root.string();
    // A start puts live heat in its run directory; explain has none, so it shows that default under a stand-in one.
    Options described = opts;
    if (described.run_dir.empty())
        described.run_dir = "run-dir";
    const auto resolved = bc::serving::resolve(described, bc::serving::detect(opts.sys_root));
    const bool explicit_native = !native_config.empty();
    Json placement = Json::array();
    std::string placement_error;
    if (explicit_native || !resolved.manifest.at("process_helpers").empty()) {
        ss::EnginePlanInputs preflight;
        preflight.options = opts;
        preflight.named_config = name;
        preflight.self = self;
        preflight.engine_binary = engine_binary;
        const fs::path yaml = explicit_native ? native_config : fs::path(opts.inspected->yaml_path);
        preflight.native_admission = ss::NativeAdmissionRequest{yaml, opts.model_root, {}};
        preflight.native_preflight = true;
        preflight.work_root = work_root;
        if (rekey) preflight.rekey_dry_run = dry_run;
        try {
            // The planner's scratch directory is removed at the end of inspection.
            char scratch[] = "/tmp/bc-explain-XXXXXX";
            if (!::mkdtemp(scratch))
                throw std::runtime_error("explain: cannot create a scratch directory");
            struct Cleanup {
                fs::path path;
                ~Cleanup() { std::error_code ignored; fs::remove_all(path, ignored); }
            } cleanup{scratch};
            const ss::EngineStart plan = ss::plan_engine_only(preflight, scratch, reading);
            const Json& report = plan.native_preflight_receipt;
            if (rekey) {
                std::cout << name << ": " << plan.rekey_outcome << '\n';
                return 0;
            }
            placement = plan.summary.value("expert_placement", Json::array());
            placement_error = plan.summary.value("expert_placement_error", std::string{});
            if (explicit_native && json) {
                Json output = {{"result", "pass"}, {"config", name}, {"values", plan.native_preflight_values},
                               {"parsed_scheduler", report.at("engine").at("scheduler")},
                               {"model_identity_cache", cache_note}};
                for (const char* key : {"expert_placement", "expert_placement_error"})
                    if (plan.summary.contains(key)) output[key] = plan.summary.at(key);
                std::cout << output.dump(2) << '\n';
                return 0;
            }
            if (explicit_native) {
                std::cout << "native admission preflight: PASS\n  " << cache_note << "\n  config " << name << "\n  yaml " << native_config.string()
                          << "\n  snapshot " << report.at("snapshot").at("sha256").get<std::string>() << "\n  model "
                          << report.at("engine").at("model").get<std::string>() << "\n  tp "
                          << report.at("engine").at("tp").get<int>() << ", cards " << report.at("engine").at("cards").dump()
                          << ", port " << plan.port << "\n  parsed scheduler " << report.at("engine").at("scheduler").dump() << '\n';
                if (placement_error.empty())
                    std::cout << bc::serving::expert_placement_table(placement);
                else
                    std::cout << "Expert placement unavailable: " << placement_error << '\n';
                return 0;
            }
        } catch (const ss::PlanFailed& error) {
            if (explicit_native) {
                std::cout << "native admission preflight: REFUSED\n  config " << name << "\n  " << error.what() << '\n';
                return 1;
            }
            placement_error = error.what();
        } catch (const std::exception& error) {
            if (explicit_native) throw;
            placement_error = error.what();
        }
    }
    if (json) {
        Json output = {{"config", name},
                       {"values", resolved.values},
                       {"provenance", resolved.provenance},
                       {"hash", resolved.hash},
                       {"manifest", resolved.manifest},
                       {"model_identity_cache", cache_note}};
        if (placement_error.empty()) output["expert_placement"] = placement;
        else output["expert_placement_error"] = placement_error;
        std::cout << output.dump(2) << '\n';
    } else {
        explain(resolved);
        std::cout << cache_note << '\n';
        if (placement_error.empty()) std::cout << bc::serving::expert_placement_table(placement);
        else std::cout << "Expert placement unavailable: " << placement_error << '\n';
    }
    return 0;
}

} // namespace

// `bc-serve init [MODEL] --work-root DIR [--model-root DIR] [--configs DIR] [--name NAME] [--list] [--sys-root DIR]`:
// write an editable config for this host's cards from the layouts folder's configs (RSC24 gate B).
int init_command(int argc, char** argv) {
    namespace ci = bc::serving::config_init;
    std::string model, name;
    fs::path work_root, model_root, sys_root = "/";
    std::vector<fs::path> configs;
    bool list = false;
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need = [&]() {
            if (++i >= argc) throw std::runtime_error("init: " + arg + " requires a value");
            return std::string(argv[i]);
        };
        if (arg == "--help" || arg == "-h") { usage(); return 0; }
        else if (arg == "--work-root") work_root = need();
        else if (arg == "--model-root") model_root = need();
        else if (arg == "--configs") configs.emplace_back(need());
        else if (arg == "--name") name = need();
        else if (arg == "--sys-root") sys_root = need();
        else if (arg == "--list") list = true;
        else if (!arg.empty() && arg.front() != '-' && model.empty()) model = arg;
        else throw std::runtime_error("init: unknown or repeated option " + arg);
    }
    if (configs.empty())
        if (const char* env = std::getenv("BIGCHERRY_CONFIGS"))
            for (std::stringstream parts(env); parts.good();) {
                std::string part;
                std::getline(parts, part, ':');
                if (!part.empty()) configs.emplace_back(part);
            }
    if (configs.empty()) throw std::runtime_error("init: " + std::string(kNoLayouts));
    const auto cards = ci::cards_by_arch(bc::serving::detect(sys_root));
    auto found = ci::candidates(configs, model, cards);
    // A model file missing under --model-root takes a config out of the choice (it is still listed, with the reason).
    if (!model_root.empty())
        for (auto& c : found)
            if (c.fits) {
                const std::string rel = c.doc.at("models").begin().value().value("model", "");
                std::error_code error;
                if (!rel.empty() && !fs::exists(model_root / rel, error)) {
                    c.fits = false;
                    c.why_not = "model file not found: " + (model_root / rel).string();
                }
            }
    fs::path radiance_home;   // stays empty for a build that is no installed release
    std::error_code self_error;
    if (const auto self = fs::read_symlink("/proc/self/exe", self_error); !self_error)
        if (const auto prefix = bc::serving::installed_prefix(self)) radiance_home = *prefix / "radiance_home";
    ci::check_releases(found, radiance_home);
    std::string detected;
    for (const auto& [arch, n] : cards) detected += (detected.empty() ? "" : ", ") + std::to_string(n) + " " + arch;
    std::cout << "init: cards on this host: " << (detected.empty() ? "none" : detected) << '\n';
    if (list || found.empty() || !found.front().fits) {
        for (const auto& c : found)
            std::cout << (c.fits ? "  fits     " : "  no       ") << c.name
                      << (c.fits ? " (" + std::to_string(c.cards) + " cards, context " +
                                       (c.max_model_len ? std::to_string(c.max_model_len) : "the model's own") + ")"
                                 : ": " + c.why_not) << '\n';
        if (found.empty())
            throw std::runtime_error("init: no shipped config matches '" + model + "'");
        if (!found.front().fits)
            throw std::runtime_error("init: no shipped config for '" + model + "' fits this host's cards (listed above)");
        if (list) return 0;
    }
    if (work_root.empty()) throw std::runtime_error("init requires --work-root DIR");
    const auto& chosen = found.front();
    const std::string out_name = name.empty() ? chosen.name : name;
    const fs::path out = ci::output_path(work_root, out_name);
    fs::create_directories(out.parent_path());
    {
        std::ofstream file(out, std::ios::binary);
        file << ci::written_text(chosen, cards);
        if (!file) throw std::runtime_error("init: cannot write " + out.string());
    }
    if (!chosen.release_note.empty()) std::cout << "init: " << chosen.release_note << '\n';
    std::cout << "init: wrote " << out.string() << " from " << chosen.name << " (" << chosen.cards << " cards)\n"
              << "init: start it with: bc-serve start " << out_name << " --configs " << out.parent_path().string()
              << " --work-root " << fs::absolute(work_root).string()
              << (model_root.empty() ? std::string(" --model-root DIR") : " --model-root " + model_root.string()) << '\n';
    return 0;
}

int main(int argc, char** argv) {
    try {
        // An installed release carries its data files (card types, ...) under data/.
        std::error_code self_error;
        if (const auto self = fs::read_symlink("/proc/self/exe", self_error); !self_error)
            if (const auto prefix = bc::serving::installed_prefix(self))
                bc::serving::set_data_dir(*prefix / "data");
        if (argc > 1) {
            const std::string cmd(argv[1]);
            if (cmd == "front")
                return bc::serving::front::command(argc, argv);
            if (cmd == "explain" || cmd == "records-rekey")
                return explain_command(argc, argv);
            if (cmd == "init")
                return init_command(argc, argv);
            if (cmd == "power-recover")
                return power_recover_command(argc, argv);
            if (cmd == "helper-exec")
                return bc::serving::session::helper_exec_command(argc, argv);
            if (cmd == "serve" || cmd == "start" || cmd == "calibrate" || cmd == "quality" || cmd == "stop" || cmd == "status")
                return session_command(cmd, argc, argv);
        }
        if (argc > 1 && std::string(argv[1]) == "records-migrate") {
            std::vector<fs::path> roots;
            bool apply = false;
            for (int i = 2; i < argc; ++i) {
                const std::string arg(argv[i]);
                if (arg == "--apply") apply = true;
                else if (arg == "--root" && i + 1 < argc) roots.push_back(argv[++i]);
                else throw std::runtime_error("records-migrate: unknown or incomplete option " + arg);
            }
            if (roots.empty()) throw std::runtime_error("records-migrate: at least one --root DIR is required");
            const auto done = bc::serving::records_migrate(roots, apply);
            for (const auto& line : bc::serving::records_migrate_report(done, apply)) std::cout << line << "\n";
            for (const auto& r : done) if (!r.failed.empty()) return 1;
            return 0;
        }
        if (argc > 1 && std::string(argv[1]) == "calibration-migrate") {
            fs::path store, model_root, layouts;
            bool dry = false;
            for (int i = 2; i < argc; ++i) {
                const std::string arg(argv[i]);
                if (arg == "--dry-run") dry = true;
                else if (arg == "--store" && i + 1 < argc) store = argv[++i];
                else if (arg == "--model-root" && i + 1 < argc) model_root = argv[++i];
                else if (arg == "--layouts-from" && i + 1 < argc) layouts = argv[++i];
                else throw std::runtime_error("calibration-migrate: unknown or incomplete option " + arg);
            }
            if (store.empty()) throw std::runtime_error("calibration-migrate: --store FILE is required");
            bc::serving::MigrateEnv env;
            if (!model_root.empty())
                for (const auto& e : fs::recursive_directory_iterator(model_root))
                    if (e.is_regular_file() && e.path().extension() == ".rad") {
                        try { env.model_names.emplace(bc::serving::container_identity(e.path()), e.path().stem().string()); }
                        catch (const std::exception& x) { std::cerr << "calibration-migrate: skipping " << e.path().string() << ": " << x.what() << "\n"; }
                    }
            char day[16];
            const std::time_t now = std::time(nullptr);
            std::tm utc{};
            gmtime_r(&now, &utc);
            std::strftime(day, sizeof day, "%Y-%m-%d", &utc);
            env.date = day;
            if (!layouts.empty()) {
                // A layout's cards are its ranks then its helpers, in the listed order; "all" is every card of that arch on this
                // host that no earlier role took.
                std::map<std::string, int> on_host;
                const auto host = bc::serving::detect("/");
                for (const auto& g : host.at("gpus")) ++on_host[g.at("arch").get<std::string>()];
                for (const auto& e : fs::directory_iterator(layouts)) {
                    if (e.path().extension() != ".yaml") continue;
                    try {
                        std::ifstream in(e.path(), std::ios::binary);
                        std::ostringstream text;
                        text << in.rdbuf();
                        const auto y = bc::serving::parse_yaml(text.str(), e.path().string());
                        std::map<std::string, int> left = on_host;
                        auto cards = [&](const char* role) {
                            nlohmann::json out = nlohmann::json::array();
                            for (const auto& r : y.at("x-bigcherry").value(role, nlohmann::json::array())) {
                                const std::string arch = r.at("arch").get<std::string>();
                                const int n = r.at("count").is_string() ? left[arch] : r.at("count").get<int>();
                                if (n <= 0) throw std::runtime_error("no " + arch + " card left for its " + role);
                                left[arch] -= n;
                                for (int i = 0; i < n; ++i) out.push_back({{"arch", arch}});
                            }
                            return out;
                        };
                        const auto engines = cards("ranks");
                        const auto helpers = cards("helpers");
                        fs::path model = y.at("models").begin().value().at("model").get<std::string>();
                        if (engines.empty()) continue;
                        env.layout_identities.emplace(e.path().stem().string(), nlohmann::json{{"engine_cards", engines}, {"helper_cards", helpers},
                                                                                {"model", model.stem().string()}});
                    } catch (const std::exception& x) {
                        std::cerr << "calibration-migrate: layout " << e.path().filename().string() << " not used: " << x.what() << "\n";
                    }
                }
            }
            for (const auto& line : bc::serving::migrate_live_policy_file(store.string(), env, dry)) std::cout << line << "\n";
            return 0;
        }
        Options opts;
        bool detection = false, schema = false;
        bool json = false;
        std::vector<fs::path> positional;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto need_arg = [&](const char* what) {
                if (i + 1 >= argc)
                    throw std::runtime_error(std::string(what) + " requires a value");
                return std::string(argv[++i]);
            };
            if (arg == "--help" || arg == "-h") {
                usage();
                return 0;
            }
            if (arg == "--detect")
                detection = true;
            else if (arg == "--schema")
                schema = true;
            else if (arg == "--json")
                json = true;
            else if (arg == "--sys-root")
                opts.sys_root = need_arg("--sys-root");
            else if (!arg.empty() && arg.front() == '-')
                throw std::runtime_error("unknown option " + arg);
            else
                positional.push_back(arg);
        }
        // BRVP06: a build runs against the ROCm SDK it recorded; an environment that points at another one is
        // refused here, before any mode runs (--help above is the only thing that answers in such an
        // environment)
        if (const auto refusal =
                bc::serving::sdk_refusal("/proc/self/exe", bc::serving::current_sdk_environment()))
            throw std::runtime_error(*refusal);
        const int modes = int(detection) + int(schema);
        if (modes != 1)
            throw std::runtime_error("choose one mode (see --help)");
        if (schema) {
            if (!positional.empty())
                throw std::runtime_error("--schema takes no files");
            std::cout << bc::serving::json_schema().dump(2) << '\n';
            return 0;
        }
        if (!positional.empty())
            throw std::runtime_error("--detect takes only --sys-root and --json");
        auto facts = bc::serving::detect(opts.sys_root);
        if (json) {
            std::cout << facts.dump(2) << '\n';
        } else {
            auto host = facts.at("host");
            std::cout << "host: " << host.at("mem_total_mib") << " MiB RAM, "
                      << host.at("mem_available_mib") << " MiB available, " << host.at("swap_total_mib")
                      << " MiB swap, " << host.at("shm_available_mib") << " MiB /dev/shm available, "
                      << host.at("cpu_count") << " CPUs\n";
            for (const auto& g : facts.at("gpus"))
                std::cout << "HIP " << g.at("hip_ordinal") << "  " << g.at("arch").get<std::string>() << " "
                          << g.at("bdf").get<std::string>() << "  " << g.at("vram_total_mib")
                          << " MiB VRAM  " << g.at("current_link_speed").get<std::string>() << " x"
                          << g.at("current_link_width") << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "bc-serve: " << error.what() << '\n';
        return 2;
    }
}

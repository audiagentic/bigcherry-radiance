// RSC02 step 1: the session owner's lifecycle, card-free, against a fake engine (session_fake_engine.cpp) that
// serves /health and /v1/completions and misbehaves on request (TEST_FAKE_BEHAVIOUR). Every start is a native (v3)
// one: the engine's plan is the real plan step (plan_engine_only) over the card-free native host of
// test_native_session_fixture.h, so the owner launches from a sealed manifest, root and environment as in production. Ported from the Python supervisor's
// fake-process tests (tools/tests/serving/test_supervisor.py): ordered start and stop, a failure at every stage
// unwinds what started, a survivor is never reported stopped, one session at a time, stop through the control
// socket only, inherited configuration never reaches a child.
#include "v2/engine_admission.h"
#include "power_transaction.h"
#include "moe_remote_shm.h"
#include "serving_fault.h"
#include "session.h"
#include "effective.h"
#include "effective_history.h"
#include "sha256.h"
#include "manifest_writer.h"
#include "stored_manifest_cache.h"
#include "recorder_capture.h"
#include "serving_codec.h"
#include "test_native_session_fixture.h"

#include <regex>
#include <rad_abi.h>

#include <array>
#include <algorithm>
#include <cassert>
#include <iterator>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <csignal>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <thread>
#include <future>
#include <tuple>
#include <type_traits>
#include <utility>

#include <cerrno>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef BC_FAKE_ENGINE
#error "BC_FAKE_ENGINE must name the fake engine binary"
#endif

static_assert(!std::is_invocable_v<bc::serving::session::Wait, std::chrono::milliseconds>);
namespace fs = std::filesystem;
namespace ss = bc::serving::session;
using Json = nlohmann::json;
using namespace std::chrono_literals;

namespace {

int free_port() { return bc::test::free_port(); }

fs::path g_root;
fs::path g_host; // the card-free native host every start plans against
int g_case = 0;
// owners still running when an assertion aborts the test: stopped (SIGTERM: they stop their engines) so none is
// orphaned
std::vector<pid_t> g_owners;
void stop_owners(int) {
    for (pid_t p : g_owners)
        ::kill(p, SIGTERM);
    std::signal(SIGABRT, SIG_DFL);
    std::abort();
}

struct Case {
    fs::path run;
    int port = free_port();
    Json behaviour = Json::object();
    int helpers = 0;
    bool capture_owner_log = false;
    ss::Session session;
    ss::EngineStart prepared;
    bool planned = false;

    explicit Case(const std::string& name) : run(g_root / (std::to_string(++g_case) + "-" + name)) {
        fs::create_directories(run);
        session.run_dir = run;
        session.timing.health_timeout = 5s;
        session.timing.health_interval = 50ms;
        session.timing.canary_timeout = 5s;
        session.timing.stop_grace = 1s;
        session.timing.poll = 20ms;
        session.plan = [this](const fs::path&, const ss::Hooks& hooks) {
            ss::EngineStart s = prepared;
            if (behaviour.contains("shm")) {
                s.handoff_shm = behaviour.at("shm").get<std::string>();
                if (hooks.selected_segment) {
                    const auto status =
                        hooks.selected_segment.invoke("session.test.selected_segment", s.handoff_shm);
                    if (status)
                        throw ss::PlanFailed(status->message);
                }
            }
            const fs::path manifest = run / "fake-behaviour.json";
            for (int i = 0; i < helpers; ++i) {
                const std::string role = "helper" + std::to_string(i);
                ss::HelperStart h;
                h.role = role;
                h.argv = {BC_FAKE_ENGINE, "--behaviour", manifest.string(), "--role", role};
                h.runtime = {{"RADIANCE_HOME", "/runtime"},
                             {"ROCR_VISIBLE_DEVICES", std::to_string(6 + i)},
                             {"HIP_VISIBLE_DEVICES", "0"}};
                s.helpers.push_back(h);
            }
            return s;
        };
    }

    // The engine's plan is made here, in the test process, the way `bc-serve` plans before the owner exists: the
    // real plan step (inspect, measure, seal) over the native host, with the fake engine's behaviour in its
    // environment. The owner then launches that sealed plan. Helpers (card-free fakes) are added to it in the owner.
    Json x_bigcherry_sections = Json::object();
    std::vector<std::pair<std::string, Json>> extra_decisions;   // further settings of the plan
    ss::Hooks plan_hooks = bc::test::standalone_plan_hooks();

    void prepare() {
        if (planned)
            return;
        planned = true;
        Json m = behaviour;
        m["port"] = port;
        std::ofstream(run / "fake-behaviour.json") << m.dump(); // the fake helpers' behaviour
        auto native = bc::test::native_session_inputs(g_host, run / "native", port, behaviour);
        if (!x_bigcherry_sections.empty()) {   // sections the config states under x-bigcherry, beside the fixture's own
            auto& env = native.inputs.native_admission->runtime_overrides;
            Json described = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
            for (const auto& [key, value] : x_bigcherry_sections.items()) described[key] = value;
            env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = described.dump();
        }
        native.inputs.options.decisions.insert(native.inputs.options.decisions.end(), extra_decisions.begin(), extra_decisions.end());
        fs::create_directories(run / "plan");
        prepared = ss::plan_engine_only(native.inputs, run / "plan", plan_hooks);
    }

    // the owner in its own process, as `bc-serve serve` runs
    pid_t owner() {
        prepare();
        std::cout.flush();
        const pid_t pid = ::fork();
        if (pid == 0) {
            if (capture_owner_log) {
                const int log = ::open((run / "owner.log").c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
                assert(log >= 0 && ::dup2(log, STDERR_FILENO) == STDERR_FILENO);
                ::close(log);
            }
            int code = 1;
            try {
                code = ss::serve(session);
            } catch (const std::exception& e) {
                std::cerr << "owner: " << e.what() << '\n';
            }
            std::_Exit(code);
        }
        g_owners.push_back(pid);
        return pid;
    }

    Json record() const {
        return ss::read_record(run).value_or(Json::object());
    }

    std::string wait_state(const std::set<std::string>& states, std::chrono::milliseconds limit = 10s) const {
        const auto deadline = std::chrono::steady_clock::now() + limit;
        while (std::chrono::steady_clock::now() < deadline) {
            const std::string s = record().value("state", "");
            if (states.contains(s))
                return s;
            std::this_thread::sleep_for(20ms);
        }
        std::cerr << "state never reached; record: " << record().dump(2) << '\n';
        assert(false);
        return {};
    }

    int engine_pid() const {
        for (const auto& p : record().value("processes", Json::array()))
            if (p.at("role") == "engine")
                return p.at("pid");
        return 0;
    }
};

int exit_code(pid_t pid, std::chrono::milliseconds limit = 15s) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    int st = 0;
    while (std::chrono::steady_clock::now() < deadline) {
        if (::waitpid(pid, &st, WNOHANG) == pid)
            return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
        std::this_thread::sleep_for(20ms);
    }
    ::kill(pid, SIGKILL);
    ::waitpid(pid, &st, 0);
    assert(false && "the owner did not exit");
    return -1;
}

// gone: no such process, or a zombie only its new parent has still to reap
bool gone(int pid) {
    if (pid <= 0)
        return false;
    if (::kill(pid, 0) != 0 && errno == ESRCH)
        return true;
    std::ifstream in("/proc/" + std::to_string(pid) + "/stat");
    std::string stat;
    std::getline(in, stat);
    const size_t close = stat.rfind(')');
    return close != std::string::npos && close + 2 < stat.size() && stat[close + 2] == 'Z';
}

std::string text(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream s;
    s << in.rdbuf();
    return s.str();
}

bool any_error_contains(const Json& record, const std::string& needle) {
    for (const auto& e : record.value("errors", Json::array()))
        if (e.get<std::string>().find(needle) != std::string::npos)
            return true;
    return false;
}

void history_comparison() {
    namespace eff = bc::serving::effective;
    auto doc = eff::launcher(Json::object(), {{"config", "example"}}, "");
    doc["rows"].push_back({{"option","kv-cache-tokens"},{"value","100"},{"source","config"}});
    doc["ranks"] = Json::parse(R"([{"card":"0000:03:00.0","experts_resident":5,"experts_owned":6},
                                    {"card":"0000:04:00.0","experts_resident":3,"host_pool_bytes":900}])");
    doc["features"]["speculation"] = {{"state","off"},{"reason","secret"}};
    doc["features"]["pipelined_prefill"] = {{"state","not acting"},{"reason","fused"}};
    doc["environment"] = "secret";
    const auto prior = eff::snapshot(doc);
    assert(prior.dump().find("secret") == std::string::npos);
    assert(eff::changes(Json::parse("{", nullptr, false), prior).empty());
    std::swap(doc["ranks"][0], doc["ranks"][1]);
    assert(eff::changes(prior, eff::snapshot(doc)).empty());
    auto retained = prior;
    auto incomplete = eff::launcher(Json::object(), {{"config", "example"}}, "");
    incomplete["unavailable"] = "timeout";
    if (eff::complete_start(incomplete)) retained = eff::snapshot(incomplete);
    doc["kv_cache_tokens"] = 200;
    doc["ranks"][1]["experts_resident"] = 4;
    doc["features"]["speculation"]["state"] = "on";
    doc["features"]["pipelined_prefill"]["state"] = "on";
    assert(eff::complete_start(doc));
    doc["changes"] = eff::changes(retained, eff::snapshot(doc));
    assert(doc["changes"].size() == 4);
    assert(eff::summary(doc).find("0000:03:00.0 experts_resident 5 -> 4") != std::string::npos);
    assert(eff::summary(doc).find("kv-cache-tokens 100 -> 200") != std::string::npos);
    assert(eff::summary(doc).find("speculation off -> on") != std::string::npos);
    assert(eff::summary(doc).find("pipelined_prefill not acting -> on") != std::string::npos);
    auto corrupt = prior;
    corrupt["values"]["speculation"] = "secret";
    assert(eff::changes(corrupt, eff::snapshot(doc)).size() == 3);
    assert(eff::snapshot(doc).dump().find("changes") == std::string::npos);
    doc["config"] = "other";
    assert(eff::changes(prior, eff::snapshot(doc)).empty());
}

void feature_state_start_status_and_warning() {
    history_comparison();
    // A real engine-only native start: the owner records its host facts before any child, publishes the feature
    // states of the sealed manifest (status and file agree), and reports that no calibration applies.
    Case c("feature-state");
    c.session.effective_store_root = fs::absolute(c.run);
    c.capture_owner_log = true;
    c.session.publish_feature_states = true;
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const Json host_start = Json::parse(text(c.run / "host-facts.start.v1.json"));
    assert(host_start.at("schema_version") == 1);
    assert(host_start.at("capture_phase") == "owner_start");
    assert(host_start.at("captured_at").is_string());
    assert(host_start.at("facts").at("kernel_release").at("readable").is_boolean());
    {
        const auto& build = host_start.at("facts").at("kernel_build");
        if (build.at("readable").get<bool>())
            assert(!std::regex_search(build.at("value").get<std::string>(),
                                      std::regex("\\([^()\\s@]+@[^()\\s]+\\)")));
    }
    assert(host_start.at("facts").at("mem_available_kib").at("readable").is_boolean());
    assert(host_start.at("facts").at("cards").is_object());
    const auto reply = ss::control(c.run, "status", 2s);
    assert(reply && reply->at("state") == "running");
    const auto& active = reply->at("effective");
    assert(reply->at("expert_placement").empty());
    assert(Json::parse(text(c.run / "effective.v1.json")) == active);
    assert(active.at("engine_version") == "fixture");
    assert(active.dump().find("sensitive") == std::string::npos);
    assert(active.dump().find("unknown-source") != std::string::npos);
    assert(active.dump().find("training") != std::string::npos);
    assert(bc::serving::effective::summary(active).find("max-num-seqs") != std::string::npos);
    namespace eff = bc::serving::effective;
    assert(eff::summary(active).find("1991792 tokens") != std::string::npos);
    assert(eff::summary(active).find("135 bytes") != std::string::npos);
    Json run = Json::parse(R"({"max_model_len":200,"kv_cache_tokens":300,"host_kv_mib":0,"checkpoint_slots":8,
        "ranks":[{"card":"0000:03:00.0","experts_resident":4,"experts_owned":6,"kv_bytes":777,
        "host_weight_bytes":33,"spill_bytes":33,"host_pool_bytes":1000,"other":"secret"}],"avoidable_spill":true})");
    auto projected = eff::launcher(Json::object(), Json::object(), "");
    eff::collect_ranks(projected, run);
    assert(projected.at("warnings").size() == 1 && projected.at("checkpoint_slots") == 8);
    assert(projected.at("warnings").dump().find("0000:03:00.0 keeps 4 of 6") != std::string::npos);
    assert(projected.at("warnings").dump().find("kv-cache-tokens: 200") != std::string::npos);
    run["stated_tokens"] = true;
    auto single = eff::launcher(Json::object(), Json::object(), "");
    eff::collect_ranks(single, run);
    assert(single.at("warnings").dump().find("split between cards") == std::string::npos);
    assert(single.at("warnings").dump().find("VRAM available") != std::string::npos);
    Json reserved = run["ranks"][0];
    reserved["card"] = "0000:04:00.0";
    reserved["spills"] = false;
    run["ranks"].push_back(reserved);
    auto split = eff::launcher(Json::object(), Json::object(), "");
    eff::collect_ranks(split, run);
    assert(split.at("warnings").size() == 1);
    assert(split.at("warnings").dump().find("split between cards") != std::string::npos);
    assert(projected.dump().find("secret") == std::string::npos);
    assert(eff::summary(projected).find("4 of 6") != std::string::npos);
    run["avoidable_spill"] = false;
    run["stated_cache_spill"] = true;
    auto stated = eff::launcher(Json::object(), Json::object(), "");
    eff::collect_ranks(stated, run);
    assert(!stated.contains("warnings"));
    assert(eff::summary(stated).find("because of kv-cache-tokens") != std::string::npos);
    run["ranks"][0]["card"] = "bad/path";
    Json invalid_rank;
    eff::collect_ranks(invalid_rank, run);
    assert(!invalid_rank.contains("ranks"));
    for (const std::string src : {"schema_default", "profile", "cli", "calibrated", "detected", "derived"}) {
        Json fixture;
        fixture["spec"]["intent"]["service"]["max_sessions"] = 8;
        fixture["spec"]["resources"]["host"] = {{"pool_mib", 18336}, {"kv_mib", 100}};
        fixture["provenance"]["/spec/intent/service/max_sessions"] =
            {{"origin", src}, {"source", "sealed Radiance YAML (matched native parser)"}};
        fixture["provenance"]["/spec/resources/host/pool_mib"] = {{"origin", "cli"}};
        Json selection = {{"requested_memory", {{"host-pool-mib", 8192}}}};
        auto doc = eff::launcher(fixture, selection, "");
        auto& rows = doc.at("rows");
        assert(eff::find(rows, "max-num-seqs")->at("source") ==
               (src == "schema_default" ? "default" : src == "derived" || src == "calibrated" ? "derived" : "config"));
        assert(eff::find(rows, "host-pool-per-rank-mib")->at("source") == "derived");
        assert(eff::find(rows, "prefix-cache-mib")->at("source") == "derived");
        auto admitted = eff::collect(doc, Json::parse(R"({"configuration":[
            {"option":"--host-pool-mib","value":"55008","source":"engine admission"}],"derived":[]})"));
        assert(eff::find(admitted.at("rows"), "host-pool-mib")->at("source") == "derived");
        selection["requested_memory"]["host-pool-mib"] = 18336;
        doc = eff::launcher(fixture, selection, "");
        assert(eff::find(doc.at("rows"), "host-pool-per-rank-mib")->at("source") == "config");
    }
    const Json features = reply->at("feature_states");
    assert(features.is_array() && features.size() == 7);
    assert(Json::parse(text(c.run / "feature-states.v1.json")) == features);
    assert(features.at(0).at("feature_id") == "live_policy");
    assert(features.at(0).at("state") == "inactive");
    assert(features.at(0).at("reason_code") == "no_helpers");
    assert(features.at(1).at("feature_id") == "mtp" && features.at(1).at("state") == "active");
    assert(reply->at("calibration_record").at("status") == "none");
    assert(reply->at("calibration_record").at("reason_code") == "no_helpers");
    assert(text(c.run / "owner.log").find("WARNING production feature") == std::string::npos); // engine-only: none
    const auto stopped = ss::control(c.run, "stop", 10s);
    assert(stopped && stopped->value("ok", false));
    assert(exit_code(owner) == 0);
    assert(c.record().at("feature_states") == features);
    const auto index = ss::named_store_index(c.session.effective_store_root, active.at("config").get<std::string>());
    const auto path = index.parent_path() / "effective" / index.filename();
    assert(Json::parse(text(path)) == eff::snapshot(active));
    assert(active.at("changes").empty());
    if (active.contains("features"))
        assert(Json::parse(text(path)).at("values").at("expert_workers") == "off");

    for (const std::string mode : {"missing", "broken", "timeout"}) {
        Case f("diagnostics-" + mode);
        f.session.publish_feature_states = true;
        f.session.effective_store_root = c.session.effective_store_root;
        f.behaviour["diagnostics"] = mode;
        std::ofstream(f.run / "effective.v1.json") << "previous";
        if (mode == "broken") {
            f.prepare();
            f.prepared.summary = nullptr;
        }
        const auto pid = f.owner();
        f.wait_state({"running"}, 15s);
        assert(text(f.run / "effective.previous.json") == "previous");
        const auto doc = Json::parse(text(f.run / "effective.v1.json"));
        assert(doc.contains("unavailable"));
        assert(Json::parse(text(path)) == eff::snapshot(active));
        if (mode == "broken") assert(doc.contains("launcher_unavailable"));
        else assert(!doc.at("rows").empty());
        assert(doc.dump().find("sensitive") == std::string::npos);
        assert(ss::control(f.run, "stop", 10s));
        assert(exit_code(pid) == 0);
    }

    // A helper-backed manifest whose live policy is inactive: the owner warns in its log, reports the calibration
    // reason, and strict production admission refuses before any child (the plan's manifest is replaced by a
    // helper-backed document; nothing past the refusal reads it as a launch manifest).
    const Json helper_manifest = {
        {"spec",
         {{"intent", {{"service", {{"profile", "production"}, {"max_context_tokens", 32768}}}}},
          {"resources", {{"host", {{"pool_mib", 1024}, {"kv_mib", 4096}}}}},
          {"processes",
           {{"helpers", Json::array({{{"role", "helper0"}}})},
            {"engine", {{"device", {{"gpus", Json::array({"0000:03:00.0"})}}},
                        {"execution", {{"num_speculative_tokens", 2}, {"ngram_placement", "disk"}}},
                        {"vision", {{"vision_tower_placement", "gpu"}, {"mm_max_patches", 64}}}}},
            {"helper_common", {{"combine", {{"enabled", false}}}}}}},
          {"handoff", {{"placement", {{"live_policy_state", {{"requested", "off"}, {"configured", false},
                                                              {"reason_code", "calibration_key_absent"},
                                                              {"reason_detail", "no matching calibration"}}}}}}}}},
        {"provenance", {{"/spec/handoff/placement", {{"source", "live policy disabled: orphaned key"}}}}}};
    for (bool strict : {false, true}) {
        Case h(strict ? "feature-state-strict" : "feature-state-helpers");
        h.capture_owner_log = true;
        h.session.publish_feature_states = true;
        h.session.strict_production_features = strict;
        h.prepare();
        h.prepared.pinned_manifest.reset();
        h.prepared.manifest = h.run / "helper-manifest.json";
        std::ofstream(h.prepared.manifest) << helper_manifest.dump();
        const pid_t o = h.owner();
        assert(exit_code(o) != 0); // strict: refused here; otherwise the manifest is no native launch manifest
        const auto failed = h.record();
        assert(failed.at("state") == "failed" && failed.at("processes").empty());
        assert(failed.at("feature_states").is_array() && failed.at("feature_states").at(0).at("reason_code") ==
                                                              "calibration_key_absent");
        assert(failed.at("calibration_record").at("reason_code") == "calibration_key_absent");
        const std::string log = text(h.run / "owner.log");
        assert(log.find("WARNING production feature live_policy inactive") != std::string::npos);
        assert(log.find("calibration_key_absent") != std::string::npos &&
               log.find("orphaned key") != std::string::npos);
        assert((log.find("strict production feature refusal") != std::string::npos) == strict);
    }
}

void feature_state_invalid_manifest_prevents_child() {
    Case c("feature-invalid");
    c.session.publish_feature_states = true;
    c.prepare();
    c.prepared.pinned_manifest.reset();
    c.prepared.manifest = c.run / "not-a-manifest.json";
    std::ofstream(c.prepared.manifest) << "{}";
    const pid_t owner = c.owner();
    assert(exit_code(owner) != 0);
    assert(c.record().at("state") == "failed");
    assert(c.record().at("processes").empty());
    assert(!fs::exists(c.run / "feature-states.v1.json"));
}

// The typed diagnostics are in the engine's environment at exec: radiance reads RADIANCE_LOG in a static initialiser,
// before the engine applies its admission, so setting it there is too late. An inherited RADIANCE_* stays stripped.
void typed_diagnostics_reach_the_engine_at_exec() {
    Case c("diagnostics-exec");
    c.behaviour["env_dump"] = (c.run / "engine.env").string();
    c.x_bigcherry_sections = {{"diagnostics", {{"probe-buffers", "pre_attn,post,logits"}, {"log-level", "trace"}}}};
    ::setenv("RADIANCE_LOG", "debug", 1);
    ::setenv("RADIANCE_DUMP_BUF", "inherited", 1);
    ::setenv("RADIANCE_TUNE", "inherited", 1);
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const std::string env = text(c.run / "engine.env");
    assert(env.find("\nRADIANCE_LOG=trace\n") != std::string::npos && env.find("RADIANCE_LOG=debug") == std::string::npos);
    assert(env.find("\nRADIANCE_DUMP_BUF=pre_attn,post,logits\n") != std::string::npos && env.find("inherited") == std::string::npos);
    for (const char* v : {"RADIANCE_LOG", "RADIANCE_DUMP_BUF", "RADIANCE_TUNE"}) ::unsetenv(v);
    const auto stopped = ss::control(c.run, "stop", 10s);
    assert(stopped && stopped->value("ok", false));
    assert(exit_code(owner) == 0);
}

// ENG23: the stamp settings reach the serving engine only when asked for; the inherited ones stay stripped.
void dispatch_stamps_reach_the_engine() {
    for (const uint32_t every : {0u, 32u}) {
        Case c("stamps-" + std::to_string(every));
        c.behaviour["env_dump"] = (c.run / "engine.env").string();
        c.session.dispatch_stamps = every;
        ::setenv("RADIANCE_AQL_STAMP", "7", 1);
        const pid_t owner = c.owner();
        c.wait_state({"running"});
        const std::string env = text(c.run / "engine.env");
        assert(env.find("RADIANCE_AQL_STAMP=7\n") == std::string::npos);
        assert((env.find("\nRADIANCE_AQL_STAMP=32\n") != std::string::npos) == (every == 32));
        assert((env.find("dispatch-stamps.csv") != std::string::npos) == (every == 32));
        ::unsetenv("RADIANCE_AQL_STAMP");
        const auto stopped = ss::control(c.run, "stop", 10s);
        assert(stopped && stopped->value("ok", false));
        assert(exit_code(owner) == 0);
    }
}

// RSC38: a model's RAM cache kept over a stop. The owner hands the engine one file, removes one the engine did not
// take, gives kept files up oldest first before it refuses a start, and hands over nothing it could not stand behind.
void kept_ram_cache() {
    const auto file = [](const fs::path& path, const std::string& body) {
        std::ofstream(path) << body;
        ::chmod(path.c_str(), 0600);
    };
    const auto folder = [](const Case& c) {
        const fs::path dir = c.run / "kept";
        fs::create_directory(dir);
        ::chmod(dir.c_str(), 0700);
        return dir;
    };
    struct Run { int code; std::string handed, log; };
    const auto run = [](Case& c, const fs::path& dir, bool serves, auto&& planned) {
        c.capture_owner_log = true;
        c.session.keep_cache_file = dir / "mine.kv";
        c.behaviour["keep_dump"] = (c.run / "kept-path").string();
        c.prepare();
        planned();
        const pid_t owner = c.owner();
        if (serves) {
            c.wait_state({"running"});
            assert(ss::control(c.run, "stop", 10s)->value("ok", false));
        }
        const int code = exit_code(owner);
        return Run{code, fs::exists(c.run / "kept-path") ? text(c.run / "kept-path") : std::string(),
                   text(c.run / "owner.log")};
    };
    {
        Case c("kept-handed");
        c.extra_decisions = {{"memory.host_kv_mib", 64}};
        const fs::path dir = folder(c);
        file(dir / "mine.kv", "own");
        file(dir / "other.kv", "other");
        // RSC38: the plan sees the kept files' bytes as free, so another model's files never shrink this start's cache.
        fs::resize_file(dir / "other.kv", 512ull << 20);
        const auto available = [] { return bc::serving::detect(g_host).at("host").at("mem_available_mib").get<uint64_t>(); };
        const uint64_t before = available();
        const auto plan = c.session.plan;
        c.session.plan = [&, plan](const fs::path& rd, const ss::Hooks& hooks) {
            std::ofstream(c.run / "planned-with") << available();
            return plan.require("session.test.kept_plan", rd, hooks);
        };
        const Run r = run(c, dir, true, [] {});
        const uint64_t planned = std::stoull(text(c.run / "planned-with"));
        assert(planned >= before + 512 && planned <= before + 513 && available() == before);
        assert(r.code == 0 && r.handed == (dir / "mine.kv").string());
        assert(!fs::exists(dir / "mine.kv") && fs::exists(dir / "other.kv"));   // untaken: removed; others stay
        assert(r.log.find("did not match") != std::string::npos);
    }
    {
        Case c("kept-off");
        c.extra_decisions = {{"memory.host_kv_mib", 0}};
        const fs::path dir = folder(c);
        file(dir / "mine.kv", "own");
        const Run r = run(c, dir, true, [] {});
        assert(r.code == 0 && r.handed.empty() && !fs::exists(dir / "mine.kv"));
        assert(r.log.find("the RAM cache is off") != std::string::npos);
    }
    {
        Case c("kept-untrusted");
        c.extra_decisions = {{"memory.host_kv_mib", 64}};
        const fs::path dir = folder(c);
        file(dir / "mine.kv", "own");
        ::chmod(dir.c_str(), 0770);
        const Run r = run(c, dir, true, [] {});
        assert(r.code == 0 && r.handed.empty() && fs::exists(dir / "mine.kv"));
        assert(r.log.find("conversations are not kept") != std::string::npos);
    }
    const fs::path meminfo = g_host / "proc/meminfo";
    const std::string full = text(meminfo);
    const auto short_of_memory = [&] {
        std::ofstream(meminfo) << std::regex_replace(full, std::regex("MemAvailable:\\s+\\d+"), "MemAvailable: 1024");
    };
    // A measuring pass: the planner asks for room before it launches anything, and the owner drops files only when
    // they are what stands in the way.
    for (const bool tight : {false, true}) {
        Case c(tight ? "kept-measure-tight" : "kept-measure-room");
        c.extra_decisions = {{"memory.host_kv_mib", 64}};
        c.session.card_sys_root = g_host;
        const fs::path dir = folder(c);
        file(dir / "older.kv", "aaaa");
        fs::resize_file(dir / "older.kv", 200ull << 30);   // sparse: more than the pool needs
        std::optional<bc::serving::v2::Manifest> draft;
        c.plan_hooks.make_room = [&](const bc::serving::v2::Manifest& manifest, const fs::path&) { draft = manifest; };
        c.prepare();
        assert(draft);
        const auto plan = c.session.plan;
        c.session.plan = [&, plan](const fs::path& rd, const ss::Hooks& hooks) {
            if (tight) short_of_memory();
            assert(!hooks.make_room.invoke("session.test.make_room", *draft, g_host));
            std::ofstream(c.run / "after-room") << (fs::exists(dir / "older.kv") ? "kept" : "dropped");
            std::ofstream(meminfo) << full;
            return plan.require("session.test.room_plan", rd, hooks);
        };
        const Run r = run(c, dir, true, [] {});
        std::ofstream(meminfo) << full;
        assert(r.code == 0 && text(c.run / "after-room") == (tight ? "dropped" : "kept"));
    }
    for (const bool disk : {false, true}) {
        Case c(disk ? "kept-spilled" : "kept-dropped");
        c.extra_decisions = {{"memory.host_kv_mib", 64}};
        const fs::path dir = folder(c);
        file(dir / "newer.kv", "bbbb");
        file(dir / "older.kv", "aaaa");
        fs::last_write_time(dir / "older.kv", fs::last_write_time(dir / "newer.kv") - 1h);
        file(dir / "mine.kv", "own");
        const fs::path spill = c.run / "kept-disk";
        if (disk) c.session.keep_cache_disk_file = spill / "mine.kv";
        // the plan was made with the host's full memory; the owner reads what is free now
        const Run r = run(c, dir, false, short_of_memory);
        std::ofstream(meminfo) << full;
        assert(r.code == 97 && r.handed.empty());
        for (const char* name : {"older.kv", "newer.kv", "mine.kv"})
            assert(!fs::exists(dir / name) && fs::exists(spill / name) == disk);
        const auto older = r.log.find("older.kv"), newer = r.log.find("newer.kv"), mine = r.log.find("mine.kv");
        assert(older != std::string::npos && older < newer && newer < mine);
    }
}

// RSC38: the `bc-serve serve` command itself with the options the front passes. The other cases set the session's
// fields, so only this one sees what the command line does with them before the config has been read.
void serve_command_keeps_the_cache() {
    Case c("kept-command");
    c.behaviour["keep_dump"] = (c.run / "kept-path").string();
    c.prepare();
    auto native = bc::test::native_session_inputs(g_host, c.run / "cli", c.port, c.behaviour);
    // Use a matching build tree. The inspector supplies the port, model and context from the fixture.
    const fs::path build = c.run / "build";
    const fs::path engine = build / "bin/radiance";
    fs::create_directories(engine.parent_path());
    fs::copy_file(BC_FAKE_ENGINE, engine);
    fs::create_directories(build / "radiance_home/bin");
    fs::create_symlink(BC_SERVE_EXE, build / "radiance_home/bin/bc-serve");
    auto& env = native.inputs.native_admission->runtime_overrides;
    auto settings = Json::parse(env.at("TEST_NATIVE_INSPECT_SETTINGS"));
    settings["speculative_tokens"] = 1;   // The fake engine records no draft replay.
    env["TEST_NATIVE_INSPECT_SETTINGS"] = settings.dump();
    auto section = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
    section["memory"]["host-pool-mib"] = 1024;
    section["memory"]["host-kv-mib"] = 64;
    env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = section.dump();
    for (const auto& [key, value] : env) ::setenv(key.c_str(), value.c_str(), 1);
    const fs::path dir = c.run / "kept";
    std::vector<std::string> words = {BC_SERVE_EXE, "serve", "qwen27b-tp3-long-q8", "--run-dir", c.run.string(),
        "--native-config", native.yaml.string(), "--sys-root", g_host.string(),
        "--model-root", native.yaml.parent_path().string(), "--engine-binary", engine.string(),
        "--keep-cache-dir", dir.string()};
    std::vector<char*> argv;
    for (auto& w : words) argv.push_back(w.data());
    argv.push_back(nullptr);
    std::cout.flush();
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::execv(BC_SERVE_EXE, argv.data());
        std::_Exit(127);
    }
    g_owners.push_back(pid);
    c.wait_state({"running"});
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(pid) == 0);
    for (const auto& [key, value] : env) ::unsetenv(key.c_str());
    assert(text(c.run / "kept-path") == (dir / "qwen27b-tp3-long-q8.kv").string());
}

// Both phases take longer than the one-second grace. Each batch or write makes progress.
void kept_cache_shutdown() {
    const auto run = [](const std::string& name, bool disk, bool stall, bool failed = false) {
        Case c(name);
        c.extra_decisions = {{"memory.host_kv_mib", 64}};
        c.behaviour = {{"save_ms", 1500}, {"stop_ms", 1800}, {"save_never", stall}, {"save_failed", failed}};
        const fs::path file = c.run / "kept" / "mine.kv";
        if (disk) c.session.keep_cache_disk_file = file;
        else c.session.keep_cache_file = file;
        c.prepare();
        const pid_t owner = c.owner();
        c.wait_state({"running"});
        const auto reply = ss::control(c.run, "stop", 20s);
        assert(reply && reply->value("ok", false));
        assert(exit_code(owner) == 0);
        const Json record = c.record();
        assert(!ss::saving_cache(record));
        assert(reply->at("cache_save").get<std::string>().starts_with(stall || failed ? "failed" : "saved"));
        if (failed) assert(reply->at("cache_save") == "failed kept=0 held=8 bytes=0 budget=12 limit=folder");
        int count = 0;
        for (const auto& e : record.at("events"))
            if (e.at("kind") == (stall || failed ? "cache_save_failed" : "cache_saved")) ++count;
        assert(count == 1);
        assert(!fs::exists(file.string() + ".tmp"));
        assert(text(file) == (stall || failed ? "prior" : "saved"));
        return file;
    };
    run("save-slow", true, false);
    run("ram-no-space", false, false, true);
    run("ram-stalled", false, true);
    const auto kept = run("ram-resume", false, false);

    // Another owner starts after the switch and reads the first owner's saved file.
    Case next("ram-return");
    next.extra_decisions = {{"memory.host_kv_mib", 64}};
    next.behaviour["load_dump"] = (next.run / "loaded").string();
    next.session.keep_cache_file = kept;
    next.prepare();
    const auto pid = next.owner();
    next.wait_state({"running"});
    assert(text(next.run / "loaded") == "saved");
    assert(ss::control(next.run, "stop", 10s)->value("ok", false));
    assert(exit_code(pid) == 0);
}

void serve_status_stop() {
    Case c("serve");
    c.behaviour["env_dump"] = (c.run / "engine.env").string();
    c.behaviour["health_delay_ms"] = 200;
    // inherited configuration and device choices must not reach the engine
    ::setenv("R3_MOE_FP16", "1", 1);
    ::setenv("RADIANCE_TUNE", "all_reduce:nblocks=1", 1);
    ::setenv("RADIANCE_KERNELS", "unmanaged", 1);
    ::setenv("RADIANCE_OP_ORACLE", "unmanaged", 1);
    ::setenv("BC_MODEL_ROOT", "/elsewhere", 1);
    ::setenv("BIGCHERRY_CONFIGS", "/elsewhere", 1);
    ::setenv("HIP_VISIBLE_DEVICES", "2,3", 1);
    ::setenv("RSC02_TEST_KEEP", "yes", 1);
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    // the record: every stage in order, the engine started from the plan's manifest
    std::vector<std::string> kinds;
    const Json running_record = c.record();
    for (const auto& e : running_record.at("events"))
        kinds.push_back(e.at("kind").get<std::string>());
    const std::vector<std::string> want = {"created", "planning",      "planned", "started",
                                           "healthy", "canary_passed", "running"};
    assert(kinds == want);
    // the start-phase costs are in the record, written with the events (engine_start_to_ready is saved at "healthy")
    assert(running_record.contains("plan_reuse") && running_record.at("phases_ms").is_object() &&
           running_record.at("phases_ms").contains("helper_start") &&
           running_record.at("phases_ms").at("engine_start_to_ready").is_number_integer());
    const auto status = ss::control(c.run, "status", 2s);
    assert(status && status->value("ok", false) && status->at("state") == "running" &&
           status->at("port") == c.port);
    assert(status->at("owner_pid") == owner);
    const std::string env = text(c.run / "engine.env");
    assert(env.find("R3_MOE_FP16") == std::string::npos && env.find("BC_MODEL_ROOT") == std::string::npos &&
           env.find("BIGCHERRY_CONFIGS") == std::string::npos &&
           env.find("RADIANCE_TUNE") == std::string::npos &&
           env.find("RADIANCE_KERNELS") == std::string::npos &&
           env.find("RADIANCE_OP_ORACLE") == std::string::npos &&
           env.find("RADIANCE_DUMP_BUF") == std::string::npos && env.find("RADIANCE_LOG") == std::string::npos);
    // the admitted plan's own device visibility replaces the inherited choice; the runtime home is the build's
    assert(env.find("HIP_VISIBLE_DEVICES=0,1,2\n") != std::string::npos &&
           env.find("HIP_VISIBLE_DEVICES=2,3") == std::string::npos);
    assert(env.find("ROCR_VISIBLE_DEVICES=0,1,2\n") != std::string::npos &&
           env.find("\nRADIANCE_HOME=/runtime\n") == std::string::npos &&
           env.find("\nRADIANCE_HOME=/") != std::string::npos);
    assert(env.find("RSC02_TEST_KEEP=yes\n") != std::string::npos); // the runtime's own environment stays
    for (const char* v :
         {"R3_MOE_FP16", "BC_MODEL_ROOT", "BIGCHERRY_CONFIGS", "HIP_VISIBLE_DEVICES", "RSC02_TEST_KEEP",
          "RADIANCE_TUNE", "RADIANCE_KERNELS", "RADIANCE_OP_ORACLE", "RADIANCE_DUMP_BUF", "RADIANCE_LOG"})
        ::unsetenv(v);
    // the engine runs in its own process group (stop signals the group, never the owner's)
    const int engine = c.engine_pid();
    assert(engine > 0 && ::getpgid(engine) == engine);
    // a second owner in the same run directory is refused while this one runs, and changes nothing
    {
        Case second("second");
        second.session.run_dir = c.run;
        bool planned = false;
        second.session.plan = [&](const fs::path&, const ss::Hooks&) -> ss::EngineStart {
            planned = true;
            return {};
        };
        assert(exit_code(second.owner()) == 98 && !planned);
        assert(c.record().at("state") == "running" && c.record().at("owner_pid") == owner);
    }
    // stop over the socket: answered once the engine has exited
    const auto stopped = ss::control(c.run, "stop", 10s);
    assert(stopped && stopped->value("ok", false) && stopped->at("state") == "stopped");
    assert(gone(engine));
    assert(exit_code(owner) == 0);
    assert(c.record().at("state") == "stopped" && c.record().at("errors").empty());
    assert(!fs::exists(c.run / "session.sock"));
    // nobody answers now; a new session in the same directory starts, keeping the last record
    assert(!ss::control(c.run, "status", 1s));
    const pid_t again = c.owner();
    c.wait_state({"running"});
    assert(fs::exists(c.run / "session.previous.json"));
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(again) == 0);
}

// A run directory whose socket path is longer than sun_path (107 bytes) still serves, answers and stops: the
// address goes through a descriptor open on the directory.
void long_run_dir() {
    Case c("long-" + std::string(120, 'd'));
    assert((c.run / "session.sock").string().size() > 108);
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const auto status = ss::control(c.run, "status", 2s);
    assert(status && status->at("state") == "running" && status->at("owner_pid") == owner);
    assert(fs::exists(c.run / "session.sock"));
    const auto stopped = ss::control(c.run, "stop", 10s);
    assert(stopped && stopped->value("ok", false) && stopped->at("state") == "stopped");
    assert(exit_code(owner) == 0);
    assert(!fs::exists(c.run / "session.sock"));
}

// A run directory with any mode serves, and a leftover socket file of a crashed owner is simply replaced.
void shared_run_dir_and_stale_socket() {
    Case c("shared-dir");
    c.prepare();
    ::chmod(c.run.c_str(), 0755);
    const int fd = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    assert(fd >= 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    const int dir = ::open(c.run.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC); // test paths exceed sun_path
    assert(dir >= 0);
    const std::string via = "/proc/self/fd/" + std::to_string(dir) + "/session.sock";
    std::strncpy(a.sun_path, via.c_str(), sizeof a.sun_path - 1);
    assert(::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) == 0);
    ::close(dir);
    ::close(fd); // the file stays, nobody listens
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    assert(ss::control(c.run, "status", 2s));
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(owner) == 0);
}

void canary_fails() {
    Case c("canary");
    c.behaviour["answer"] = "Lyon, of course.";
    const pid_t owner = c.owner();
    assert(exit_code(owner) == 96);
    const Json r = c.record();
    assert(r.at("state") == "failed" && any_error_contains(r, "start canary failed") &&
           any_error_contains(r, "Lyon"));
    assert(gone(c.engine_pid()));
}

void engine_fails_to_start() {
    Case c("no-start");
    c.behaviour["exit_at_start"] = 3;
    assert(exit_code(c.owner()) == 1);
    const Json r = c.record();
    assert(r.at("state") == "failed" && any_error_contains(r, "health gate") &&
           any_error_contains(r, "exit 3"));
}

// The engine's structured host-room refusal (typed admission-refused exit, before weights) is a named resource refusal:
// plan-class exit code, no restart, the cause in the record; the owner still stops cleanly.
void engine_refuses_host_room() {
    Case c("room-refused");
    c.behaviour["exit_at_start"] = 4;
    assert(exit_code(c.owner()) == 97);
    const Json r = c.record();
    assert(r.at("state") == "failed" && any_error_contains(r, "refused its host memory plan before loading weights") &&
           any_error_contains(r, "exit 4"));
}

// A start that took its plan from the work root's store and whose engine then does not come up drops the entry, so
// the next start measures afresh; a start that measured (or came up) leaves the store alone.
void engine_refuses_the_stored_plan() {
    Case c("stored-refused");
    const fs::path entry = c.run / "stored-entry.json";
    std::ofstream(entry) << "{}\n";
    c.behaviour["exit_at_start"] = 3;
    c.prepare();   // the real plan step runs here; the stored-plan mark is set on what it produced
    c.prepared.reused_store = entry;
    assert(exit_code(c.owner()) == 1);
    assert(!fs::exists(entry));
    Case measured("measured-refused");
    const fs::path kept = measured.run / "stored-entry.json";
    std::ofstream(kept) << "{}\n";
    measured.behaviour["exit_at_start"] = 3;
    assert(exit_code(measured.owner()) == 1);
    assert(fs::exists(kept));
    // A host-room refusal keeps a stored plan that was fine: the host had less memory just now.
    Case room("room-keeps-store");
    const fs::path room_entry = room.run / "stored-entry.json";
    std::ofstream(room_entry) << "{}\n";
    room.behaviour["exit_at_start"] = 4;
    room.prepare();
    room.prepared.reused_store = room_entry;
    assert(exit_code(room.owner()) == 97);
    assert(fs::exists(room_entry));
    // So does a port somebody else holds: the engine never got as far as saying anything about the plan.
    Case busy("bind-keeps-store");
    const fs::path busy_entry = busy.run / "stored-entry.json";
    std::ofstream(busy_entry) << "{}\n";
    busy.behaviour["exit_at_start"] = 1;
    busy.behaviour["stderr_at_start"] = "E server: cannot bind 127.0.0.1:36080\n";
    busy.prepare();
    busy.prepared.reused_store = busy_entry;
    assert(exit_code(busy.owner()) == 1);
    assert(fs::exists(busy_entry));
}

// Host memory that shrank between the plan and the start: the same command serves once more and says why. The stored
// entry stays. Never twice, never for a lab run, and not under --strict-production-features.
void shrunken_host_memory_is_planned_again_in_the_same_start() {
    enum class Cause { engine_exit, owner_check };
    struct Outcome { int code; int makes; Json record; bool entry_kept; };
    const fs::path meminfo = g_host / "proc/meminfo";
    const std::string full = text(meminfo);
    const auto run = [&](const std::string& name, Cause cause, bool second_refuses, bool lab, bool strict) {
        Case first(name + "-first");
        Case second(name + "-second");
        if (cause == Cause::engine_exit) {
            first.behaviour["exit_at_start"] = 4;
            first.behaviour["stderr_at_start"] =
                "BC_SERVING_ADMISSION_REFUSAL={\"resource\":\"vram\",\"device_bdf\":\"0000:03:00.0\","
                "\"required_bytes\":2048,\"available_bytes\":1024}\n";
            if (second_refuses) second.behaviour["exit_at_start"] = 4;
        }
        second.port = first.port;
        first.prepare();
        second.prepare();
        const fs::path entry = first.run / "stored-entry.json";
        std::ofstream(entry) << "{}\n";
        first.prepared.reused_store = entry;
        const fs::path makes = first.run / "makes";
        const auto make = [&]() -> ss::Session {
            std::ofstream(makes, std::ios::app) << 'x';
            const bool again = fs::file_size(makes) > 1;
            // the plans were sealed with the host's full memory; the owner's check reads what is free now
            if (cause == Cause::owner_check)
                std::ofstream(meminfo) << (again && !second_refuses
                    ? full : std::regex_replace(full, std::regex("MemAvailable:\\s+\\d+"), "MemAvailable: 1024"));
            ss::Session s = again ? second.session : first.session;
            s.run_dir = first.run;
            s.publish_feature_states = true;
            s.strict_production_features = strict;
            s.lab_run = lab;
            s.may_measure_again = [] { return true; };
            return s;
        };
        std::cout.flush();
        const pid_t pid = ::fork();
        if (pid == 0) std::_Exit(ss::serve_measuring_again(make));
        g_owners.push_back(pid);
        if (!second_refuses && !lab && !strict) {   // strict and lab runs never start twice
            first.wait_state({"running"});
            assert(ss::control(first.run, "stop", 10s)->value("ok", false));
        }
        const int code = exit_code(pid);
        std::ofstream(meminfo) << full;
        return Outcome{code, static_cast<int>(fs::file_size(makes)), ss::read_record(first.run).value_or(Json::object()),
                       fs::exists(entry)};
    };
    const auto warned = [](const Json& record) {
        return record.contains("effective") &&
               record.at("effective").value("warnings", Json::array()).dump().find("memory: free memory changed") !=
                   std::string::npos;
    };
    for (const auto cause : {Cause::engine_exit, Cause::owner_check}) {
        const std::string name = cause == Cause::engine_exit ? "room-engine" : "room-owner";
        const auto ok = run(name, cause, false, false, false);
        assert(ok.code == 0 && ok.makes == 2 && ok.entry_kept && ok.record.at("state") == "stopped" && warned(ok.record));
        if (cause == Cause::engine_exit)
            assert(ok.record.at("effective").at("warnings").dump().find(
                       "too little vram on 0000:03:00.0: needed 2048 bytes, available 1024 bytes") != std::string::npos);
        const auto twice = run(name + "-twice", cause, true, false, false);
        assert(twice.code != 0 && twice.makes == 2 && twice.record.at("state") == "failed");
    }
    const auto lab = run("room-lab", Cause::engine_exit, false, true, false);
    assert(lab.code != 0 && lab.makes == 1 && lab.record.at("state") == "failed");
    const auto strict = run("room-strict", Cause::engine_exit, false, false, true);
    assert(strict.code != 0 && strict.makes == 1 && strict.record.at("state") == "failed" &&
           any_error_contains(strict.record, "refused its host memory plan"));
}

// A stated wait below the sum of its phases is raised to the sum and reported, not refused.
void a_short_time_limit_is_raised_to_its_phases() {
    Case c("short-limit");
    c.session.timing.detached_start_timeout = 1s;
    c.session.publish_feature_states = true;
    // the start measures and then serves: the wait has to cover both phases, not the longer one
    const auto plan = c.session.plan;
    c.session.plan = [plan](const fs::path& dir, const ss::Hooks& hooks) {
        hooks.phase.require("test.phase", true, size_t{0});
        return plan.require("test.plan", dir, hooks);
    };
    const auto both = std::chrono::duration_cast<std::chrono::seconds>(c.session.timing.measuring_total(0) +
                                                                       c.session.timing.serving_total(0));
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    assert(c.record().at("effective").at("warnings").dump().find("x-bigcherry.limits.detached-start-s is 1 s") !=
           std::string::npos);
    assert(c.record().at("start_wait_s").get<int64_t>() >= both.count());
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(owner) == 0);
}

// A stored measurement the engine's plan check refuses does not fail the start: after a clean teardown the same command
// serves once more, which measures. Never twice, and never for any other failure.
void a_refused_stored_measurement_is_measured_in_the_same_start() {
    const std::string refusal =
        "radiance: config: plan_mismatch (INVALID_ARGUMENT, 3)\n  spec.plan.engine_memory.expected.vram.statics: "
        "VRAM statics: live 11 differ from the planned 10\n";
    struct Outcome { int code; int makes; Json record, previous; bool entry_removed; };
    const auto run = [&](const std::string& name, const std::string& printed, int exit_with, bool second_refuses,
                         bool allowed, bool restore_fails) {
        Case first(name + "-first");
        Case second(name + "-second");
        first.behaviour["exit_at_start"] = exit_with;
        first.behaviour["stderr_at_start"] = printed;
        if (second_refuses) {
            second.behaviour["exit_at_start"] = exit_with;
            second.behaviour["stderr_at_start"] = printed;
        }
        second.port = first.port;
        first.prepare();
        second.prepare();
        const fs::path entry = first.run / "stored-entry.json";
        std::ofstream(entry) << "{}\n";
        first.prepared.reused_store = entry;
        if (second_refuses) second.prepared.reused_store = entry;
        const fs::path makes = first.run / "makes";
        const auto make = [&]() -> ss::Session {
            std::ofstream(makes, std::ios::app) << 'x';
            const bool again = fs::file_size(makes) > 1;
            ss::Session s = again ? second.session : first.session;
            s.run_dir = first.run;
            if (restore_fails) {
                s.power_hook.apply = [] { return bc::serving::v2::Status{}; };
                s.power_hook.restore = [] {
                    return bc::serving::v2::Status{bc::serving::v2::make_error(
                        bc::serving::v2::ConfigErrorCode::io_failure, "power", "restore failed")};
                };
            }
            s.may_measure_again = [allowed] { return allowed; };
            return s;
        };
        std::cout.flush();
        const pid_t pid = ::fork();
        if (pid == 0) std::_Exit(ss::serve_measuring_again(make));
        g_owners.push_back(pid);
        const bool serves = !second_refuses && allowed && !restore_fails && exit_with == 2 &&
                            (printed.find("plan_mismatch") != std::string::npos ||
                             printed.find("BC_CFG_PLAN_MISMATCH") != std::string::npos);
        if (serves) {
            first.wait_state({"running"});
            assert(ss::control(first.run, "stop", 10s)->value("ok", false));
        }
        const int code = exit_code(pid);
        std::ifstream previous(first.run / "session.previous.json");
        return Outcome{code, static_cast<int>(fs::file_size(makes)), ss::read_record(first.run).value_or(Json::object()),
                       previous ? Json::parse(previous) : Json::object(), !fs::exists(entry)};
    };
    const auto ok = run("remeasure", refusal, 2, false, true, false);
    assert(ok.code == 0 && ok.makes == 2 && ok.entry_removed && ok.record.at("state") == "stopped");
    assert(ok.previous.at("state") == "restarting");
    // The engine prints the typed code, not the lower-case name; the same start must still measure again.
    const auto typed = run("remeasure-typed",
                           "radiance: config: BC_CFG_PLAN_MISMATCH (RAD_E_SCHEMA, -9)\n  spec.plan.engine_memory.expected.vram."
                           "expert_ceiling: VRAM expert_ceiling: live 11 differ from the planned 10\n",
                           2, false, true, false);
    assert(typed.code == 0 && typed.makes == 2 && typed.entry_removed && typed.record.at("state") == "stopped");
    const auto twice = run("remeasure-twice", refusal, 2, true, true, false);
    assert(twice.code != 0 && twice.makes == 2 && twice.record.at("state") == "failed");
    const auto lost = run("remeasure-refused", refusal, 2, false, false, false);
    assert(lost.code != 0 && lost.makes == 1 && lost.entry_removed && lost.record.at("state") == "failed");
    const auto unrestored = run("remeasure-no-restore", refusal, 2, false, true, true);
    assert(unrestored.code != 0 && unrestored.makes == 1 && unrestored.record.at("state") == "failed");
    const auto other = run("remeasure-other-refusal", "radiance: config: invalid_value\n  x\n", 2, false, true, false);
    assert(other.code != 0 && other.makes == 1 && other.record.at("state") == "failed");
    const auto crash = run("remeasure-crash", refusal, 3, false, true, false);
    assert(crash.code != 0 && crash.makes == 1 && crash.record.at("state") == "failed");
}

// A stop sent after the first owner is gone and before the second one runs is answered by the second, which does
// nothing else: it is never reported as "no owner" while another attempt is still to come.
void a_stop_between_the_two_attempts_prevents_the_second() {
    Case first("stop-gap-first");
    Case second("stop-gap-second");
    first.behaviour["exit_at_start"] = 2;
    first.behaviour["stderr_at_start"] = "radiance: config: BC_CFG_PLAN_MISMATCH (RAD_E_SCHEMA, -9)\n  statics differ\n";
    second.port = first.port;
    first.prepare();
    second.prepare();
    const fs::path entry = first.run / "stored-entry.json";
    std::ofstream(entry) << "{}\n";
    first.prepared.reused_store = entry;
    const fs::path makes = first.run / "makes", answer = first.run / "stop-answer", planned = first.run / "planned-twice";
    const auto make = [&]() -> ss::Session {
        std::ofstream(makes, std::ios::app) << 'x';
        const bool again = fs::file_size(makes) > 1;
        ss::Session s = again ? second.session : first.session;
        s.run_dir = first.run;
        s.may_measure_again = [] { return true; };
        if (again) {
            const auto plan = s.plan;
            s.plan = [plan, planned](const fs::path& dir, const ss::Hooks& hooks) {
                std::ofstream(planned) << "planned\n";
                return plan.require("test.plan", dir, hooks);
            };
            // `stop` from another process, in the gap; it returns once an owner has answered it
            const pid_t stopper = ::fork();
            if (stopper == 0) {
                const auto reply = ss::control(first.run, "stop", 20s);
                std::ofstream(answer) << (reply ? reply->dump() : std::string("no owner"));
                std::_Exit(0);
            }
            std::this_thread::sleep_for(500ms);   // connected and queued before the second owner runs
        }
        return s;
    };
    std::cout.flush();
    const pid_t pid = ::fork();
    if (pid == 0) std::_Exit(ss::serve_measuring_again(make));
    g_owners.push_back(pid);
    assert(exit_code(pid) == 0 && fs::file_size(makes) == 2 && !fs::exists(planned));
    for (int i = 0; i < 100 && (!fs::exists(answer) || fs::file_size(answer) == 0); ++i)
        std::this_thread::sleep_for(100ms);
    std::ifstream in(answer);
    const Json reply = Json::parse(in);
    assert(reply.at("ok") == true && reply.at("state") == "stopped");
    assert(ss::read_record(first.run)->at("state") == "stopped" && !fs::exists(first.run / "session.sock"));
}

void engine_never_healthy() {
    Case c("unhealthy");
    c.behaviour["health_delay_ms"] = 60000;
    c.session.timing.health_timeout = 500ms;
    assert(exit_code(c.owner()) == 1);
    assert(any_error_contains(c.record(), "did not answer /health"));
    assert(gone(c.engine_pid()));
}

std::string gone_cause(const Json& record) {
    for (const auto& e : record.at("events"))
        if (e.at("kind") == "child_gone") return e.at("cause").get<std::string>();
    return {};
}

// RUM31: which child is blamed. The statuses are waitpid's: an exit code in the high byte, a signal in the low one.
void serving_fault_cause() {
    const auto exit_with = [](int code) { return code << 8; };
    const auto of = [](const std::vector<ss::ChildExit>& exits, int named) {
        return ss::exit_text(exits[ss::exit_cause(exits, named)]);
    };
    // A follower exits 0 first, helper 1 was killed, the engine ends by its queue fault.
    assert(of({{"helper0", exit_with(0)}, {"helper1", SIGKILL}, {"engine", exit_with(70)}}, -1) ==
           "helper 1 was killed (signal 9)");
    // An engine fault first, the helpers follow: no helper is named.
    assert(of({{"engine", exit_with(70)}, {"helper0", exit_with(0)}, {"helper1", exit_with(0)}}, -1) ==
           "the engine exited (exit 70)");
    assert(of({{"helper0", exit_with(0)}, {"engine", exit_with(70)}}, -1) == "the engine exited (exit 70)");
    // The helper the mailbox names, when nothing was killed.
    assert(of({{"helper0", exit_with(0)}, {"helper1", exit_with(0)}, {"engine", exit_with(70)}}, 1) ==
           "helper 1 exited (exit 0)");
    assert(of({{"helper0", exit_with(0)}, {"helper1", exit_with(2)}, {"engine", exit_with(70)}}, -1) ==
           "helper 1 exited (exit 2)");
    assert(of({{"engine", SIGSEGV}}, -1) == "the engine was killed (signal 11)");
    // A refusal during a step: the helper runs on and the engine traps. A killed helper still wins over it.
    const ss::Refused refused{1, -22};
    assert(ss::cause_text({{"engine", exit_with(70)}, {"helper0", exit_with(0)}}, -1, &refused) ==
           "helper 1 refused a request (status -22)");
    assert(ss::cause_text({{"helper0", SIGKILL}, {"engine", exit_with(70)}}, -1, &refused) ==
           "helper 0 was killed (signal 9)");
}

void engine_dies_while_serving() {
    Case c("dies");
    c.behaviour["die_after_ms"] = 600;
    const pid_t owner = c.owner();
    c.wait_state({"running", "failed"});
    assert(exit_code(owner) == 1);
    const Json r = c.record();
    assert(r.at("state") == "failed" && any_error_contains(r, "exited while serving") &&
           any_error_contains(r, "exit 7"));
    assert(gone_cause(r) == "the engine exited (exit 7)");
}

void engine_ignores_sigint() {
    Case c("stubborn");
    c.behaviour["ignore_sigint"] = true;
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const int engine = c.engine_pid();
    const auto t0 = std::chrono::steady_clock::now();
    const auto reply = ss::control(c.run, "stop", 10s);
    assert(reply && reply->value("ok", false)); // SIGKILL after the grace, and its exit verified
    assert(std::chrono::steady_clock::now() - t0 >= 900ms);
    assert(gone(engine) && exit_code(owner) == 0);
}

void plan_refused() {
    Case c("plan");
    c.session.plan = [](const fs::path&, const ss::Hooks&) -> ss::EngineStart {
        throw ss::PlanFailed("plan: no measured manifest (test)");
    };
    assert(exit_code(c.owner()) == 97);
    const Json r = c.record();
    assert(r.at("state") == "failed" && r.at("processes").empty() &&
           any_error_contains(r, "no measured manifest"));
}

void stop_while_waiting_for_health() {
    Case c("stop-early");
    c.behaviour["health_delay_ms"] = 60000;
    c.session.timing.health_timeout = 60s;
    const pid_t owner = c.owner();
    c.wait_state({"started"});
    const int engine = c.engine_pid();
    const auto reply = ss::control(c.run, "stop", 10s);
    assert(reply && reply->value("ok", false));
    assert(gone(engine) && exit_code(owner) == 0 && c.record().at("state") == "stopped");
}

void stop_during_plan() {
    // a long plan step (a measuring start) waits through the owner, so a stop request ends it
    Case c("stop-plan");
    c.session.plan = [](const fs::path&, const ss::Hooks& h) -> ss::EngineStart {
        while (true) {
            auto result = h.wait.invoke("session.test.wait", 50ms);
            assert(result);
            if (!result.value())
                break;
        }
        throw ss::PlanStopped("plan: stopped while measuring");
    };
    const pid_t owner = c.owner();
    c.wait_state({"planning"});
    assert(ss::control(c.run, "status", 2s)->at("state") == "planning");
    const auto reply = ss::control(c.run, "stop", 10s);
    assert(reply && reply->value("ok", false));
    assert(exit_code(owner) == 0 && c.record().at("state") == "stopped" &&
           c.record().at("errors").empty());
    assert(c.record().at("processes").empty());
}

void signal_stops() {
    Case c("signal");
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const int engine = c.engine_pid();
    ::kill(owner, SIGTERM);
    assert(exit_code(owner) == 0);
    assert(gone(engine));
    const Json r = c.record();
    assert(r.at("state") == "stopped");
    bool by_signal = false;
    for (const auto& e : r.at("events"))
        if (e.at("kind") == "stop_requested")
            by_signal = e.at("by") == "signal 15";
    assert(by_signal);
}

void unknown_command_and_no_owner() {
    Case c("control");
    assert(!ss::control(c.run, "status", 500ms)); // nothing there: no owner answers
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const auto r = ss::control(c.run, "restart", 2s);
    assert(r && !r->value("ok", true));
    assert(c.record().at("state") == "running");
    ss::control(c.run, "stop", 10s);
    assert(exit_code(owner) == 0);
}

void spawn_and_environment() {
    // exec failure is the caller's error, not a silent child
    bool threw = false;
    try {
        ss::spawn({"/nonexistent/engine"}, {}, g_root / "spawn.log");
    } catch (const std::runtime_error& e) {
        threw = std::string(e.what()).find("/nonexistent/engine") != std::string::npos;
    }
    assert(threw);
    // the start gate: the child runs nothing until it is recorded, and nothing at all when recording fails
    {
        const fs::path ran = g_root / "gate-ran";
        bool ran_before_recorded = true;
        const pid_t pid = ss::spawn({"/bin/sh", "-c", "touch " + ran.string()}, {{"PATH", "/bin:/usr/bin"}},
                                    g_root / "spawn.log", [&](pid_t) {
                                        std::this_thread::sleep_for(200ms);
                                        ran_before_recorded = fs::exists(ran);
                                    });
        int st = 0;
        ::waitpid(pid, &st, 0);
        assert(!ran_before_recorded && fs::exists(ran));
        const fs::path never = g_root / "gate-never";
        bool refused = false;
        try {
            ss::spawn({"/bin/sh", "-c", "touch " + never.string()}, {{"PATH", "/bin:/usr/bin"}},
                      g_root / "spawn.log", [](pid_t) { throw std::runtime_error("record failed"); });
        } catch (const std::runtime_error& e) {
            refused = std::string(e.what()).find("record failed") != std::string::npos;
        }
        std::this_thread::sleep_for(200ms);
        assert(refused && !fs::exists(never));
        for (bool foreign : {false, true}) {
            const fs::path forbidden = g_root / (foreign ? "nonstd-gate" : "std-gate");
            bool typed = false;
            try {
                ss::spawn(
                    {"/bin/sh", "-c", "touch " + forbidden.string()}, {{"PATH", "/bin:/usr/bin"}},
                    g_root / "spawn.log", [foreign](pid_t) {
                        if (foreign)
                            throw 17; // NOLINT(bugprone-std-exception-baseclass): deliberate nonstandard throw
                        throw std::runtime_error("recording callback failure");
                    });
            } catch (const bc::serving::callback::Failure& err) {
                typed = err.error().code == bc::serving::v2::ConfigErrorCode::io_failure;
            }
            assert(typed && !fs::exists(forbidden));
        }
        // A retained root descriptor pins the child cwd even if its pathname is replaced after registration.
        // Output paths remain absolute in the owner's attempt directory, and the root descriptor is CLOEXEC.
        {
            const fs::path root = g_root / "native-execution-root";
            const fs::path moved = g_root / "native-execution-root-moved";
            const fs::path attempt = g_root / "native-attempt";
            fs::create_directories(root);
            fs::create_directories(attempt);
            std::ofstream(root / "identity") << "original";
            const int root_fd = ::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            assert(root_fd >= 3);
            const fs::path owner_cwd = fs::current_path();
            const fs::path cwd_output = attempt / "child-cwd";
            const fs::path plan_output = attempt / "plan.json";
            const fs::path ranks_output = attempt / "rank-demand.json";
            const std::string command =
                "pwd > \"$CWD_OUTPUT\" && test \"$(cat identity)\" = original && "
                "touch child-ran && printf plan > \"$PLAN_OUTPUT\" && "
                "printf ranks > \"$RANKS_OUTPUT\" && "
                "test ! -e \"/proc/self/fd/$ROOT_FD\"";
            bool moved_before_child = false;
            const pid_t pid = ss::spawn(
                {"/bin/sh", "-c", command},
                {{"PATH", "/bin:/usr/bin"}, {"CWD_OUTPUT", cwd_output.string()},
                 {"PLAN_OUTPUT", plan_output.string()}, {"RANKS_OUTPUT", ranks_output.string()},
                 {"ROOT_FD", std::to_string(root_fd)}},
                g_root / "spawn.log",
                [&](pid_t) {
                    fs::rename(root, moved);
                    fs::create_directories(root);
                    std::ofstream(root / "identity") << "replacement";
                    moved_before_child = true;
                }, -1, root_fd);
            int st = 0;
            assert(::waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0);
            assert(moved_before_child && fs::current_path() == owner_cwd);
            std::ifstream cwd_in(cwd_output);
            std::string child_cwd;
            std::getline(cwd_in, child_cwd);
            assert(fs::path(child_cwd) == moved && fs::exists(moved / "child-ran"));
            assert(!fs::exists(root / "child-ran"));
            std::ifstream plan_in(plan_output), ranks_in(ranks_output);
            std::string plan_text, ranks_text;
            plan_in >> plan_text;
            ranks_in >> ranks_text;
            assert(plan_text == "plan" && ranks_text == "ranks");
            ::close(root_fd);
        }
        // a writer that exits at once is registered before it can exit (the gate), so registration never
        // fails
        std::vector<pid_t> seen;
        ss::Hooks quick;
        quick.wait = [](std::chrono::milliseconds) { return true; };
        quick.started = [&](ss::ChildKind, const std::string&, pid_t registered_pid, const fs::path&) {
            std::this_thread::sleep_for(100ms);
            seen.push_back(registered_pid);
            assert(ss::start_time(registered_pid)); // still waiting at the gate: alive, not a zombie
        };
        assert(ss::run_to_completion({"/bin/true"}, {}, quick).exit == 0 && seen.size() == 1);
    }
    // a manifest write is waited for through the owner: output kept, and a stop request ends a slow one at once
    std::vector<pid_t> registered, verified;
    ss::Hooks hooks;
    hooks.wait = [](std::chrono::milliseconds) { return true; };
    hooks.started = [&](ss::ChildKind, const std::string& role, pid_t pid, const fs::path&) {
        assert(role == "native config inspector");
        registered.push_back(pid);
    };
    hooks.ended = [&](pid_t pid) { verified.push_back(pid); };
    const auto echoed =
        ss::run_to_completion({"/bin/sh", "-c", "echo out; echo err >&2; exit 3"}, {{"PATH", "/bin"}}, hooks);
    assert(echoed.exit == 3 && echoed.out == "out\n" && echoed.err == "err\n");
    assert(registered.size() == 1 && registered == verified); // registered with the owner, its exit verified
    for (bool foreign : {false, true}) {
        ss::Hooks bad = hooks;
        bad.wait = [foreign](std::chrono::milliseconds) -> bool {
            if (foreign)
                throw 17; // NOLINT(bugprone-std-exception-baseclass): deliberate nonstandard throw
            throw std::runtime_error("wait exception");
        };
        bool typed = false;
        const auto before = verified.size();
        try {
            ss::run_to_completion({"/bin/sleep", "30"}, {}, bad);
        } catch (const bc::serving::callback::Failure& err) {
            typed = err.error().code == bc::serving::v2::ConfigErrorCode::io_failure;
        }
        assert(typed && verified.size() == before + 1);

        bad = hooks;
        pid_t just_spawned = -1;
        bad.started = [&](ss::ChildKind, const std::string&, pid_t pid, const fs::path&) {
            just_spawned = pid;
            if (foreign)
                throw 17; // NOLINT(bugprone-std-exception-baseclass): deliberate nonstandard throw
            throw std::runtime_error("started exception");
        };
        typed = false;
        try {
            ss::run_to_completion({"/bin/true"}, {}, bad);
        } catch (const bc::serving::callback::Failure& err) {
            typed = err.error().code == bc::serving::v2::ConfigErrorCode::io_failure;
        }
        assert(typed && just_spawned > 0 && !ss::running(just_spawned));

        bad = hooks;
        bad.ended = [foreign](pid_t) {
            if (foreign)
                throw 17; // NOLINT(bugprone-std-exception-baseclass): deliberate nonstandard throw
            throw std::runtime_error("ended exception");
        };
        typed = false;
        try {
            ss::run_to_completion({"/bin/true"}, {}, bad);
        } catch (const bc::serving::callback::Failure& err) {
            typed = err.error().code == bc::serving::v2::ConfigErrorCode::io_failure;
        }
        assert(typed);
    }
    const size_t extra_verified = verified.size() - 1U;
    int waits = 0;
    hooks.wait = [&](std::chrono::milliseconds) { return ++waits < 3; };
    const auto t0 = std::chrono::steady_clock::now();
    bool stopped = false;
    try {
        ss::run_to_completion({"/bin/sleep", "30"}, {}, hooks);
    } catch (const ss::PlanFailed&) {
        stopped = true;
    }
    assert(stopped && waits == 3 && std::chrono::steady_clock::now() - t0 < 5s &&
           verified.size() == 2U + extra_verified);
    // a writer that leaves a descendant ignoring SIGTERM: its whole group goes (SIGKILL after the grace) before
    // it returns
    const fs::path child_pid = g_root / "writer-descendant.pid";
    waits = 0;
    hooks.wait = [&](std::chrono::milliseconds d) {
        std::this_thread::sleep_for(d);
        return ++waits < 5;
    };
    stopped = false;
    try {
        ss::run_to_completion(
            {"/bin/sh", "-c", "trap '' TERM INT; /bin/sleep 60 & echo $! > " + child_pid.string() + "; wait"},
            {{"PATH", "/bin"}}, hooks);
    } catch (const ss::PlanFailed&) {
        stopped = true;
    }
    assert(stopped && verified.size() == 3U + extra_verified && gone(std::stoi(text(child_pid))));
    char a[] = "PATH=/bin", b[] = "RAD_X=1", c[] = "BC_Y=2", d[] = "ROCR_VISIBLE_DEVICES=1", e[] = "HOME=/h";
    char f[] = "RADIANCE_TUNE=unmanaged", g[] = "RADIANCE_KERNELS=unmanaged";
    char h[] = "RADIANCE_HOME=/unmanaged", i[] = "RADIANCE_OP_ORACLE=unmanaged";
    char* inherited[] = {a, b, c, d, e, f, g, h, i, nullptr};
    const auto env = ss::child_environment(inherited, {{"ROCR_VISIBLE_DEVICES", "4"}, {"RADIANCE_HOME", "/managed"}});
    assert(env == (ss::Env{{"PATH", "/bin"}, {"HOME", "/h"}, {"ROCR_VISIBLE_DEVICES", "4"},
                           {"RADIANCE_HOME", "/managed"}}));
}

void start_detached_runs_and_stops() {
    // `start`: the owner detached; returns once running, and `stop` ends it through the socket
    Case c("detached");
    // the detached owner is this test binary in its owner mode (main below), as `bc-serve start` re-runs
    // `serve`
    const std::vector<std::string> self = {fs::read_symlink("/proc/self/exe").string(), "--owner",
                                           c.run.string(), std::to_string(c.port), g_host.string(), "{}"};
    assert(ss::start_detached(self, c.run, 60s) == 0);
    const auto status = ss::control(c.run, "status", 2s);
    assert(status && status->at("state") == "running");
    const int owner = status->at("owner_pid");
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    // (the detached owner is this test's child, as it is the `start` process's until that returns: reap it)
    for (int i = 0; i < 200 && ss::running(owner); ++i)
        std::this_thread::sleep_for(20ms);
    assert(!ss::running(owner) && gone(owner));
    // a start whose session fails reports the failure
    Case f("detached-fail");
    assert(ss::start_detached({self[0], "--owner", f.run.string(), std::to_string(f.port), g_host.string(),
                               Json({{"exit_at_start", 3}}).dump()},
                              f.run, 60s) == 1);
}

void descendant_outliving_the_engine() {
    // the engine exits on SIGINT but a process it forked ignores it: stop is not done until the whole group is
    // gone
    Case c("descendant");
    c.behaviour["descendant"] = (c.run / "descendant.pid").string();
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const int descendant = std::stoi(text(c.run / "descendant.pid"));
    assert(!gone(descendant) && ::getpgid(descendant) == c.engine_pid());
    const auto reply = ss::control(c.run, "stop", 10s);
    assert(reply && reply->value("ok", false));
    for (int i = 0; i < 100 && !gone(descendant); ++i)
        std::this_thread::sleep_for(20ms);
    assert(gone(descendant) && exit_code(owner) == 0);
}

void inherited_descriptor_not_passed() {
    // a descriptor the owner holds without close-on-exec never reaches the engine
    Case c("fds");
    const fs::path sentinel = c.run / "sentinel.txt";
    const int fd = ::open(sentinel.c_str(), O_WRONLY | O_CREAT, 0600); // inheritable on purpose
    assert(fd > 2);
    c.behaviour["fd_dump"] = (c.run / "engine.fds").string();
    const pid_t owner = c.owner();
    ::close(fd);
    c.wait_state({"running"});
    const std::string fds = text(c.run / "engine.fds");
    assert(!fds.empty() && fds.find("sentinel.txt") == std::string::npos &&
           fds.find("session.lock") == std::string::npos && fds.find("session.sock") == std::string::npos);
    ss::control(c.run, "stop", 10s);
    assert(exit_code(owner) == 0);
}

void owner_killed_fails_closed() {
    // an owner killed with SIGKILL leaves its engine: stop says so (fails), status warns, a new owner refuses
    // the cards
    Case c("killed");
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const int engine = c.engine_pid();
    ::kill(owner, SIGKILL);
    exit_code(owner);
    assert(!gone(engine) && !ss::control(c.run, "status", 1s));
    const auto alive = ss::alive_recorded(c.record());
    assert(alive.size() == 1 && alive[0].at("pid") == engine);
    Case next("killed-next");
    next.session.run_dir = c.run;
    bool planned = false;
    next.session.plan = [&](const fs::path&, const ss::Hooks&) -> ss::EngineStart {
        planned = true;
        return {};
    };
    assert(exit_code(next.owner()) == 98 && !planned);
    // its leader gone, a process left in its group still counts (a descendant the engine forked)
    ::kill(-engine, SIGKILL);
    for (int i = 0; i < 100 && !gone(engine); ++i)
        std::this_thread::sleep_for(20ms);
    {
        Case d("descendant-left");
        d.behaviour["descendant"] = (d.run / "descendant.pid").string();
        const pid_t o = d.owner();
        d.wait_state({"running"});
        const int leader = d.engine_pid();
        const int descendant = std::stoi(text(d.run / "descendant.pid"));
        ::kill(o, SIGKILL);
        exit_code(o);
        ::kill(leader, SIGKILL); // the leader only: the descendant stays in its group
        for (int i = 0; i < 100 && !gone(leader); ++i)
            std::this_thread::sleep_for(20ms);
        assert(gone(leader) && !gone(descendant));
        const auto left = ss::alive_recorded(d.record());
        assert(left.size() == 1 && left[0].at("pid") == leader);
        ::kill(descendant, SIGKILL);
        for (int i = 0; i < 100 && !gone(descendant); ++i)
            std::this_thread::sleep_for(20ms);
        assert(ss::alive_recorded(d.record()).empty());
    }
    for (int i = 0; i < 100 && !gone(engine); ++i)
        std::this_thread::sleep_for(20ms);
    assert(ss::alive_recorded(c.record()).empty());
    Case after("killed-after");
    after.session.run_dir = after.run = c.run;
    after.port = c.port;
    const pid_t again = after.owner();
    for (int i = 0; i < 500 && !(after.record().value("owner_pid", 0) == again &&
                                 after.record().value("state", "") == "running");
         ++i)
        std::this_thread::sleep_for(20ms); // the killed owner's record says running too: wait for this owner's
    assert(after.record().value("owner_pid", 0) == again);
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(again) == 0);
}

void injected_owner_plan_exception() {
    for (bool foreign : {false, true}) {
        Case c(foreign ? "nonstandard-plan" : "standard-plan");
        c.session.plan = [foreign](const fs::path&, const ss::Hooks&) -> ss::EngineStart {
            if (foreign)
                throw 17; // NOLINT(bugprone-std-exception-baseclass): deliberate nonstandard throw
            throw std::runtime_error("injected plan exception");
        };
        assert(exit_code(c.owner()) != 0);
        const auto record = c.record();
        assert(record.value("state", "") == "failed");
        assert(any_error_contains(record, "session.plan"));
        assert(record.value("processes", Json::array()).empty());
    }
}

void no_record_no_session() {
    // the record cannot be written at all: no session starts (nothing could find its processes later)
    Case c("no-record");
    fs::create_directories(c.run /
                           "session.json.tmp"); // the atomic write's temporary is a directory: writes fail
    assert(exit_code(c.owner()) == 1 && !fs::exists(c.run / "session.json"));
    for (const auto& e : fs::directory_iterator(c.run))
        assert(e.path().filename().string().rfind("engine-", 0) != 0);
}

void unwritable_record_still_stops() {
    // A live engine is still reaped, and power restored only after verified exit, even when
    // the terminal event cannot be made durable. The owner must not acknowledge success.
    Case c("readonly");
    const fs::path marker = c.run.parent_path() / (c.run.filename().string() + "-power.marker");
    const fs::path restored = c.run.parent_path() / (c.run.filename().string() + "-restored.txt");
    c.session.power_hook.apply = [marker]() -> bc::serving::v2::Status {
        std::ofstream(marker) << "applied";
        return std::nullopt;
    };
    c.session.power_hook.restore = [marker, restored, &c]() -> bc::serving::v2::Status {
        const int pid = c.engine_pid();
        std::ofstream(restored) << (gone(pid) ? "verified" : "live") << '\n';
        fs::remove(marker);
        return std::nullopt;
    };
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const int engine = c.engine_pid();
    assert(engine > 0 && fs::exists(marker));
    // The atomic record writer opens this temporary path before rename. A directory
    // cannot be opened for writing even by root (unlike a chmod-protected run dir).
    const fs::path blocked_tmp = c.run / "session.json.tmp";
    if (!fs::create_directory(blocked_tmp))
        throw std::runtime_error("cannot install atomic record write failure");
    const int probe = ::open(blocked_tmp.c_str(), O_WRONLY | O_TRUNC);
    if (probe >= 0)
        ::close(probe);
    assert(probe == -1 && errno == EISDIR);
    const auto reply = ss::control(c.run, "stop", 10s);
    const int result = exit_code(owner);
    assert(gone(engine) && !fs::exists(marker) && text(restored) == "verified\n");
    assert(result != 0 && reply && !reply->value("ok", true));
    assert(reply->value("state", "") == "failed");
    assert(reply->value("error", "").find("persist") != std::string::npos);
    const Json durable = c.record();
    assert(durable.value("state", "") == "running");
    for (const auto& e : durable.at("events"))
        assert(e.at("kind") != "stopped");
}

// Port of Python supervisor order, helper readiness and failure cases (all card-free).
// The calibration ingest is off by default, and enabled it can never fail serving: the fake manifest here is not a strict
// serving manifest, so the owner cannot name an identity to store under; it warns and keeps serving.
void calibration_ingest_never_fails_serving() {
    // A serving start carries neither calibration value: only `bc-serve calibrate` sets them (main.cpp).
    assert(ss::Session{}.calibration_ingest_store.empty());
    assert(!ss::EnginePlanInputs{}.auto_calibrate);
    for (const bool enabled : {false, true}) {
        Case c(enabled ? "calibration-ingest-on" : "calibration-ingest-off");
        c.helpers = 1;
        c.capture_owner_log = true;
        const fs::path store = c.run / "calibration.toml";
        if (enabled) c.session.calibration_ingest_store = store;
        c.owner();
        c.wait_state({"running"});
        // The helper's marker arrives while serving: nothing is stored and nothing fails.
        const Json r = c.record();
        for (const auto& p : r.at("processes"))
            if (p.at("role") == "helper0")
                std::ofstream(p.at("log").get<std::string>(), std::ios::app) << "RHP16_CALIBRATION_JSON {}\n";
        std::this_thread::sleep_for(600ms);
        const auto reply = ss::control(c.run, "status", 2s);
        assert(reply && reply->at("state") == "running");
        for (const auto& e : c.record().at("events"))
            assert(e.at("kind") != "calibration_ingest" && e.at("kind") != "calibration_watch");
        assert(!fs::exists(store));
        if (enabled)
            assert(text(c.run / "owner.log").find("calibration ingest not watching") != std::string::npos);
        else
            assert(text(c.run / "owner.log").find("calibration ingest") == std::string::npos);
        assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    }
}

void helpers_order_and_killed() {
    Case c("helper-order");
    c.helpers = 2;
    c.behaviour["helpers"] = {
        {"helper0", {{"ready_delay_ms", 250}, {"env_dump", (c.run / "h0.env").string()}}},
        {"helper1", {{"ready_delay_ms", 100}, {"env_dump", (c.run / "h1.env").string()}}},
    };
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const Json r = c.record();
    std::vector<std::string> events;
    std::vector<std::string> roles;
    for (const auto& e : r.at("events")) {
        const std::string kind = e.at("kind");
        if (kind == "started" || kind == "ready")
            events.push_back(kind + ":" + e.at("role").get<std::string>());
    }
    assert((events == std::vector<std::string>{"started:helper0", "ready:helper0", "started:helper1",
                                               "ready:helper1", "started:engine"}));
    for (const auto& p : r.at("processes"))
        roles.push_back(p.at("role").get<std::string>());
    assert((roles == std::vector<std::string>{"helper0", "helper1", "engine"}));
    const std::string env = text(c.run / "h1.env");
    assert(env.find("ROCR_VISIBLE_DEVICES=7\n") != std::string::npos &&
           env.find("HIP_VISIBLE_DEVICES=0\n") != std::string::npos);
    for (const auto& p : r.at("processes"))
        assert(!gone(p.at("pid")));
    // Kill helper 0: the owner must stop the engine and every other helper, in reverse start order.
    ::kill(r.at("processes").at(0).at("pid").get<int>(), SIGKILL);
    assert(exit_code(owner) == 1);
    const Json stopped = c.record();
    assert(stopped.at("state") == "failed" && any_error_contains(stopped, "helper0"));
    assert(gone_cause(stopped) == "helper 0 was killed (signal 9)");
    for (const auto& p : stopped.at("processes"))
        assert(gone(p.at("pid")));
}

void helper_failure_unwinds() {
    for (const auto& which : {"helper0", "helper1"}) {
        Case c(std::string("helper-fail-") + which);
        c.helpers = 2;
        c.behaviour["helpers"] = {{which, {{"exit_at_start", 23}}}};
        assert(exit_code(c.owner()) == 1);
        const Json r = c.record();
        assert(r.at("state") == "failed" && any_error_contains(r, which));
        for (const auto& p : r.at("processes"))
            assert(gone(p.at("pid")));
        for (const auto& p : r.at("processes"))
            assert(p.at("role") != "engine");
    }
    Case blocked("helper-timeout");
    blocked.helpers = 1;
    blocked.behaviour["helpers"] = {{"helper0", {{"never_ready", true}}}};
    blocked.session.timing.helper_timeout = 250ms;
    assert(exit_code(blocked.owner()) == 1);
    assert(any_error_contains(blocked.record(), "not ready"));
    const Json blocked_record = blocked.record();
    for (const auto& p : blocked_record.at("processes"))
        assert(gone(p.at("pid")));
    // A waiting-for-maps message is a valid helper readiness gate.
    Case waiting("helper-waiting-for-maps");
    waiting.helpers = 1;
    waiting.behaviour["helpers"] = {{"helper0", {{"waiting_for_maps", true}}}};
    const auto owner = waiting.owner();
    waiting.wait_state({"running"});
    const auto stop_reply = ss::control(waiting.run, "stop", 10s);
    assert(stop_reply.has_value() && stop_reply->value("ok", false));
    assert(exit_code(owner) == 0);
}

std::string fake_segment(int index) {
    return "/r3-serve-test-" + std::to_string(::getpid()) + "-" + std::to_string(index);
}
bool segment_exists(const std::string& name) {
    const int fd = ::shm_open(name.c_str(), O_RDONLY | O_CLOEXEC, 0);
    if (fd < 0)
        return false;
    struct stat st{};
    const bool good = ::fstat(fd, &st) == 0 && st.st_size > 0;
    ::close(fd);
    return good;
}
void helper_shared_segment_gate() {
    Case c("helper-shm");
    c.helpers = 2;
    c.behaviour["shm"] = fake_segment(g_case);
    const std::string name = c.behaviour.at("shm");
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    assert(segment_exists(name));
    const auto stop_reply = ss::control(c.run, "stop", 10s);
    assert(stop_reply.has_value() && stop_reply->value("ok", false));
    assert(exit_code(owner) == 0);
    assert(!segment_exists(name));
    assert(c.record().at("handoff_shm") == name);

    Case missing("helper-no-segment");
    missing.helpers = 1;
    missing.behaviour["shm"] = fake_segment(g_case);
    missing.behaviour["helpers"] = {{"helper0", {{"no_shm", true}}}};
    assert(exit_code(missing.owner()) == 97); // missing segment is a PlanFailed (pre-engine admission)
    assert(any_error_contains(missing.record(), "shared segment"));
    const Json missing_record = missing.record();
    for (const auto& p : missing_record.at("processes")) {
        assert(gone(p.at("pid")));
        assert(p.at("role") != "engine");
    }

    // A worker SIGKILL skips its own unlink. The owner may retire only its
    // UUID-named segment and only after all helper/engine groups exited.
    Case killed("helper-shm-killed");
    killed.helpers = 2;
    killed.behaviour["shm"] = fake_segment(g_case);
    const std::string leftover = killed.behaviour.at("shm");
    const pid_t stopped = killed.owner();
    killed.wait_state({"running"});
    const Json r = killed.record();
    assert(segment_exists(leftover));
    ::kill(r.at("processes")[0].at("pid").get<pid_t>(), SIGKILL);
    assert(exit_code(stopped) == 1);
    assert(!segment_exists(leftover));
    const Json killed_record = killed.record();
    for (const auto& p : killed_record.at("processes"))
        assert(gone(p.at("pid")));
}

// RUM31: the engine ends over a status a helper wrote; the owner finds it in the mailbox and names that helper.
// `corrupt`: a lane view that points outside the segment, so nothing of the request is read or named.
void refused_request_case(bool corrupt) {
    namespace shm = r3::moe_shm;
    Case c(corrupt ? "helper-refusal-corrupt" : "helper-refusal");
    c.helpers = 2;
    c.behaviour["shm"] = fake_segment(g_case);
    const std::string name = c.behaviour.at("shm");
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const shm::LayoutShape shape{128, 2, 3, 8, 128, 64};
    const shm::Topology topology{2, 1};
    shm::v26::Layout layout{};
    assert(shm::v26::layout_for(shape, 2, topology, &layout) == shm::v26::Refusal::None);
    const int fd = ::shm_open(name.c_str(), O_RDWR | O_CLOEXEC, 0);
    assert(fd >= 0 && ::ftruncate(fd, off_t(layout.bytes)) == 0);
    void* map = ::mmap(nullptr, size_t(layout.bytes), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    assert(map != MAP_FAILED);
    assert(shm::v26::init(map, size_t(layout.bytes), shape, 2, topology, 0x1234) == shm::v26::Refusal::None);
    auto* h = static_cast<shm::Header*>(map);
    const uint32_t lane = shm::lane_of(shm::slot_of(1, 0, 1), shm::kSmallClasses, h->counts.slots);
    shm::lane_request(map, lane, 1)->status = -22;
    h->lane[lane].request_sequence = 1;
    h->lane[lane].done_sequence = 1;
    shm::v26::publish(h);
    if (corrupt) h->lane.relative = uint64_t(1) << 40;
    ::munmap(map, size_t(layout.bytes));
    ::kill(c.engine_pid(), SIGKILL);
    assert(exit_code(owner) == 1);
    assert((gone_cause(c.record()) == "helper 1 refused a request (status -22)") == !corrupt);
}

void refused_request_is_named() {
    refused_request_case(false);
    refused_request_case(true);
}

// ENG29 S5: a helper inside the engine has no exit of its own. The mailbox names it, and the owner names its card.
void runner_that_ends_the_engine_is_named() {
    namespace shm = r3::moe_shm;
    Case c("runner-fault");
    c.behaviour["shm"] = fake_segment(g_case);
    const std::string name = c.behaviour.at("shm");
    c.prepare();
    c.prepared.runner_cards = {"0000:03:00.0", "0000:06:00.0"};
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const int fd = ::shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    assert(fd >= 0 && ::ftruncate(fd, off_t(sizeof(shm::Header))) == 0);
    void* map = ::mmap(nullptr, sizeof(shm::Header), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    assert(map != MAP_FAILED);
    auto* h = static_cast<shm::Header*>(map);
    h->magic = shm::kMagic;
    h->version = shm::kVersion;
    shm::raise_fault(h, shm::fault_by_helper(1));
    ::munmap(map, sizeof(shm::Header));
    ::kill(c.engine_pid(), SIGKILL);
    assert(exit_code(owner) == 1);
    assert(gone_cause(c.record()) == "helper 1 (card 0000:06:00.0) failed and the engine stopped with it");
    assert(!segment_exists(name));   // the owner removes what the runner leaves
}

void callback_nonstandard_regression() {
    Case c("nonstandard-apply");
    const auto marker = c.run / "control";
    c.session.power_hook.apply = [marker]() -> bc::serving::v2::Status {
        std::ofstream(marker) << "changed";
        throw 17; // NOLINT(bugprone-std-exception-baseclass)
    };
    c.session.power_hook.restore = [marker]() -> bc::serving::v2::Status {
        fs::remove(marker);
        return std::nullopt;
    };
    const pid_t owner = c.owner();
    assert(exit_code(owner) != 0);
    const Json record = c.record();
    assert(record.value("state", "") == "failed" && !fs::exists(marker) &&
           any_error_contains(record, "callback"));
}

// No raw function escapes the typed wrapper; attempting direct invocation does
// not compile, even from a function taking a mutable Session or Hooks.
using ReturnedStatus = decltype([]() -> bc::serving::v2::Status { return std::nullopt; });
static_assert(!std::is_constructible_v<ss::Callback<void()>, ReturnedStatus>);
static_assert(!std::is_assignable_v<ss::Callback<void()>&, ReturnedStatus>);
static_assert(!std::is_constructible_v<ss::Callback<void()>, decltype([]() -> int { return 3; })>);
static_assert(std::is_constructible_v<ss::Callback<bc::serving::v2::Status()>, ReturnedStatus>);
static_assert(!std::is_invocable_v<ss::Callback<void()>&>);
static_assert(!std::is_invocable_v<ss::Wait&, std::chrono::milliseconds>);

struct UnusualCallbackException {};
enum class ThrowKind : uint8_t { standard, custom, integer };
[[noreturn]] void injected_throw(ThrowKind kind) {
    switch (kind) {
    case ThrowKind::standard:
        throw std::runtime_error("standard injected exception");
    case ThrowKind::custom:
        throw UnusualCallbackException{}; // NOLINT(bugprone-std-exception-baseclass)
    case ThrowKind::integer:
        throw 17; // NOLINT(bugprone-std-exception-baseclass)
    }
    std::abort();
}

void callback_exception_matrix() {
    for (const ThrowKind kind : {ThrowKind::standard, ThrowKind::custom, ThrowKind::integer}) {
        // Each callable kind reports the same typed error rather than leaking
        // an exception, including a custom type and an int.
        ss::Wait wait = [kind](std::chrono::milliseconds) -> bool { injected_throw(kind); };
        const auto waited = wait.invoke("session.test.wait", 1ms);
        assert(!waited && waited.error().code == bc::serving::v2::ConfigErrorCode::io_failure);
        ss::Hooks hooks;
        hooks.started = [kind](ss::ChildKind, const std::string&, pid_t, const fs::path&) {
            injected_throw(kind);
        };
        hooks.ended = [kind](pid_t) { injected_throw(kind); };
        hooks.selected_segment = [kind](const std::string&) { injected_throw(kind); };
        assert(hooks.started.invoke("session.test.started", ss::ChildKind::measuring_engine, "measuring", 1,
                                    fs::path("fake")));
        assert(hooks.ended.invoke("session.test.ended", 1));
        assert(hooks.selected_segment.invoke("session.test.selected_segment", "/r3-serve-injected"));

        // All owner-stage exit paths must reach the final journal and restore
        // once, including an apply that changed a control before throwing.
        for (const std::string stage : {"apply", "plan", "restore"}) {
            Case c("callback-" + stage);
            const fs::path marker = c.run / "power.journal";
            const fs::path count = c.run / "restore.count";
            const fs::path rd = c.run;
            c.session.power_hook.apply = [marker, stage, kind]() -> bc::serving::v2::Status {
                std::ofstream(marker) << "unresolved";
                if (stage == "apply")
                    injected_throw(kind);
                return std::nullopt;
            };
            c.session.power_hook.restore = [marker, count, rd, stage, kind]() -> bc::serving::v2::Status {
                const Json record = ss::read_record(rd).value_or(Json::object());
                for (const auto& child : record.value("processes", Json::array()))
                    assert(gone(child.at("pid").get<pid_t>())); // exit verified BEFORE restore
                std::ofstream(count, std::ios::app) << "r";
                if (stage == "restore")
                    injected_throw(kind);
                fs::remove(marker); // simulated successful journal resolution
                return std::nullopt;
            };
            if (stage == "plan") {
                const auto original = c.session.plan;
                c.session.plan = [original, kind](const fs::path& run, const ss::Hooks& h) -> ss::EngineStart {
                    const auto start = original.invoke("session.test.plan", run, h);
                    if (!start)
                        throw ss::PlanFailed(start.error().message);
                    const fs::path log = run / "measuring-injected.log";
                    const pid_t child = ss::spawn({"/bin/sleep", "30"}, {}, log, [&](pid_t pid) {
                        if (h.started) {
                            const auto result = h.started.invoke(
                                "session.test.started", ss::ChildKind::measuring_engine, "measuring", pid, log);
                            if (result)
                                throw ss::PlanFailed(result->message);
                        }
                    });
                    std::ofstream(run / "measuring.pid") << child;
                    injected_throw(kind);
                };
            }
            const pid_t owner = c.owner();
            if (stage == "restore") {
                c.wait_state({"running"});
                const auto stopped = ss::control(c.run, "stop", 10s);
                assert(stopped && !stopped->value("ok", true));
            }
            assert(exit_code(owner) != 0);
            const Json record = c.record();
            assert(record.value("state", "") == "failed" && any_error_contains(record, "callback"));
            std::ifstream restored(count);
            std::string restore_count;
            std::getline(restored, restore_count);
            assert(restore_count == "r");                       // never twice, even when restore itself throws
            assert(fs::exists(marker) == (stage == "restore")); // retain unresolved journal on restore failure
            for (const auto& child : record.value("processes", Json::array())) {
                assert(child.value("exited", false));
                assert(gone(child.at("pid").get<pid_t>()));
            }
            if (stage == "plan") {
                pid_t pid = 0;
                std::ifstream(c.run / "measuring.pid") >> pid;
                assert(pid > 0 && gone(pid));
            }
        }

        // Actual process registration, wait and exit-notification callback sites.
        // A failing registration keeps the pre-exec gate shut; a failing wait
        // stops the live process; an exit notification is after verified reap.
        for (const std::string stage : {"started", "wait", "ended"}) {
            ss::Hooks h;
            pid_t child = 0;
            h.started = [&](ss::ChildKind, const std::string&, pid_t pid, const fs::path&) {
                child = pid;
                if (stage == "started")
                    injected_throw(kind);
            };
            h.wait = [&](std::chrono::milliseconds) -> bool {
                if (stage == "wait")
                    injected_throw(kind);
                return true;
            };
            h.ended = [&](pid_t pid) {
                assert(pid == child && gone(pid));
                if (stage == "ended")
                    injected_throw(kind);
            };
            bool failed = false;
            try {
                const std::vector<std::string> argv = stage == "ended"
                                                          ? std::vector<std::string>{"/bin/true"}
                                                          : std::vector<std::string>{"/bin/sleep", "30"};
                (void)ss::run_to_completion(argv, {}, h);
            } catch (const bc::serving::callback::Failure& error) {
                failed = error.error().code == bc::serving::v2::ConfigErrorCode::io_failure;
            }
            assert(failed && child > 0 && gone(child));
        }
    }
}

void power_hook_returned_status_errors() {
    using bc::serving::v2::ConfigErrorCode;
    using bc::serving::v2::Status;
    // SessionPower::begin()-style returned error (not a thrown exception).
    Case apply("power-begin-return-error");
    const fs::path journal = apply.run / "power.journal";
    const fs::path restored = apply.run / "power.restored";
    apply.session.power_hook.apply = [journal]() -> Status {
        std::ofstream(journal) << "incomplete apply";
        return bc::serving::v2::make_error(ConfigErrorCode::io_failure, "power", "begin returned failure");
    };
    apply.session.power_hook.restore = [journal, restored]() -> Status {
        std::ofstream(restored, std::ios::app) << "r";
        fs::remove(journal); // simulated rollback
        return std::nullopt;
    };
    assert(exit_code(apply.owner()) != 0);
    const Json begin_result = apply.record();
    assert(begin_result.at("state") == "failed" && any_error_contains(begin_result, "begin returned failure"));
    assert(!fs::exists(journal) && text(restored) == "r");
    for (const auto& e : begin_result.at("events")) {
        assert(e.at("kind") != "power_applied" && e.at("kind") != "running");
    }
    assert(begin_result.at("processes").empty());

    // SessionPower::finish()-style returned error after verified exit leaves an
    // unresolved receipt; neither a success event nor a successful stop reply.
    Case finish("power-finish-return-error");
    const fs::path unresolved = finish.run / "power.journal";
    const fs::path count = finish.run / "power.restore.count";
    finish.session.power_hook.apply = [unresolved]() -> Status {
        std::ofstream(unresolved) << "receipt";
        return std::nullopt;
    };
    finish.session.power_hook.restore = [count, &finish]() -> Status {
        const Json durable = finish.record();
        for (const auto& child : durable.at("processes"))
            assert(gone(child.at("pid").get<pid_t>()));
        std::ofstream(count, std::ios::app) << "r";
        return bc::serving::v2::make_error(ConfigErrorCode::io_failure, "power", "finish returned failure");
    };
    const pid_t owner = finish.owner();
    finish.wait_state({"running"});
    const int engine = finish.engine_pid();
    const auto reply = ss::control(finish.run, "stop", 10s);
    assert(reply && !reply->value("ok", true) && reply->at("state") == "failed");
    assert(exit_code(owner) != 0 && gone(engine));
    assert(fs::exists(unresolved) && text(count) == "r");
    const Json finish_result = finish.record();
    assert(finish_result.at("state") == "failed" &&
           any_error_contains(finish_result, "finish returned failure"));
    for (const auto& e : finish_result.at("events"))
        assert(e.at("kind") != "power_restored");
}

void helper_power_hook_boundary() {
    Case c("hook");
    c.helpers = 2;
    const auto marker = c.run / "power.marker";
    c.session.power_hook.apply = [marker]() -> bc::serving::v2::Status {
        std::ofstream(marker) << "applied";
        return std::nullopt;
    };
    c.session.power_hook.restore = [marker]() -> bc::serving::v2::Status {
        assert(fs::exists(marker));
        fs::remove(marker);
        return std::nullopt;
    };
    const auto owner = c.owner();
    c.wait_state({"running"});
    assert(fs::exists(marker));
    const auto r = ss::control(c.run, "stop", 10s);
    assert(r && r->value("ok", false) && r->at("state") == "stopped");
    assert(exit_code(owner) == 0 && !fs::exists(marker));
    Case f("hook-restore-fail");
    f.session.power_hook.apply = []() -> bc::serving::v2::Status { return std::nullopt; };
    f.session.power_hook.restore = []() -> bc::serving::v2::Status {
        throw std::runtime_error("journal remains");
    };
    const auto pid = f.owner();
    f.wait_state({"running"});
    const auto failed_reply = ss::control(f.run, "stop", 10s);
    assert(failed_reply && !failed_reply->value("ok", true));
    assert(exit_code(pid) == 1 && any_error_contains(f.record(), "journal remains"));
}

} // namespace

void real_session_power_returned_errors();

// Owner receives the real run_to_completion manifest writer BEFORE durable
// manifest admission. This child is CPU-only; power still gates every GPU child.
void manifest_writer_before_durable_admission() {
    Case c("writer-before-admission");
    const auto prior = c.session.plan;
    const fs::path trace = c.run / "writer-order.trace";
    c.session.plan = [prior, trace](const fs::path& run, const ss::Hooks& hooks) -> ss::EngineStart {
        const auto written = ss::run_to_completion({"/bin/true"}, {}, hooks);
        assert(written.exit == 0);
        std::ofstream(trace, std::ios::app) << "writer_exited" << '\n';
        const fs::path provisional = run / "provisional-v2.json";
        std::ofstream(provisional) << "{}";
        const auto result =
            hooks.admit_power.invoke("session.test.admit", provisional, bc::serving::v2::Manifest{}, bc::serving::v2::PlanUse::serving);
        if (!result)
            throw ss::PlanFailed(result.error().message);
        if (result.value())
            throw ss::PlanFailed(result.value()->message);
        std::ofstream(trace, std::ios::app) << "admitted" << '\n';
        return prior.require("session.test.plan", run, hooks);
    };
    c.session.power_hook.begin_manifest = [trace](const fs::path&, const bc::serving::v2::Manifest&,
                                                  bc::serving::v2::PlanUse) -> bc::serving::v2::Status {
        std::ofstream(trace, std::ios::app) << "apply" << '\n';
        return std::nullopt;
    };
    c.session.power_hook.restore = []() -> bc::serving::v2::Status { return std::nullopt; };
    c.session.power_hook.verify_serving = [](const fs::path&) -> bc::serving::v2::Status {
        return std::nullopt;
    };
    c.session.power_hook.verified_exit = [] {};
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const auto reply = ss::control(c.run, "stop", 10s);
    assert(reply && reply->value("ok", false));
    assert(exit_code(owner) == 0);
    const std::string entries = text(trace);
    assert(entries.find("writer_exited\n") < entries.find("apply\n"));
    assert(entries.find("apply\n") < entries.find("admitted\n"));
    bool recorded = false;
    const Json recorded_session = c.record();
    for (const auto& p : recorded_session.at("processes")) {
        if (p.value("role", std::string()) == "native config inspector") {
            recorded = true;
            assert(p.value("exited", false) && gone(p.at("pid").get<pid_t>()));
        }
    }
    assert(recorded);
}

void native_config_inspector_before_admission() {
    Case c("native-config-inspector");
    c.prepare(); // the engine's plan is made before this test sets the inspector's own expectations below
    const fs::path root_path = c.run / "yaml-root";
    fs::create_directories(root_path);
    const fs::path root = fs::canonical(root_path);
    const fs::path authored = root / "fleet.yaml";
    const std::string yaml = "# caf\xc3\xa9\r\ncards: [0]\r\nmodels:\r\n  tiny: {model: tiny.rad}\r\n";
    std::ofstream(authored, std::ios::binary) << yaml;
    const auto snapshot = bc::serving::NativeConfigSnapshot::read(authored, root);
    const int resolution_root_fd = ::open(root.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    assert(resolution_root_fd >= 3);
    const int sentinel = ::open("/dev/null", O_RDONLY);
    assert(sentinel >= 3);
    const std::string sentinel_value = std::to_string(sentinel);
    const auto saved_environment = [](const char* key) -> std::optional<std::string> {
        const char* value = std::getenv(key);
        return value == nullptr ? std::nullopt : std::optional<std::string>(value);
    };
    const auto saved_home = saved_environment("RADIANCE_HOME");
    const auto saved_kernels = saved_environment("RADIANCE_KERNELS");
    ::setenv("TEST_SENTINEL_FD", sentinel_value.c_str(), 1);
    ::setenv("RADIANCE_HOME", "/inherited-wrong-home", 1);
    ::setenv("RADIANCE_KERNELS", "inherited-wrong-kernels", 1);
    ::setenv("TEST_EXPECT_RADIANCE_HOME", "/selected-native-home", 1);
    ::setenv("TEST_EXPECT_RADIANCE_KERNELS", "selected-native-kernels", 1);
    const fs::path owner_cwd = fs::current_path();
    const fs::path trace = c.run / "native-inspector.trace";
    const auto prior = c.session.plan;
    c.session.plan = [prior, snapshot, authored, trace, owner_cwd, resolution_root_fd](const fs::path& run, const ss::Hooks& hooks) {
        std::ofstream(authored, std::ios::binary | std::ios::trunc) << "changed after snapshot\n";
        const ss::Env native_environment = {{"RADIANCE_HOME", "/selected-native-home"},
                                            {"RADIANCE_KERNELS", "selected-native-kernels"}};
        const ss::Env complete_environment = ss::current_child_environment(native_environment);
        const auto report = ss::inspect_and_reconcile_native_config(
            BC_FAKE_ENGINE, snapshot, "/selected-native-home", fs::path(snapshot.resolution_root()) / "tiny.rad",
            complete_environment,
            {"0000:01:00.0"}, 1, hooks, resolution_root_fd);
        assert(report.snapshot_sha256 == snapshot.sha256());
        assert(report.model == "tiny.rad");
        assert(report.abi_version == RAD_ABI_VERSION && report.tp == 1 && report.cards == std::vector<int>{0});
        assert(report.rank_devices == std::vector<std::string>{"0000:01:00.0"});
        const ss::Env implicit_rank_devices = ss::current_child_environment(
            {{"RADIANCE_HOME", "/selected-native-home"},
             {"RADIANCE_KERNELS", "selected-native-kernels"},
             {"TEST_NATIVE_INSPECT_RANK_DEVICES", "[]"}});
        const auto implicit_report = ss::inspect_and_reconcile_native_config(
            BC_FAKE_ENGINE, snapshot, "/selected-native-home", fs::path(snapshot.resolution_root()) / "tiny.rad",
            implicit_rank_devices, {"0000:01:00.0"}, 1, hooks, resolution_root_fd);
        assert(implicit_report.rank_devices.empty());
        for (const auto& [bdfs, tp, expected] :
             std::array<std::tuple<std::vector<std::string>, int, const char*>, 2>{{
                 {{{"0000:02:00.0"}}, 1,
                  "native rank-device order differs from the selected local BDF order"},
                 {{{"0000:01:00.0"}}, 2,
                  "tensor parallelism differs from the selected local profile"}}}) {
            bool refused = false;
            try {
                (void)ss::inspect_and_reconcile_native_config(
                    BC_FAKE_ENGINE, snapshot, "/selected-native-home", fs::path(snapshot.resolution_root()) / "tiny.rad",
                    complete_environment, bdfs, tp, hooks, resolution_root_fd);
            } catch (const ss::PlanFailed& error) {
                refused = std::string_view(error.what()).find(expected) != std::string_view::npos;
            }
            assert(refused);
        }
        bool card_order_refused = false;
        try {
            const ss::Env wrong_cards = ss::current_child_environment(
                {{"RADIANCE_HOME", "/selected-native-home"},
                 {"RADIANCE_KERNELS", "selected-native-kernels"},
                 {"TEST_NATIVE_INSPECT_CARDS", "[1,0]"}});
            (void)ss::inspect_and_reconcile_native_config(
                BC_FAKE_ENGINE, snapshot, "/selected-native-home", fs::path(snapshot.resolution_root()) / "tiny.rad",
                wrong_cards, {"0000:01:00.0"}, 1, hooks, resolution_root_fd);
        } catch (const ss::PlanFailed& error) {
            card_order_refused = std::string_view(error.what()).find(
                                     "YAML card ordinals differ from the local rank visibility order") !=
                                 std::string_view::npos;
        }
        assert(card_order_refused);
        bool unverified_home_refused = false;
        try {
            const ss::Env wrong_home = ss::current_child_environment(
                {{"RADIANCE_HOME", "/selected-native-home"},
                 {"RADIANCE_KERNELS", "selected-native-kernels"},
                 {"TEST_NATIVE_INSPECT_REPORTED_HOME", "/unverified-radiance-home"}});
            (void)ss::inspect_and_reconcile_native_config(
                BC_FAKE_ENGINE, snapshot, "/selected-native-home", fs::path(snapshot.resolution_root()) / "tiny.rad",
                wrong_home, {"0000:01:00.0"}, 1, hooks, resolution_root_fd);
        } catch (const ss::PlanFailed& error) {
            unverified_home_refused = std::string_view(error.what()).find(
                                          "YAML runtime home differs from the verified matched build home") !=
                                      std::string_view::npos;
        }
        assert(unverified_home_refused);
        bool model_mismatch_refused = false;
        try {
            const ss::Env wrong_model = ss::current_child_environment(
                {{"RADIANCE_HOME", "/selected-native-home"},
                 {"RADIANCE_KERNELS", "selected-native-kernels"},
                 {"TEST_NATIVE_INSPECT_MODEL", "other.rad"}});
            (void)ss::inspect_and_reconcile_native_config(
                BC_FAKE_ENGINE, snapshot, "/selected-native-home", fs::path(snapshot.resolution_root()) / "tiny.rad",
                wrong_model, {"0000:01:00.0"}, 1, hooks, resolution_root_fd);
        } catch (const ss::PlanFailed& error) {
            model_mismatch_refused = std::string_view(error.what()).find(
                                         "YAML model differs from the selected local model") !=
                                     std::string_view::npos;
        }
        assert(model_mismatch_refused);
        assert(fs::current_path() == owner_cwd);
        std::ofstream(trace, std::ios::app) << "inspected\n";
        const fs::path provisional = run / "native-provisional-v2.json";
        std::ofstream(provisional) << "{}";
        const auto admission = hooks.admit_power.invoke("native-inspector.test.admit", provisional,
                                                        bc::serving::v2::Manifest{}, bc::serving::v2::PlanUse::serving);
        if (!admission)
            throw ss::PlanFailed(admission.error().message);
        if (admission.value())
            throw ss::PlanFailed(admission.value()->message);
        std::ofstream(trace, std::ios::app) << "admitted\n";
        return prior.require("native-inspector.test.base-plan", run, hooks);
    };
    c.session.power_hook.begin_manifest = [trace](const fs::path&, const bc::serving::v2::Manifest&,
                                                  bc::serving::v2::PlanUse) -> bc::serving::v2::Status {
        std::ofstream(trace, std::ios::app) << "power\n";
        return std::nullopt;
    };
    c.session.power_hook.restore = []() -> bc::serving::v2::Status { return std::nullopt; };
    c.session.power_hook.verify_serving = [](const fs::path&) -> bc::serving::v2::Status {
        return std::nullopt;
    };
    c.session.power_hook.verified_exit = [] {};
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const auto reply = ss::control(c.run, "stop", 10s);
    assert(reply && reply->value("ok", false));
    assert(exit_code(owner) == 0);
    ::close(resolution_root_fd);
    ::unsetenv("TEST_SENTINEL_FD");
    ::unsetenv("TEST_EXPECT_RADIANCE_HOME");
    ::unsetenv("TEST_EXPECT_RADIANCE_KERNELS");
    if (saved_home)
        ::setenv("RADIANCE_HOME", saved_home->c_str(), 1);
    else
        ::unsetenv("RADIANCE_HOME");
    if (saved_kernels)
        ::setenv("RADIANCE_KERNELS", saved_kernels->c_str(), 1);
    else
        ::unsetenv("RADIANCE_KERNELS");
    ::close(sentinel);
    assert(fs::current_path() == owner_cwd);
    const std::string entries = text(trace);
    assert(entries.find("inspected\n") < entries.find("power\n"));
    assert(entries.find("power\n") < entries.find("admitted\n"));
    bool inspector_recorded = false;
    const Json final_record = c.record();
    for (const auto& process : final_record.at("processes")) {
        if (process.value("role", std::string()) == "native config inspector") {
            inspector_recorded = true;
            assert(process.value("exited", false) && gone(process.at("pid").get<pid_t>()));
        }
    }
    assert(inspector_recorded);
}

// A layout for a newer release holds options and keys this one does not know: the version is what the user is told. The
// engine path does not exist, so reaching the inspector would fail differently.
void min_release_refused_before_the_inspector() {
    const fs::path root = fs::current_path() / "bc-min-release";
    fs::remove_all(root);
    const fs::path home = root / "releases/bc-radiance-2121.2.0/radiance_home";
    fs::create_directories(home);
    const fs::path authored = root / "newer.yaml";
    std::ofstream(authored) << "cards: [0]\nmodels:\n  tiny: {model: tiny.rad, option-of-a-newer-engine: 1}\n"
                               "x-bigcherry:\n  min-release: 2122.0.0\n  key-of-a-newer-release: 1\n";
    const auto snapshot = bc::serving::NativeConfigSnapshot::read(authored, root);
    std::string refusal;
    try {
        (void)ss::inspect_config_snapshot(root / "no-engine", snapshot, "newer", authored, home, "/", {}, {}, nullptr);
    } catch (const ss::PlanFailed& error) {
        refusal = error.what();
    }
    fs::remove_all(root);
    assert(refusal == "layout newer needs release 2122.0.0 or newer; this is 2121.2.0");
}

void native_config_inspector_invalid_report_refused() {
    for (const auto& [mode, expected_error] :
         std::array<std::pair<const char*, const char*>, 2>{{
             {"digest", "report failed strict protocol or snapshot identity validation"},
             {"cards", "cards must contain nonnegative integer ordinals"}}}) {
        Case c(std::string("native-config-inspector-") + mode);
        c.prepare(); // planned before the mismatching inspector is armed: only the plan wrapper below meets it
        const fs::path root = c.run / "yaml-root";
        fs::create_directories(root);
        const fs::path authored = root / "fleet.yaml";
        std::ofstream(authored, std::ios::binary)
            << "# caf\xc3\xa9\r\ncards: [0]\r\nmodels:\r\n  tiny: {model: tiny.rad}\r\n";
        const auto snapshot = bc::serving::NativeConfigSnapshot::read(authored, root);
        ::setenv("TEST_INSPECTOR_MISMATCH", mode, 1);
        c.session.plan = [snapshot](const fs::path&, const ss::Hooks& hooks) {
            (void)ss::inspect_native_config(BC_FAKE_ENGINE, snapshot, ss::current_child_environment({}), hooks);
            throw ss::PlanFailed("inspector refusal gate did not fire");
            return ss::EngineStart{};
        };
        c.session.power_hook.begin_manifest = [](const fs::path&, const bc::serving::v2::Manifest&,
                                                 bc::serving::v2::PlanUse) -> bc::serving::v2::Status {
            assert(false && "power admission ran after an invalid native inspector report");
            return std::nullopt;
        };
        c.session.power_hook.restore = []() -> bc::serving::v2::Status { return std::nullopt; };
        c.session.power_hook.verify_serving = [](const fs::path&) -> bc::serving::v2::Status {
            return std::nullopt;
        };
        c.session.power_hook.verified_exit = [] {};
        const pid_t owner = c.owner();
        c.wait_state({"failed"});
        assert(exit_code(owner) == 97);
        ::unsetenv("TEST_INSPECTOR_MISMATCH");
        const Json record = c.record();
        assert(!record.contains("power_admission"));
        bool expected_refusal = false;
        for (const auto& error : record.at("errors"))
            if (error.is_string() && error.get<std::string>().find(expected_error) != std::string::npos)
                expected_refusal = true;
        assert(expected_refusal);
        bool inspector_reaped = false;
        for (const auto& process : record.at("processes")) {
            assert(process.value("role", std::string()) != "engine");
            if (process.value("role", std::string()) == "native config inspector")
                inspector_reaped = process.value("exited", false) && gone(process.at("pid").get<pid_t>());
        }
        assert(inspector_reaped);
    }
}

// Fresh planning is native-only: a plan step with no admitted native YAML, or an engine from another build, is
// refused before any measurement starts.
std::string plan_refusal(const bc::test::NativeSessionPlan& native, const fs::path& run) {
    fs::create_directories(run);
    int children = 0;
    ss::Hooks hooks = bc::test::standalone_plan_hooks();
    hooks.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
        if (kind == ss::ChildKind::measuring_engine) ++children;   // an inspector may run; no measurement may
    };
    try {
        (void)ss::plan_engine_only(native.inputs, run, hooks);
    } catch (const ss::PlanFailed& error) {
        assert(children == 0);
        return error.what();
    }
    return {};
}

// The stored plan follows the options the native YAML states (the inspector report's engine.options): one config, planned
// again and again over one work root, counting the measuring engines that really start. Enabled measures; unchanged reuses;
// the vision tower disabled measures again; unchanged reuses; re-enabled finds its own first plan (each key keeps an entry); a plan-neutral edit (a sampling
// default) reuses; the host KV tier left "auto" never causes a measurement of its own.
void stored_plan_follows_the_stated_options() {
    const fs::path scratch = g_root / "plan-key-options";
    const int port = bc::test::free_port();
    const auto plan = [&](const Json& options, const std::string& label) {
        auto native = bc::test::native_session_inputs(g_host, scratch / "native", port);
        native.inputs.native_admission->runtime_overrides["TEST_NATIVE_INSPECT_OPTIONS"] = options.dump();
        int measured = 0;
        ss::Hooks hooks = bc::test::standalone_plan_hooks();
        hooks.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
            if (kind == ss::ChildKind::measuring_engine) ++measured;
        };
        const fs::path run = scratch / ("run-" + label);
        fs::create_directories(run);
        const ss::EngineStart start = ss::plan_engine_only(native.inputs, run, hooks);
        return std::make_pair(measured, start.plan_reuse.value("outcome", std::string("?")));
    };
    // a stored plan used again: replayed as it was, or its measurement carried and sealed for this start; never measured
    const auto reused = [](const std::string& outcome) { return outcome == "hit" || outcome == "carried"; };
    const Json tower = {{"--max-model-len", Json::array({"65536"})}, {"--temp", Json::array({"0.7"})}};
    Json notower = tower;
    notower["--mm-max-patches"] = Json::array({"0"});
    Json sampled = tower;
    sampled["--temp"] = Json::array({"0.2"});
    sampled["--top-p"] = Json::array({"0.9"});
    const auto first = plan(tower, "1");
    assert(first.first == 1 && first.second == "absent");
    const auto again = plan(tower, "2");
    assert(again.first == 0 && reused(again.second));
    const auto off = plan(notower, "3");
    assert(off.first == 1 && off.second == "absent");   // another key: the first start measures, no stale plan is replayed
    const auto off_again = plan(notower, "4");
    assert(off_again.first == 0 && reused(off_again.second));
    const auto back = plan(tower, "5");
    assert(back.first == 0 && reused(back.second));    // each key keeps its own entry: re-enabling finds the first plan
    const auto edited = plan(sampled, "6");
    assert(edited.first == 0 && reused(edited.second)); // sampling defaults are plan-neutral
}

void limited_pool_is_fixed_across_measurements() {
    for (int drift : {0, 1, 2}) {
        const fs::path dir = g_root / ("pool-limit-" + std::to_string(drift));
        auto native = bc::test::native_session_inputs(g_host, dir / "native", bc::test::free_port());
        native.inputs.options.decisions.back() = {"memory.host_pool_mib", 128};
        auto& env = native.inputs.native_admission->runtime_overrides;
        env["TEST_FAKE_CARD_BYTES"] = "1073741824";
        env["TEST_FAKE_EXPERT_BYTES"] = "33554432";
        const fs::path gtt = g_host / "sys/bus/pci/devices" /
                             native.resolved_values.at("layout").at("engine_cards").at(0).get<std::string>() /
                             "mem_info_gtt_used";
        // Three ranks share the pin allowance after the 8 MiB checkpoint floor. The second round has slightly less free,
        // still enough for the first limit after per-rank MiB rounding.
        const auto available = [&](int64_t mib) { std::ofstream(gtt) << (127488 - mib) * 1048576 << '\n'; };
        available(2050);
        int measures = 0;
        auto hooks = bc::test::standalone_plan_hooks();
        hooks.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
            if (kind != ss::ChildKind::measuring_engine) return;
            // The second round either still fits or needs 10 MiB less per rank.
            // Recovery must not grow the ceiling. A further loss must refuse.
            if (++measures == 2) available(drift ? 2018 : 2049);
            if (measures == 3) available(drift == 2 ? 1988 : 2050);
        };
        fs::create_directories(dir / "run");
        ss::EngineStart start;
        try {
            start = ss::plan_engine_only(native.inputs, dir / "run", hooks);
        } catch (const std::exception& e) {
            std::ofstream(gtt) << "0\n";
            if (drift != 2) throw;
            assert(measures == 3 && std::string(e.what()).find("shortfall=10") != std::string::npos);
            continue;
        }
        std::ofstream(gtt) << "0\n";
        assert(drift != 2 && measures == (drift ? 3 : 2) && start.admitted);
        const auto& spec = start.admitted->spec;
        assert(spec.plan.resource_inputs->host_pool_limit_mib == (drift ? 670 : 680));
        assert(spec.resources.host.pool_mib == (drift ? 670 : 680));
        // The store gave way to the live pin room: between the engine's floor and its want, and it fits with the pools.
        // 1 MiB per slot: three pools of 680 MiB leave 9 of the 2049 MiB, of 670 MiB 40 (the want).
        assert(spec.resources.host.checkpoint_slots == (drift ? 40 : 9));
    }
}

// An automatic host KV tier (host-kv-mib auto) is derived by the owner and never stated: planning the same config again
// finds its stored plan and measures nothing, and the derived tier does not enter the options the plan is keyed on.
void automatic_host_kv_never_causes_a_second_measurement() {
    const fs::path scratch = g_root / "plan-key-host-kv-auto";
    const int port = bc::test::free_port();
    const auto plan = [&](const std::string& label) {
        auto native = bc::test::native_session_inputs(g_host, scratch / "native", port);
        auto& env = native.inputs.native_admission->runtime_overrides;
        Json described = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
        described["memory"]["host-kv-mib"] = "auto";
        env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = described.dump();
        env["TEST_NATIVE_INSPECT_OPTIONS"] = Json{{"--max-model-len", Json::array({"65536"})}}.dump();
        int measured = 0;
        ss::Hooks hooks = bc::test::standalone_plan_hooks();
        hooks.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
            if (kind == ss::ChildKind::measuring_engine) ++measured;
        };
        const fs::path run = scratch / ("run-" + label);
        fs::create_directories(run);
        const ss::EngineStart start = ss::plan_engine_only(native.inputs, run, hooks);
        assert(start.admitted && start.admitted->spec.resources.host.kv_mib > 0);   // the tier was derived
        return measured;
    };
    assert(plan("1") == 1);
    assert(plan("2") == 0);
    assert(plan("3") == 0);
}

// A start whose engine reports no decided length for a config that states none.
ss::EngineStart plan_engine_only_without_length(const fs::path& scratch, int port) {
    auto native = bc::test::native_session_inputs(g_host, scratch / "native", port);
    native.inputs.native_admission->runtime_overrides["TEST_NATIVE_INSPECT_MAX_CONTEXT"] = "0";
    fs::create_directories(scratch / "run");
    return ss::plan_engine_only(native.inputs, scratch / "run", bc::test::standalone_plan_hooks());
}

std::string plan_refusal_after_measure(const bc::test::NativeSessionPlan& native, const fs::path& run) {
    fs::create_directories(run);
    try {
        (void)ss::plan_engine_only(native.inputs, run, bc::test::standalone_plan_hooks());
    } catch (const ss::PlanFailed& error) {
        return error.what();
    }
    return {};
}

// No max-model-len (RSC42): the measuring engine's length is sealed into the manifest, the next start reuses that plan
// without measuring, a stated length keeps its own plan, and an engine that reports none is refused by name.
void an_omitted_context_length_is_measured_once_and_sealed() {
    const fs::path scratch = g_root / "plan-context-omitted";
    const int port = bc::test::free_port();
    int measured = 0;
    std::string outcome;
    const auto plan = [&](const std::string& label, const std::string& stated, const char* decided) {
        auto native = bc::test::native_session_inputs(g_host, scratch / "native", port);
        auto& env = native.inputs.native_admission->runtime_overrides;
        env["TEST_NATIVE_INSPECT_MAX_CONTEXT"] = stated.empty() ? "0" : stated;
        if (!stated.empty())
            env["TEST_NATIVE_INSPECT_OPTIONS"] = Json{{"--max-model-len", Json::array({stated})}}.dump();
        if (decided) env["TEST_FAKE_CONTEXT_TOKENS"] = decided;
        measured = 0;
        ss::Hooks hooks = bc::test::standalone_plan_hooks();
        hooks.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
            if (kind == ss::ChildKind::measuring_engine) ++measured;
        };
        const fs::path run = scratch / ("run-" + label);
        fs::create_directories(run);
        const ss::EngineStart start = ss::plan_engine_only(native.inputs, run, hooks);
        assert(start.admitted);
        outcome = start.plan_reuse.value("outcome", std::string("?"));
        return start.admitted->spec.intent.service.max_context_tokens;
    };
    assert(plan("first", "", "8192") == 8192 && measured == 1);
    assert(plan("again", "", "8192") == 8192 && measured == 0);
    assert(outcome == "hit");   // replayed as stored, not sealed again
    assert(plan("stated", "262144", nullptr) == 262144 && measured == 1);
    bool refused = false;
    try {
        (void)plan_engine_only_without_length(g_root / "plan-context-none", port);
    } catch (const ss::PlanFailed& error) {
        refused = std::string(error.what()).find("state max-model-len") != std::string::npos;
    }
    assert(refused);
    // A configuration the engine refuses while it plans: the reason reaches the user, not only the log's path.
    auto native = bc::test::native_session_inputs(g_host, g_root / "plan-context-refused" / "native", port);
    native.inputs.native_admission->runtime_overrides["TEST_FAKE_MEASURE_REFUSAL"] =
        "E kv-cache-tokens 900000000 does not fit: the KV cache holds 925444 tokens";
    const std::string why = plan_refusal_after_measure(native, g_root / "plan-context-refused" / "run");
    assert(why.find("900000000 does not fit: the KV cache holds 925444 tokens") != std::string::npos);
    auto cfg = bc::test::native_session_inputs(g_host, scratch / "config-refusal", port);
    cfg.inputs.native_admission->runtime_overrides["TEST_FAKE_CONFIG_REFUSAL"] = "expert floor too large";
    const auto message = plan_refusal_after_measure(cfg, scratch / "config-run");
    assert(message.find("BC_CFG_ADMISSION_REFUSED") != std::string::npos);
    assert(message.find("expert floor too large") != std::string::npos);
    for (int rounds : {1, 2}) {
        const auto dir = scratch / ("short-" + std::to_string(rounds));
        auto trial = bc::test::native_session_inputs(g_host, dir / "native", port);
        auto& env = trial.inputs.native_admission->runtime_overrides;
        trial.inputs.options.decisions.back() = {"memory.host_pool_mib", 128};
        env["TEST_FAKE_MEASURE_LOG"] = (dir / "rounds").string();
        env["TEST_FAKE_SHORT_ROUNDS"] = std::to_string(rounds);
        const auto result = plan_refusal_after_measure(trial, dir / "run");
        if (rounds == 1 && !result.empty()) std::cerr << result << std::endl;
        if (rounds == 1) assert(result.empty());
        else assert(result.find("below configured floor") != std::string::npos);
    }
}

// Only a strict lexicographic improvement can replace the first measurement.
void expert_ownership_remeasured_once() {
    struct Trial { int off, cache; bool changed; bool invalid = false, refit = false; };
    int n = 0;
    for (Trial t : {Trial{1,1024,true}, Trial{2,4096,true}, Trial{2,2048,false}, Trial{3,4096,false},
                    Trial{0,4096,false,true}, Trial{1,4096,true,false,true}}) {
        const fs::path dir = g_root / ("expert-ownership-" + std::to_string(++n));
        auto trial = bc::test::native_session_inputs(g_host, dir / "native", bc::test::free_port());
        auto& env = trial.inputs.native_admission->runtime_overrides;
        env["TEST_FAKE_MEASURE_LOG"] = (dir / "rounds").string();
        env["TEST_FAKE_MOVE_OFF"] = std::to_string(t.off);
        env["TEST_FAKE_MOVE_CACHE"] = std::to_string(t.cache);
        fs::create_directories(dir / "run");
        if (t.invalid) env["TEST_FAKE_INVALID_MOVE"] = "1";
        if (t.refit) {
            trial.inputs.options.decisions.back() = {"memory.host_pool_mib", 128};
            env["TEST_FAKE_SHORT_ROUNDS"] = "2";
        }
        auto hooks = bc::test::standalone_plan_hooks();
        int phases = 0, releases = 0;
        hooks.phase = [&](bool measuring, size_t) { if (measuring) ++phases; };
        hooks.await_measurement_release = [&] { assert(phases == 2); ++releases; };
        const auto result = ss::plan_engine_only(trial.inputs, dir / "run", hooks);
        assert(releases == 1);
        const auto& expected = result.admitted->spec.plan.engine_memory->expected;
        assert(expected.effective_expert_split.value_or("") == (t.changed ? "10,14,12" : ""));
        const auto admission = bc::serving::engine_admission_from_manifest(*result.admitted, false, std::nullopt);
        assert(admission && admission.value().effective_expert_split == expected.effective_expert_split.value_or(""));
        if (t.changed) {
            assert(admission.value().expert_split_reason == " rank 0 short 16 MiB");
            const auto quality = bc::serving::engine_admission_from_manifest(
                *result.admitted, false, bc::serving::EngineAdmission::Quality{true, "/ref", "/corpus", ""});
            assert(quality && !quality.value().expected && quality.value().effective_expert_split == "10,14,12");
            if (!t.refit) {
                fs::create_directories(dir / "replay");
                const auto replay = ss::plan_engine_only(trial.inputs, dir / "replay", hooks);
                const auto replayed = bc::serving::engine_admission_from_manifest(*replay.admitted, false, std::nullopt);
                assert(replayed && replayed.value().bdfs == admission.value().bdfs);
                assert(replayed.value().effective_expert_split == admission.value().effective_expert_split);
                assert(replayed.value().expert_split_reason == admission.value().expert_split_reason);
            }
        }
        std::ifstream rounds(dir / "rounds");
        std::string line;
        int count = 0;
        while (std::getline(rounds, line)) ++count;
        assert(count == (t.refit ? 3 : 2) && phases == count);
    }
}

void native_only_planning_refusals() {
    const fs::path scratch = g_root / "native-only-planning";
    {
        auto native = bc::test::native_session_inputs(g_host, scratch / "no-yaml", bc::test::free_port());
        native.inputs.native_admission.reset();
        native.inputs.named_config.clear();
        native.inputs.options.configs = {fs::path(BC_CONFIGS_DIR)};
        const std::string why = plan_refusal(native, scratch / "no-yaml-run");
        assert(why.find("native config YAML") != std::string::npos);
        native.inputs.named_config = "qwen27b-tp3-long-q8";
        assert(plan_refusal(native, scratch / "named-no-yaml-run").find("native config YAML") != std::string::npos);
    }
    {
        // bc-serve of one build refuses the engine of another: the manifest is read by the build that wrote it.
        auto native = bc::test::native_session_inputs(g_host, scratch / "build", bc::test::free_port());
        const fs::path other = scratch / "other-build";
        fs::create_directories(other / "radiance_home/bin");
        bc::test::write_file(other / "bin/radiance", "");
        fs::create_symlink(BC_SERVE_EXE, other / "radiance_home/bin/bc-serve");
        native.inputs.self = other / "radiance_home/bin/bc-serve";
        assert(plan_refusal(native, scratch / "build-run").find("is not this bc-serve's build") !=
               std::string::npos);
    }
}

// PWR08/PWR10: the YAML's x-bigcherry.power.profile, the power profile file's per-card devices and --allow-power-apply reach the
// power plan the owner admits: apply with per-BDF settings from the site and observe without the authorization. A profile
// whose default_mode is apply applies without the authorization.
void power_apply_reaches_the_admitted_plan() {
    namespace v2 = bc::serving::v2;
    struct Outcome {
        std::string refusal;
        std::optional<v2::Manifest> admitted;
    };
    const auto capped_rules = [] {
        Json rules = Json::array();
        for (const char* role : {"engine", "helper*"})
            for (const char* arch : {"gfx1030", "gfx1100", "gfx1201"})
                rules.push_back({{"role", role}, {"arch", arch}, {"evidence", "test"}, {"settings", {{"power_cap_w", 300}}}});
        return rules;
    };
    const auto plan_with = [&](const std::string& label, bool allow_apply,
                               const std::string& default_mode = "observe") {
        auto native = bc::test::native_session_inputs(g_host, g_root / ("power-apply-" + label), bc::test::free_port());
        auto& env = native.inputs.native_admission->runtime_overrides;
        Json x = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
        x["power"] = {{"profile", "capped"}};
        env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = x.dump();
        Json devices = Json::object();
        for (const Json& bdf : native.resolved_values.at("layout").at("engine_cards"))
            devices[bdf.get<std::string>()] = {{"settings", {{"power_cap_w", 272}}}, {"evidence", "test"}};
        // per-card settings are the devices section of the power profile file
        env["TEST_NATIVE_INSPECT_POWER_PROFILES"] =
            Json{{"schema", 1}, {"profiles", {{"stock", {{"default_mode", "observe"}}},
                                              {"capped", {{"default_mode", default_mode}, {"rules", capped_rules()}}}}},
                 {"devices", devices}}
                .dump();
        native.inputs.power.apply = allow_apply;
        native.inputs.power.evidence.probe = [](const std::string& bdf) {
            v2::S10DeviceProbe probe;
            probe.bdf = bdf;
            probe.driver = "amdgpu";
            probe.controls["power_cap_w"] = {1000000, 400000000, true, true};
            return probe;
        };
        auto hooks = bc::test::standalone_plan_hooks();
        Outcome out;
        hooks.admit_power = [&](const fs::path&, const v2::Manifest& manifest, v2::PlanUse) {
            if (!out.admitted) out.admitted = manifest;
            return v2::Status{};
        };
        const fs::path plan_dir = g_root / ("power-apply-" + label + "-plan");
        fs::create_directories(plan_dir);
        try {
            (void)ss::plan_engine_only(native.inputs, plan_dir, hooks);
        } catch (const ss::PlanFailed& error) {
            out.refusal = error.what();
        }
        return out;
    };
    {   // the config selects a profile, the site names per-BDF caps and the operator authorizes them
        const Outcome applied = plan_with("applied", true);
        assert(applied.refusal.empty() && applied.admitted);
        const auto& plan = applied.admitted->spec.plan.power;
        assert(plan.mode == v2::PowerMode::kApply && plan.profile == "capped" &&
               applied.admitted->spec.intent.power.profile == "capped");
        assert(plan.devices.size() == 3);
        for (const auto& device : plan.devices) assert(device.settings.power_cap_w == 272);
    }
    {   // the same config without the authorization observes: nothing to write
        const Outcome observed = plan_with("observed", false);
        assert(observed.refusal.empty() && observed.admitted);
        assert(observed.admitted->spec.plan.power.mode == v2::PowerMode::kObserve);
        for (const auto& device : observed.admitted->spec.plan.power.devices) assert(!device.settings.power_cap_w);
    }
    {   // default_mode apply: applies without the authorization
        const Outcome by_default = plan_with("default-apply", false, "apply");
        assert(by_default.refusal.empty() && by_default.admitted &&
               by_default.admitted->spec.plan.power.mode == v2::PowerMode::kApply);
        for (const auto& device : by_default.admitted->spec.plan.power.devices) assert(device.settings.power_cap_w == 272);
    }
}

// A native YAML's profile-ops reaches the start the owner launches, so the runtime MTP replay guard exempts it (a profiled
// engine at depth > 1 need not log a recorded draft pass); without it the start is not profiled.
void native_profile_ops_reaches_the_start() {
    for (const bool on : {false, true}) {
        auto native = bc::test::native_session_inputs(g_host, g_root / (std::string("profile-ops-") + (on ? "on" : "off")),
                                                      bc::test::free_port());
        auto& inspected = native.inputs.native_admission->runtime_overrides["TEST_NATIVE_INSPECT_SETTINGS"];
        Json settings = inspected.empty() ? Json::object() : Json::parse(inspected);
        settings["profile_ops"] = on;
        inspected = settings.dump();
        const fs::path plan_dir = g_root / (std::string("profile-ops-plan-") + (on ? "on" : "off"));
        fs::create_directories(plan_dir);
        const auto start = ss::plan_engine_only(native.inputs, plan_dir, bc::test::standalone_plan_hooks());
        assert(start.native_profile_ops == on);
    }
}

// memory.host_kv_mib = auto (RSC26): the measuring start reserves the probe tier, the writer sizes the tier from
// that measurement, and a size that cannot restore anything turns the tier off and measures again without it.
void host_kv_auto_sizes_the_admitted_tier() {
    struct Arm {
        const char* name;
        std::vector<std::pair<std::string, Json>> decisions;
        const char* pool_tokens;
        const char* want_slots = nullptr;   // 1 MiB each: the checkpoint store is reserved before the tier
        uint64_t gtt_used_mib = 0;          // on one card, of the driver's pin cap (the fake host: 127488 MiB)
    };
    for (const Arm& arm : {Arm{"sized", {}, nullptr},
                           Arm{"fixed", {{"memory.host_kv_mib", 64}}, nullptr},
                           Arm{"session-expression", {{"memory.host_kv_mib", "2x session"}}, nullptr},
                           Arm{"kv-expression", {{"memory.host_kv_mib", "2x kv"}}, nullptr},
                           Arm{"fixed-capped", {{"memory.host_kv_mib", 200000}}, nullptr},
                           // NCK27: the final split's cache tokens size the tier when the receipt states them, also
                           // when they are fewer than the plan's common split
                           Arm{"final-split", {{"memory.host_kv_mib", "2x kv"}}, nullptr},
                           Arm{"final-split-smaller", {{"memory.host_kv_mib", "2x kv"}}, nullptr},
                           Arm{"large-pool", {}, "1000000000"},
                           Arm{"capped", {}, nullptr, "27799"},
                           Arm{"pin-capped", {}, nullptr, nullptr, 127488 - 3200},
                           Arm{"fixed-pin-capped", {{"memory.host_kv_mib", 4096}}, nullptr, nullptr, 127488 - 3200}}) {
        auto native = bc::test::native_session_inputs(g_host, g_root / (std::string("host-kv-") + arm.name),
                                                      bc::test::free_port());
        auto& env = native.inputs.native_admission->runtime_overrides;
        Json described = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
        described["memory"]["host-kv-mib"] = "auto";   // as a config states it (xbigcherry.memory)
        env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = described.dump();
        auto& options = native.inputs.options;
        if (arm.gtt_used_mib) options.decisions.back() = {"memory.host_pool_mib", 128};
        options.decisions.insert(options.decisions.end(), arm.decisions.begin(), arm.decisions.end());
        if (arm.pool_tokens) env["TEST_FAKE_TIER_POOL_TOKENS"] = arm.pool_tokens;
        if (std::string(arm.name) == "final-split") env["TEST_FAKE_CACHE_TOKENS"] = "8192";
        if (std::string(arm.name) == "final-split-smaller") env["TEST_FAKE_CACHE_TOKENS"] = "2048";
        if (arm.want_slots) env["TEST_FAKE_WANT_SLOTS"] = arm.want_slots;
        // native_session_inputs zeroes the engine cards' GTT use, so one arm's figure never reaches the next
        const fs::path gtt = g_host / "sys/bus/pci/devices" /
                             native.resolved_values.at("layout").at("engine_cards").at(0).get<std::string>() /
                             "mem_info_gtt_used";
        if (std::string(arm.name) == "fixed-pin-capped") {
            // The first KV request would leave only 152 MiB per rank. The
            // short measurement needs 161 MiB and must be allowed to grow.
            env["TEST_FAKE_CARD_BYTES"] = "1073741824";
            env["TEST_FAKE_SHORT_ROUNDS"] = "1";
            env["TEST_FAKE_FLOOR_BYTES"] = "33554432";
            env["TEST_FAKE_MEASURE_LOG"] = (g_root / "fixed-pin-rounds").string();
        }
        if (arm.gtt_used_mib) {
            std::ofstream(gtt) << arm.gtt_used_mib * 1048576 << '\n';
        }
        const fs::path plan_dir = g_root / (std::string("host-kv-plan-") + arm.name);
        fs::create_directories(plan_dir);
        const auto start = ss::plan_engine_only(native.inputs, plan_dir, bc::test::standalone_plan_hooks());
        const auto manifest = start.admitted;
        const auto& host = manifest->spec.resources.host;
        const Json& service = native.resolved_values.at("service");
        const int64_t context = service.at("max_context"), sessions = service.at("max_sessions");
        // the fake tier: 262144 bytes per 16-token slot, so one full context per session is the whole working set
        const int64_t working_set_mib = (sessions * ((context + 15) / 16) * 262144 + 1048575) / 1048576;
        std::cerr << "host-kv " << arm.name << ": kv_mib " << host.kv_mib << " working set " << working_set_mib << " sessions " << sessions << " context " << context << " verify " << bool(host.kv_tier_verify) << std::endl;
        assert(host.kv_tier_verify);
        if (std::string(arm.name) == "sized") {
            // The 27B layout keeps the automatic tier and adds slots above the measured want of 72.
            assert(host.kv_mib == 96 && host.checkpoint_slots == 144);
            const auto admission = bc::serving::engine_admission_from_manifest(*manifest, false, std::nullopt);
            assert(admission && admission.value().checkpoint_slots == 144);
        }
        else if (std::string(arm.name) == "fixed") assert(host.kv_mib == 64);
        else if (std::string(arm.name) == "session-expression") assert(host.kv_mib == 256);
        else if (std::string(arm.name) == "kv-expression") assert(host.kv_mib == 128);
        else if (std::string(arm.name) == "final-split") assert(host.kv_mib == 256);
        else if (std::string(arm.name) == "final-split-smaller") assert(host.kv_mib == 64);
        else if (std::string(arm.name) == "fixed-capped") assert(host.kv_mib > 0 && host.kv_mib < 200000);
        else if (std::string(arm.name) == "capped") assert(host.kv_mib > 0 && host.kv_mib < 96);
        else if (arm.gtt_used_mib) {
            assert(!manifest->spec.plan.resource_inputs->host_pool_limit_mib);
            assert(host.pool_mib == 1024);
            // 3200 MiB of the pin cap are free: the pools (3 x 1024 MiB) and the checkpoint store come out first
            assert(host.kv_mib > 0 && host.kv_mib < 96);
            std::ofstream(gtt) << "0\n";
        }
        else assert(host.kv_mib > working_set_mib);
    }
}

// RSC59: a tier that nothing states is the larger of 12288 MiB and auto, and comes out as if that one had been stated.
void unstated_host_kv_takes_the_larger_of_the_default_and_auto() {
    for (const char* pool_tokens : {static_cast<const char*>(nullptr), "1000000000"}) {
        std::map<std::string, uint64_t> mib;
        std::map<std::string, bool> asked_auto;   // the start note names the request that sized the tier
        for (const std::string stated : {"", "12288", "auto"}) {
            const std::string name = "unstated-" + stated + (pool_tokens ? "-large" : "-small");
            auto native = bc::test::native_session_inputs(g_host, g_root / name, bc::test::free_port());
            auto& env = native.inputs.native_admission->runtime_overrides;
            auto& decisions = native.inputs.options.decisions;
            std::erase_if(decisions, [](const auto& entry) { return entry.first == "memory.host_kv_mib"; });
            Json described = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
            described["memory"].erase("host-kv-mib");
            env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = described.dump();
            if (!stated.empty()) decisions.emplace_back("memory.host_kv_mib", stated == "auto" ? Json(stated) : Json(std::stoi(stated)));
            if (pool_tokens) env["TEST_FAKE_TIER_POOL_TOKENS"] = pool_tokens;
            const fs::path plan_dir = g_root / (name + "-plan");
            fs::create_directories(plan_dir);
            // The start notes go to stderr: that line names the request the tier was sized from.
            const fs::path log = g_root / (name + ".stderr");
            std::cerr.flush();
            const int saved = ::dup(2), file = ::open(log.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
            assert(saved >= 0 && file >= 0 && ::dup2(file, 2) == 2);
            const auto start = ss::plan_engine_only(native.inputs, plan_dir, bc::test::standalone_plan_hooks());
            std::cerr.flush();
            assert(::dup2(saved, 2) == 2);
            ::close(saved);
            ::close(file);
            mib[stated] = start.admitted->spec.resources.host.kv_mib;
            std::stringstream notes;
            notes << std::ifstream(log).rdbuf();
            assert(notes.str().find("host KV tier (") != std::string::npos);
            asked_auto[stated] = notes.str().find("host KV tier (\"auto\")") != std::string::npos;
            assert((notes.str().find("host KV tier not stated") != std::string::npos) == stated.empty());
            std::cerr << name << ": kv_mib " << mib[stated] << (asked_auto[stated] ? " auto" : " fixed") << std::endl;
        }
        const std::string twin = pool_tokens ? "auto" : "12288";
        assert(!asked_auto["12288"] && asked_auto["auto"]);
        assert(mib[""] == mib[twin] && asked_auto[""] == asked_auto[twin]);
        // With the small pool the two requests differ in size; with the large one both are capped by the fake host.
        assert(pool_tokens || mib["12288"] != mib["auto"]);
    }
}

// RSC44: checkpoint_share = resumable through the writer: the sealed manifest, the start check that admitted it and the
// engine's admission document carry one slot count, above the plan's want; prefix-cache-save is refused with it.
void resumable_checkpoint_store_reaches_the_engine() {
    for (const bool save : {false, true}) {
        const fs::path dir = g_root / (save ? "resumable-save" : "resumable");
        auto native = bc::test::native_session_inputs(g_host, dir, bc::test::free_port());
        auto& env = native.inputs.native_admission->runtime_overrides;
        Json described = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
        described["memory"]["host-kv-mib"] = "auto";
        env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = described.dump();
        env["TEST_FAKE_WANT_SLOTS"] = "8";
        if (save) env["TEST_NATIVE_INSPECT_OPTIONS"] = Json{{"--prefix-cache-save", Json::array({"true"})}}.dump();
        native.inputs.options.calibration_cache = dir / "calibration.toml";
        std::ofstream(native.inputs.options.calibration_cache)
            << "schema_version = 1\n[[entry]]\nkey = \"calibration.checkpoint_share\"\nvalue = \"resumable\"\n"
               "seeded = \"2026-12-24\"\nevidence = \"test\"\n";
        fs::create_directories(dir / "plan");
        try {
            const auto start = ss::plan_engine_only(native.inputs, dir / "plan", bc::test::standalone_plan_hooks());
            assert(!save && "prefix-cache-save with resumable must refuse");
            const auto slots = start.admitted->spec.resources.host.checkpoint_slots;
            assert(slots == 88);   // the plan's want of 8 + half of 64 MiB of VRAM pages and the 96 MiB tier, 1 MiB each
            const auto admission = bc::serving::engine_admission_from_manifest(*start.admitted, false, std::nullopt);
            assert(admission && admission.value().checkpoint_slots == slots);
        } catch (const std::exception& e) {
            if (!save) throw;
            assert(std::string(e.what()).find("prefix-cache-save is not available") != std::string::npos);
        }
    }
}

// RUM36 slice 2: a start measures once; when that measure's rank receipt says the engine ranks can hold N > 0 routed experts it
// measures once more with them reserved, and a remeasure that fails or no longer holds them falls back to the single-pass plan.
// N = 0 (no room, or a receipt without the plane facts) seals the first measure: the same plan a single pass always made.
void engine_first_remeasure_is_derived_and_falls_back() {
    struct Arm {
        const char* name;
        std::map<std::string, std::string> env;   // the fake engine's receipt: TEST_FAKE_EXPERT_* and TEST_FAKE_FAIL_NTH_MEASURE
        int extra_measures;                       // measuring engines beyond what the single-pass start of this fixture runs
        uint64_t units;                           // spec.handoff.placement.engine_resident_units of the sealed manifest
    };
    int single_pass_measures = 0;   // the no-facts arm: the fixture's host pool change makes this more than one
    std::map<std::string, std::string> single_pass_plan;   // the sealed engine plan of each arm
    std::map<std::string, size_t> plan_files;   // what each arm's run folder holds
    for (const char* name : {"no-facts", "no-room", "big-card", "helper-empty", "tail-empty", "tail-no-fit", "derived", "engine-runners", "remeasure-fails", "room-shrinks", "room-shrinks-again", "holds-all", "pool-moves"}) {
        const std::string n = name;
        const std::string after = std::to_string(single_pass_measures + 1);   // the first measure after the derivation
        // The ranks could hold far more than the model routes: the helpers keep their first-measure count and the engine
        // reserves the rest (nothing to reserve when the helpers held every one), never the whole model.
        // Every measure with a different reservation needs its own host pool, as the real ones do: the first measure's change,
        // the reserved measure's and the refined measure's are three, more than one measure's budget of changes.
        Arm arm = n == "pool-moves" ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "2"}, {"TEST_FAKE_EXPERT_ROOM", "9"},
                                                  {"TEST_FAKE_EXPERT_ROOM_AFTER", "3"}, {"TEST_FAKE_EXPERT_ROOM_AFTER_FROM", after},
                                                  {"TEST_FAKE_ARENA_BYTES_AFTER", "3145728"}, {"TEST_FAKE_ARENA_BYTES_AFTER_FROM", after},
                                                  {"TEST_FAKE_ARENA_BYTES_LATER", "9437184"},
                                                  {"TEST_FAKE_ARENA_BYTES_LATER_FROM", std::to_string(single_pass_measures + 3)}},
                                            4, 1}
                : n == "holds-all"  ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "1"}, {"TEST_FAKE_EXPERT_ROOM", "500"},
                                                  {"TEST_FAKE_CARD_BYTES", "1000"}}, 0, 0}
                // 63 of the model's 64 routed experts reserved: one of the two helpers would have none (RSC51)
                : n == "helper-empty" || n == "tail-empty" || n == "tail-no-fit"
                    ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "1"}, {"TEST_FAKE_EXPERT_ROOM", n == "tail-no-fit" ? "41" : "63"},
                                 {"TEST_FAKE_CARD_BYTES", "1000"}}, n == "tail-empty" ? 2 : 0,
                                                                  n == "tail-empty" ? uint64_t{22} : uint64_t{0}}
                // the single pass on the same fake card as helper-empty: the fake plan states the card's size
                : n == "big-card"   ? Arm{name, {{"TEST_FAKE_CARD_BYTES", "1000"}}, 0, 0}
                : n == "no-facts"   ? Arm{name, {}, 0, 0}
                : n == "no-room"    ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "2"}, {"TEST_FAKE_EXPERT_ROOM", "1"}}, 0, 0}
                : n == "derived"    ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "2"}, {"TEST_FAKE_EXPERT_ROOM", "9"}}, 2, 4}
                // ENG29: the measuring engine holds the helpers and exits without teardown, so its transport outlives each measure
                : n == "engine-runners"
                    ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "2"}, {"TEST_FAKE_EXPERT_ROOM", "9"}}, 2, 4}
                : n == "remeasure-fails"
                    ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "2"}, {"TEST_FAKE_EXPERT_ROOM", "9"}, {"TEST_FAKE_FAIL_NTH_MEASURE", after}}, 3, 0}
                : n == "room-shrinks"   // the remeasure holds 1 of the 4 reserved: one more measure with 1 reserved holds it
                    ? Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "2"}, {"TEST_FAKE_EXPERT_ROOM", "9"},
                                 {"TEST_FAKE_EXPERT_ROOM_AFTER", "3"}, {"TEST_FAKE_EXPERT_ROOM_AFTER_FROM", after}}, 3, 1}
                    // ...and when the refined measure holds even less (no room at all), the start falls back to the single pass
                    : Arm{name, {{"TEST_FAKE_EXPERT_UNIT", "2"}, {"TEST_FAKE_EXPERT_ROOM", "9"},
                                 {"TEST_FAKE_EXPERT_ROOM_AFTER", "3"}, {"TEST_FAKE_EXPERT_ROOM_AFTER_FROM", after},
                                 {"TEST_FAKE_EXPERT_ROOM_LATER", "1"}, {"TEST_FAKE_EXPERT_ROOM_LATER_FROM", std::to_string(single_pass_measures + 3)}},
                           5, 0};
        auto native = bc::test::native_session_inputs(g_host, g_root / (std::string("engine-first-") + arm.name),
                                                      bc::test::free_port(), Json::object(),
                                                      bc::test::SessionLayout::helpers);
        // With a 1 MiB head the retry takes 41 experts off the reservation, leaving one for the tail.
        // With only 42 experts a one-expert engine reservation fills the head and still leaves the tail empty.
        if (n == "tail-empty" || n == "tail-no-fit") {
            Json layout{{"schema", 1}, {"description", "one head and one tail helper"},
                        {"ranks", Json::array({{{"arch", "gfx1201"}, {"count", 1}}})},
                        {"helpers", Json::array({{{"arch", "gfx1100"}, {"count", 1}, {"placement", "head"}},
                                                 {{"arch", "gfx1100"}, {"count", 1}, {"placement", "tail"}}})}};
            native.inputs.native_admission->runtime_overrides["TEST_NATIVE_INSPECT_XBIGCHERRY"] = layout.dump();
        }
        if (n == "tail-no-fit") {
            const auto model = g_host / "tail-no-fit.rad";
            const auto heat = g_host / "tail-no-fit.hot-first";
            bc::test::write_rad(model, 3, 14, 128, 128, {});
            const std::vector<uint32_t> counts(128 * 14, 0);
            std::ofstream(heat, std::ios::binary)
                .write(reinterpret_cast<const char*>(counts.data()), static_cast<std::streamsize>(counts.size() * sizeof counts[0]));
            native.yaml_bytes = "cards: [0]\nmodels:\n  tiny: {model: " + Json(model.string()).dump() + "}\n";
            std::ofstream(native.yaml, std::ios::binary) << native.yaml_bytes;
            auto& overrides = native.inputs.native_admission->runtime_overrides;
            overrides["TEST_NATIVE_INSPECT_MODEL"] = model.string();
            overrides["TEST_NATIVE_INSPECT_EXPECT_YAML"] = native.yaml_bytes;
            for (auto& [name, value] : native.inputs.options.decisions) {
                if (name == "engine.model") value = model.string();
                if (name == "handoff.heat") value = heat.string();
            }
        }
        if (n == "engine-runners") native.inputs.options.decisions.emplace_back("helper.run", "engine");
        const fs::path log = g_root / (std::string("engine-first-") + arm.name + ".measures");
        auto& env = native.inputs.native_admission->runtime_overrides;
        env["TEST_FAKE_MEASURE_LOG"] = log.string();
        for (const auto& [key, value] : arm.env) env[key] = value;
        const fs::path plan_dir = g_root / (std::string("engine-first-plan-") + arm.name);
        fs::create_directories(plan_dir);
        const auto describe = [&] {
            auto preflight = native.inputs;
            preflight.native_preflight = true;
            const fs::path scratch = plan_dir / "explain";
            fs::create_directories(scratch);
            const auto preview = ss::plan_engine_only(preflight, scratch, {});
            assert(preview.argv.empty() && preview.helpers.empty());
            if (preview.summary.contains("expert_placement_error"))
                throw std::runtime_error(preview.summary.at("expert_placement_error").get<std::string>());
            return preview.summary.at("expert_placement");
        };
        if (n == "derived") {
            const auto preview = describe();
            assert(preview.at(0).at("from") == "estimated, measured at the first start");
            assert(preview.back().at("card") == "RAM" && preview.back().at("planned").is_null());
            assert(!fs::exists(log));
        }
        std::ostringstream said;
        auto* const console = std::cerr.rdbuf(said.rdbuf());
        const auto start = [&] {
            try {
                return ss::plan_engine_only(native.inputs, plan_dir, bc::test::standalone_plan_hooks());
            } catch (...) {   // what was said is the only account of why the plan was not made
                std::cerr.rdbuf(console);
                std::cerr << said.str();
                throw;
            }
        }();
        std::cerr.rdbuf(console);
        std::cerr << said.str();
        // A measuring helper's log is named by the second it starts in, so two measures leave one file or two.
        for (const auto& item : fs::recursive_directory_iterator(plan_dir))
            plan_files[n] += item.is_regular_file() &&
                item.path().filename().string().find("-measuring-") == std::string::npos;
        if (n == "helper-empty" || n == "tail-no-fit") {
            std::ifstream counted(log);
            std::cerr << "test: " << n << " measures="
                      << std::count(std::istreambuf_iterator<char>(counted), std::istreambuf_iterator<char>(), '\n')
                      << " no-facts measures=" << single_pass_measures << std::endl;
            std::cerr << "test: " << n << " unplannable=" << start.summary.value("engine_first_unplannable", "") << std::endl;
            assert(start.summary.value("engine_first_unplannable", "")
                       .find(n == "tail-no-fit" ? "would own no experts" : "owned-expert selection refused") != std::string::npos);
            const std::string rejected = n == "tail-no-fit" ? "41" : "63";
            assert(said.str().find("engine-first helper_would_be_empty: reserving " + rejected + " experts") != std::string::npos);
            assert(said.str().find("engine_first_fallback") == std::string::npos);
            assert(said.str().find("could not be planned") == std::string::npos);
            if (n == "helper-empty")
                assert(plan_files.at(n) == plan_files.at("big-card")); // the probe leaves nothing behind
        } else if (n == "tail-empty") {
            assert(start.summary.value("engine_first_unplannable", "").empty());
            assert(said.str().find("reduced the reservation from 63 to 22 experts") != std::string::npos);
            const auto& helpers = start.admitted->spec.plan.owner_map.helpers;
            assert(helpers.size() == 2 && helpers[0].count == 41 && helpers[1].count == 1);
        }
        int measures = 0;
        {
            std::ifstream seen(log);
            for (std::string line; std::getline(seen, line);) ++measures;
        }
        if (n == "no-facts") single_pass_measures = measures;
        if (n == "engine-runners") {
            const auto& left = start.admitted->spec.handoff->transport.shm;
            assert(start.helpers.empty() && ::shm_open(left.c_str(), O_RDONLY | O_CLOEXEC, 0) < 0 && errno == ENOENT);
        }
        const auto& spec = start.admitted->spec;
        const uint64_t units = spec.handoff ? static_cast<uint64_t>(spec.handoff->placement.engine_resident_units.value_or(0)) : 0;
        std::cerr << "engine-first " << arm.name << ": measures " << measures << " units " << units << std::endl;
        assert(measures == single_pass_measures + arm.extra_measures);
        assert(units == arm.units);
        assert(spec.plan.engine_memory);
        if (n == "derived") {
            const auto preview = describe();
            assert(preview.at(0).at("planned") == units && preview.at(0).at("from") == "stored plan");
            for (size_t i = 0; i < spec.plan.owner_map.helpers.size(); ++i)
                assert(preview.at(i + 1).at("planned") == spec.plan.owner_map.helpers[i].count);
            std::ifstream seen(log);
            assert(std::count(std::istreambuf_iterator<char>(seen), std::istreambuf_iterator<char>(), '\n') == measures);
        }
        single_pass_plan[arm.name] = bc::serving::v2::encode(spec.plan.engine_memory->expected).dump();
    }
    // N = 0 and every fallback seal what a single pass seals: the first measure's plan, byte for byte (the fake plan does not
    // depend on the reservation), so a start never regresses against today.
    assert(single_pass_plan.at("no-room") == single_pass_plan.at("no-facts"));
    assert(single_pass_plan.at("helper-empty") == single_pass_plan.at("big-card"));
    assert(single_pass_plan.at("remeasure-fails") == single_pass_plan.at("no-facts"));
    assert(single_pass_plan.at("room-shrinks-again") == single_pass_plan.at("no-facts"));
}

// ENG29 S4: helpers inside the engine report their card's room in the engine's log. Without room for the derived budget the start
// plans once more with what the cards have, as it does when a helper process refuses.
void runners_without_room_are_planned_again() {
    for (const int64_t room : {int64_t{0}, int64_t{600}}) {
        const std::string name = "runner-room-" + std::to_string(room);
        auto native = bc::test::native_session_inputs(g_host, g_root / name, bc::test::free_port(), Json::object(),
                                                      bc::test::SessionLayout::helpers);
        native.inputs.options.decisions.emplace_back("helper.run", "engine");
        std::erase_if(native.inputs.options.decisions,   // stated budgets are never changed; derived ones are
                      [](const auto& decision) { return decision.first == "memory.helper_budgets_mib"; });
        native.inputs.options.helper_memory = g_root / (name + ".json");
        if (room) native.inputs.native_admission->runtime_overrides["TEST_FAKE_RUNNER_ROOM_MIB"] = std::to_string(room);
        const fs::path plan_dir = g_root / (name + "-plan");
        fs::create_directories(plan_dir);
        const auto start = ss::plan_engine_only(native.inputs, plan_dir, bc::test::standalone_plan_hooks());
        const auto& helpers = start.admitted->spec.processes.helpers;
        assert(!helpers.empty());
        for (const auto& helper : helpers) {
            std::cerr << "test: " << name << " budget " << helper.vram_budget_mib << std::endl;
            assert(room ? helper.vram_budget_mib == room : helper.vram_budget_mib > 600);
        }
    }
}

// NCK27: every rank holds all its experts, so the start measures with no host pool. An engine that refuses that budget
// gets the ordinary pool for the rest of the start, once, and zero is not tried again.
void zero_pool_that_does_not_hold_falls_back() {
    // The shared engine-only model is dense; this case needs routed experts for a rank to hold. It is put back after.
    const fs::path model = g_host / "session-model.rad", dense = g_host / "session-model.dense";
    if (fs::exists(model)) fs::rename(model, dense);
    bc::test::write_rad(model, 4, 16, 128, 128, {});
    for (const bool refuses : {false, true}) {
        const std::string name = refuses ? "zero-pool-refused" : "zero-pool";
        auto native = bc::test::native_session_inputs(g_host, g_root / name, bc::test::free_port(), Json::object(),
                                                      bc::test::SessionLayout::engine_only);
        const fs::path log = g_root / (name + ".measures");
        auto& env = native.inputs.native_admission->runtime_overrides;
        env["TEST_FAKE_MEASURE_LOG"] = log.string();
        env["TEST_FAKE_HELD_EXPERTS"] = "1";
        if (refuses) env["TEST_FAKE_REFUSE_ZERO_POOL"] = "1";
        const fs::path plan_dir = g_root / (name + "-plan");
        fs::create_directories(plan_dir);
        std::ostringstream said;
        auto* const console = std::cerr.rdbuf(said.rdbuf());
        const auto start = ss::plan_engine_only(native.inputs, plan_dir, bc::test::standalone_plan_hooks());
        std::cerr.rdbuf(console);
        std::cerr << said.str();
        const auto pool = start.admitted->spec.resources.host.pool_mib;
        const std::string told = said.str();
        const auto warned = told.find("WARNING a zero host pool does not hold");
        std::cerr << "test: " << name << " pool=" << pool << std::endl;
        assert(refuses ? pool > 0 : pool == 0);
        assert((warned != std::string::npos) == refuses);
        if (refuses) assert(told.find("WARNING a zero host pool", warned + 1) == std::string::npos);
    }
    fs::remove(model);
    if (fs::exists(dense)) fs::rename(dense, model);
}

// RSC51: a start whose configuration was measured before begins with the host pool that measurement needed. The first
// pool is all the record decides: every arm seals the same pool and plan, and only the number of measuring starts differs.
void predicted_host_pool_saves_a_round() {
    int base_measures = 0;
    int64_t sealed_pool = 0;
    std::string sealed_plan;
    ss::PoolTerms measured;
    for (const std::string arm : {"no-record", "key-changed", "unwritable", "right-terms", "other-model", "wrong-terms", "above-total", "preflight-refused", "engine-refused", "writer-refused", "draft-inputs-changed", "measured-inputs-changed"}) {
        // "key-changed" starts in the first arm's work root with another configured pool: the key moves, so the stored plan
        // is not found; the record, which is by the config's name, is.
        const bool again = arm == "key-changed";
        auto native = bc::test::native_session_inputs(g_host, g_root / ("pool-terms-" + (again ? std::string("no-record") : arm)),
                                                      bc::test::free_port(), Json::object(), bc::test::SessionLayout::helpers);
        if (again) {
            bool changed = false;
            for (auto& [key, value] : native.inputs.options.decisions)
                if (key == "memory.host_pool_mib") value = 1536, changed = true;
            assert(changed);
        }
        const fs::path log = g_root / ("pool-terms-" + arm + ".measures");
        auto& env = native.inputs.native_admission->runtime_overrides;
        env["TEST_FAKE_MEASURE_LOG"] = log.string();
        const fs::path record = ss::pool_terms_path(native.inputs.work_root, native.inputs.named_config);
        if (arm == "unwritable") fs::create_directories(record);   // a folder where the record would be renamed to
        else if (arm != "no-record" && !again) {
            ss::PoolTerms terms = measured;
            if (arm == "other-model") terms.model_digest = bc::serving::sha256_hex("another model");
            if (arm == "wrong-terms" || arm == "engine-refused" || arm == "writer-refused" || arm == "draft-inputs-changed" ||
                arm == "measured-inputs-changed") terms.embedding_bytes += int64_t(256) << 20;
            if (arm == "above-total") terms.embedding_bytes = int64_t(1) << 40;          // no resolver takes it
            if (arm == "preflight-refused") terms.embedding_bytes = int64_t(100) << 30;  // within MemTotal, above MemAvailable
            ss::write_pool_terms(record, terms);
        }
        if (arm == "engine-refused") env["TEST_FAKE_ROOM_REFUSE_NTH_MEASURE"] = "1";
        if (arm == "writer-refused") env["TEST_FAKE_NO_ROOM_NTH_MEASURE"] = "1";
        const fs::path run = g_root / ("pool-terms-run-" + arm);
        fs::create_directories(run);
        auto hooks = bc::test::standalone_plan_hooks();
        // Changed inputs on the predicted round: the second draft, or the first measured write, is that round's.
        int drafts = 0, finals = 0;
        const bool draft_changed = arm == "draft-inputs-changed", measured_changed = arm == "measured-inputs-changed";
        if (draft_changed || measured_changed)
            hooks.writer_request = [&](bc::serving::NativeWriterRequest& request) {
                if (request.unmeasured ? (++drafts == 2 && draft_changed) : (++finals == 1 && measured_changed))
                    request.expected_plan_key = "changed";
            };
        const auto count_measures = [&] {
            int n = 0;
            std::ifstream seen(log);
            for (std::string line; std::getline(seen, line);) ++n;
            return n;
        };
        if (draft_changed || measured_changed) {
            std::string why;
            try {
                (void)ss::plan_engine_only(native.inputs, run, hooks);
            } catch (const ss::PlanFailed& failed) {
                why = failed.what();
            }
            std::cerr << "pool-terms " << arm << ": measures " << count_measures() << " " << why << std::endl;
            assert(why.find("differ from the session's frozen plan key") != std::string::npos);
            assert(drafts == 2 && finals == (measured_changed ? 1 : 0));   // no retry with the configured pool
            assert(count_measures() == (measured_changed ? 1 : 0));
            continue;
        }
        const auto start = ss::plan_engine_only(native.inputs, run, hooks);
        const int measures = count_measures();
        const auto& spec = start.admitted->spec;
        std::cerr << "pool-terms " << arm << ": measures " << measures << " pool " << spec.resources.host.pool_mib << std::endl;
        const std::string plan = bc::serving::v2::encode(spec.plan.engine_memory->expected).dump();
        if (arm == "unwritable") {   // one log line, and the start is as without a record
            assert(measures == base_measures && plan == sealed_plan);
            continue;
        }
        const auto written = ss::read_pool_terms(record, [&] {
            const auto text = Json::parse(std::ifstream(record));
            return text.at("model_digest").get<std::string>();
        }());
        assert(written && spec.plan.resource_inputs &&
               written->embedding_bytes == spec.plan.resource_inputs->host_embedding_bytes &&
               written->staging_bytes == spec.plan.resource_inputs->staging_bytes);
        if (arm == "no-record") {
            base_measures = measures;
            sealed_pool = spec.resources.host.pool_mib;
            sealed_plan = plan;
            measured = *written;
            assert(base_measures >= 2);   // the fixture's configured pool is not the measured one
            continue;
        }
        assert(spec.resources.host.pool_mib == sealed_pool && plan == sealed_plan);
        if (arm == "right-terms" || again) assert(measures == base_measures - 1);
        else if (arm == "engine-refused" || arm == "writer-refused") assert(measures == base_measures + 1);   // the refused one, then as without a record
        else assert(measures == base_measures);   // ignored, one wrong round in place of another, or refused before starting
    }
}

void premeasurement_manifest_hook_integration() {
    // One owner, one run, and one manifest admission *before* measuring.
    // Explicit fake hooks record their sequencing without ever touching sysfs.
    for (const std::string stage : {"normal", "begin_error", "ignored_begin_error", "verify_throw",
                                    "loaded_error", "runtime_throw", "watch_error", "exit_throw"}) {
        Case c("manifest-" + stage);
        const fs::path trace = c.run / "hooks.trace";
        const auto log = [trace](const std::string& value) {
            std::ofstream out(trace, std::ios::app);
            out << value << '\n';
            if (!out)
                throw std::runtime_error("cannot record integration hook");
        };
        const auto previous = c.session.plan;
        c.session.plan = [previous, stage](const fs::path& run, const ss::Hooks& hooks) -> ss::EngineStart {
            const fs::path provisional = run / "provisional-v2.json";
            std::ofstream(provisional) << "{\"premeasured\":true}";
            const auto admission = hooks.admit_power.invoke("integration.admit_power", provisional,
                                                            bc::serving::v2::Manifest{}, bc::serving::v2::PlanUse::measuring);
            if (!admission)
                throw ss::PlanFailed(admission.error().message);
            if (admission.value() && stage != "ignored_begin_error")
                throw ss::PlanFailed(admission.value()->message);
            return previous.require("integration.base_plan", run, hooks);
        };
        c.session.power_hook.begin_manifest =
            [stage, log](const fs::path&, const bc::serving::v2::Manifest&, bc::serving::v2::PlanUse use) -> bc::serving::v2::Status {
            assert(use == bc::serving::v2::PlanUse::measuring);
            log("begin");
            if (stage == "begin_error" || stage == "ignored_begin_error")
                return bc::serving::v2::make_error(bc::serving::v2::ConfigErrorCode::admission_refused,
                                                   "integration", "begin refused");
            return std::nullopt;
        };
        c.session.power_hook.verify_serving = [stage,
                                               log](const fs::path& manifest) -> bc::serving::v2::Status {
            assert(manifest.string().rfind("/proc/self/fd/", 0) == 0); // the sealed descriptor, never a path
            log("verify");
            if (stage == "verify_throw")
                throw 91; // NOLINT(bugprone-std-exception-baseclass): injected nonstandard callback
            return std::nullopt;
        };
        c.session.power_hook.gfxoff_window = [stage, log](bool loaded) -> bc::serving::v2::Status {
            log(loaded ? "loaded_idle" : "floor");
            if (stage == "loaded_error" && loaded)
                return bc::serving::v2::make_error(bc::serving::v2::ConfigErrorCode::io_failure,
                                                   "integration.gfxoff", "receipt persistence failed");
            return std::nullopt;
        };
        c.session.power_hook.verified_exit = [stage, log, &c] {
            assert(c.engine_pid() <= 0 || gone(c.engine_pid()));
            log("verified_exit");
            if (stage == "exit_throw")
                throw 37; // NOLINT(bugprone-std-exception-baseclass): injected nonstandard callback
        };
        c.session.power_hook.restore = [log, &c]() -> bc::serving::v2::Status {
            assert(c.engine_pid() <= 0 || gone(c.engine_pid()));
            log("finish");
            return std::nullopt;
        };
        c.session.runtime_guard = [stage, log](const ss::EngineStart&,
                                               const fs::path&) -> bc::serving::v2::Status {
            log("runtime_start");
            if (stage == "runtime_throw")
                throw 91; // NOLINT(bugprone-std-exception-baseclass): injected nonstandard callback
            return std::nullopt;
        };
        c.session.runtime_watch = [stage, log]() -> bc::serving::v2::Status {
            log("watch");
            if (stage == "watch_error")
                return bc::serving::v2::make_error(bc::serving::v2::ConfigErrorCode::admission_refused,
                                                   "integration.live", "live policy degraded");
            return std::nullopt;
        };
        const pid_t owner = c.owner();
        if (stage == "normal" || stage == "exit_throw") {
            c.wait_state({"running"});
            const auto stopped = ss::control(c.run, "stop", 10s);
            assert(stopped && stopped->value("ok", true) == (stage == "normal"));
            assert((exit_code(owner) == 0) == (stage == "normal"));
        } else {
            assert(exit_code(owner) != 0);
        }
        if (stage != "normal")
            assert(c.record().value("state", "") == "failed");
        const std::string events = text(trace);
        const auto begin = events.find("begin\n");
        const auto verified = events.find("verified_exit\n");
        const auto finish = events.find("finish\n");
        assert(begin == 0 && verified != std::string::npos && finish != std::string::npos && verified < finish);
        if (stage == "begin_error" || stage == "ignored_begin_error" || stage == "verify_throw") {
            assert(c.record().value("processes", Json::array()).empty());
        } else {
            assert(events.find("floor\n") != std::string::npos &&
                   events.find("loaded_idle\n") != std::string::npos);
            for (const auto& child : c.record().value("processes", Json::array()))
                assert(gone(child.at("pid").get<pid_t>()));
        }
        assert(events.find("verify\n") == std::string::npos || events.find("verify\n") > begin);
    }
}

// MRC09 S2: card-free integration with the same owner stop path as production.
Json recorder_fixture() {
    const Json field = {
        {"name", "counter"}, {"type", "i64"}, {"unit", "entries"},
        {"kind", "counter"}, {"phase", "decode"}, {"better", "higher"},
        {"comparable", true},
    };
    return {
        {"recorder_schema", 1}, {"engine_instance", 17},
        {"process", {{"start_mono_ns", 1}, {"generation", 1},
                     {"model_instance", "TestModel"}, {"clock_domain", "steady"}}},
        {"capture", {{"sequence", 1}, {"start_mono_ns", 2},
                     {"end_mono_ns", 3}, {"final", false}}},
        {"complete", true},
        {"providers", Json::array({
            {{"namespace", "first_provider"}, {"data_version", 1},
             {"status", "ok"}, {"fields", Json::array({field})},
             {"values", {{"counter", 22}}}},
            {{"namespace", "second_provider"}, {"data_version", 1},
             {"status", "ok"}, {"fields", Json::array({field})},
             {"values", {{"counter", 3}}}}
        })},
    };
}

void recorder_capture_contract_rejects_ambiguous_json() {
    namespace rc = bc::serving::session::recorder_capture;
    Json fixture = recorder_fixture();
    const std::string raw = fixture.dump();
    assert(rc::prepare(raw).receipt.at("complete") == true);
    std::string duplicate = raw;
    const auto at = duplicate.find("\"recorder_schema\":1");
    assert(at != std::string::npos);
    duplicate.replace(at, std::strlen("\"recorder_schema\":1"),
                      "\"recorder_schema\":1,\"recorder_schema\":1");
    bool rejected = false;
    try { (void)rc::prepare(duplicate); } catch (const std::exception&) { rejected = true; }
    assert(rejected);
    fixture["process"]["model_instance"] = "unsupported model path";
    rejected = false;
    try { (void)rc::prepare(fixture.dump()); } catch (const std::exception&) { rejected = true; }
    assert(rejected);
}

void recorder_sigint_timeout_keeps_end_capture() {
    Case c("recorder-sigint-timeout");
    c.behaviour["ignore_sigint"] = true;
    c.behaviour["recorder_snapshot"] = recorder_fixture();
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const auto result = ss::control(c.run, "stop", 10s);
    assert(result && result->value("ok", false));
    assert(exit_code(owner) == 0);
    assert(c.record().at("recorder").at("status") == "available");
    assert(Json::parse(text(c.run / "recorder.snapshot.v1.json")) == recorder_fixture());
}

void recorder_parallel_endpoint_pulls_then_final_owner_snapshot() {
    Case c("recorder-parallel-pulls");
    c.behaviour["recorder_snapshot"] = recorder_fixture();
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    std::promise<void> release;
    const std::shared_future<void> go = release.get_future().share();
    std::vector<std::thread> callers;
    for (int i = 0; i < 6; ++i) {
        callers.emplace_back([&] {
            go.get();
            const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
            assert(fd >= 0);
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = htons(static_cast<uint16_t>(c.port));
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
            assert(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0);
            const std::string request =
                "GET /admin/recorder/snapshot?model=TestModel HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\nConnection: close\r\n\r\n";
            assert(::send(fd, request.data(), request.size(), MSG_NOSIGNAL) ==
                   static_cast<ssize_t>(request.size()));
            std::string result;
            char buffer[1024];
            for (ssize_t n; (n = ::recv(fd, buffer, sizeof buffer, 0)) > 0;)
                result.append(buffer, static_cast<std::size_t>(n));
            ::close(fd);
            assert(result.rfind("HTTP/1.1 200", 0) == 0);
            const auto split = result.find("\r\n\r\n");
            assert(split != std::string::npos);
            assert(Json::parse(result.substr(split + 4)) == recorder_fixture());
        });
    }
    release.set_value();
    for (auto& caller : callers) caller.join();
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(owner) == 0);
    assert(c.record().at("recorder").at("status") == "available");
    assert(Json::parse(text(c.run / "recorder.snapshot.v1.json")) == recorder_fixture());
}

void recorder_normal_stop_and_concurrent_validation() {
    Case c("recorder-stop");
    c.behaviour["recorder_snapshot"] = recorder_fixture();
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    assert(c.record().at("recorder").at("status") == "unavailable");
    assert(c.record().at("recorder").at("reason") == "capture_incomplete");
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(owner) == 0);
    const auto receipt = c.record().at("recorder");
    assert(receipt.at("status") == "available");
    assert(receipt.at("captured_before_stop") == true);
    assert(receipt.at("complete") == true);
    const std::string raw = text(c.run / receipt.at("file").get<std::string>());
    assert(raw.size() == receipt.at("size_bytes").get<std::size_t>());
    assert(Json::parse(raw) == recorder_fixture());
    assert(raw.size() <= bc::serving::session::recorder_capture::prepare(raw).maximum_bytes);
    std::vector<std::thread> readers;
    for (int i = 0; i < 8; ++i)
        readers.emplace_back([&] {
            for (int j = 0; j < 30; ++j)
                assert(bc::serving::session::recorder_capture::prepare(raw).receipt.at("complete") == true);
        });
    for (auto& reader : readers) reader.join();
}

void recorder_partial_and_missing_provider() {
    Case c("recorder-partial");
    Json snapshot = recorder_fixture();
    snapshot["complete"] = false;
    snapshot["providers"][0]["status"] = "unavailable";
    snapshot["providers"][0]["reason"] = "not_ready";
    snapshot["providers"][0]["values"] = Json::object();
    c.behaviour["recorder_snapshot"] = snapshot;
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    assert(ss::control(c.run, "stop", 10s)->value("ok", false));
    assert(exit_code(owner) == 0);
    const auto receipt = c.record().at("recorder");
    assert(receipt.at("status") == "available" && receipt.at("complete") == false);
    assert(receipt.at("providers")[0]["status"] == "unavailable");
    assert(receipt.at("providers")[1]["status"] == "ok");
    assert(!Json::parse(text(c.run / "recorder.snapshot.v1.json"))["providers"][0]["values"].size());
}

void recorder_early_exit_no_fake_totals() {
    Case c("recorder-exit");
    c.behaviour["recorder_snapshot"] = recorder_fixture();
    c.behaviour["die_after_ms"] = 1200;
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    c.wait_state({"failed"});
    assert(exit_code(owner) != 0);
    const auto receipt = c.record().at("recorder");
    assert(receipt.at("status") == "unavailable");
    assert(receipt.at("reason") == "process_exited");
    assert(!fs::exists(c.run / "recorder.snapshot.v1.json"));
}

void recorder_timeout_and_write_failure() {
    for (const bool blocked_write : {false, true}) {
        Case c(blocked_write ? "recorder-write-fail" : "recorder-timeout");
        c.behaviour["recorder_snapshot"] = recorder_fixture();
        if (!blocked_write) c.behaviour["recorder_delay_ms"] = 350;
        const pid_t owner = c.owner();
        c.wait_state({"running"});
        if (blocked_write)
            assert(fs::create_directory(c.run / "recorder.snapshot.v1.json.tmp"));
        assert(ss::control(c.run, "stop", 10s)->value("ok", false));
        assert(exit_code(owner) == 0);
        const auto receipt = c.record().at("recorder");
        assert(receipt.at("status") == "unavailable");
        assert(receipt.at("reason") == (blocked_write ? "snapshot_error" : "timeout"));
        assert(!fs::is_regular_file(c.run / "recorder.snapshot.v1.json"));
    }
}

void recorder_owner_death_stays_incomplete() {
    Case c("recorder-owner-dies");
    c.behaviour["recorder_snapshot"] = recorder_fixture();
    const pid_t owner = c.owner();
    c.wait_state({"running"});
    const int engine = c.engine_pid();
    ::kill(owner, SIGKILL);
    assert(exit_code(owner) != 0);
    assert(c.record().at("recorder").at("status") == "unavailable");
    assert(c.record().at("recorder").at("reason") == "capture_incomplete");
    assert(!fs::exists(c.run / "recorder.snapshot.v1.json"));
    ::kill(engine, SIGKILL);
}

// `stop` is answered only after the engine's cards gave their VRAM back (RUM43). The cards the engine takes hold VRAM when
// the stop is asked; the wait hook (run in the owner) lets them fall over several reads, one rank later than the other;
// the reply comes after the last of them. A card the engine does not take, however full, neither delays the stop nor
// blocks the start; a card that never releases fails the stop with the numbers while power is still restored and a
// durable `failed` state is written; a counter that cannot be read at launch refuses the start naming the card; cards
// that release at once cost no wait. (That the next start then replays its stored plan is the card evidence of the PR.)
void stop_waits_for_the_engines_cards() {
    const uint64_t mib = uint64_t{1024} * 1024;
    const auto counter = [](const std::string& bdf) { return g_host / "sys/bus/pci/devices" / bdf / "mem_info_vram_used"; };
    const auto set_counter = [&](const std::string& bdf, uint64_t bytes) {
        std::ofstream(counter(bdf), std::ios::trunc) << bytes << "\n";
    };
    const auto read_counter = [&](const std::string& bdf) {
        std::ifstream in(counter(bdf));
        uint64_t v = 0;
        in >> v;
        return v;
    };
    std::vector<std::string> all;
    for (const auto& d : fs::directory_iterator(g_host / "sys/bus/pci/devices")) all.push_back(d.path().filename().string());
    assert(all.size() == 4);
    for (const std::string mode : {"decays", "never", "instant", "unused-card-full", "unreadable"}) {
        for (const auto& bdf : all) set_counter(bdf, 128 * mib);          // the baseline every card idles at
        Case c("cards-" + mode);
        c.capture_owner_log = true;
        c.prepare();
        const auto manifest = c.prepared.admitted_manifest();
        assert(manifest);
        const std::vector<std::string> engine = manifest.value().spec.processes.engine.device.gpus;
        assert(!engine.empty() && engine.size() < all.size());
        std::string unused;
        for (const auto& bdf : all)
            if (std::find(engine.begin(), engine.end(), bdf) == engine.end()) unused = bdf;
        assert(!unused.empty());
        c.session.card_sys_root = g_host;
        const fs::path waits = c.run / "waits";
        const fs::path restored = c.run / "power-restored";
        c.session.power_hook.apply = []() -> bc::serving::v2::Status { return std::nullopt; };
        c.session.power_hook.restore = [restored]() -> bc::serving::v2::Status {
            std::ofstream(restored) << "restored\n";
            return std::nullopt;
        };
        const std::string first = engine.front(), last = engine.back();
        c.session.card_release.wait = [&, mode, waits, last, engine](std::chrono::milliseconds) {
            int n = 0;
            {
                std::ifstream in(waits);
                in >> n;
            }
            std::ofstream(waits, std::ios::trunc) << ++n << "\n";
            if (mode == "decays") {                                    // the last rank releases two reads after the first
                for (const auto& bdf : engine)
                    if (bdf != last && n >= 2) set_counter(bdf, 128 * mib);
                if (n >= 4) set_counter(last, 128 * mib);
            }
            return true;
        };
        if (mode == "unreadable") {
            std::filesystem::remove(counter(first));                   // the selected card's counter cannot be read at launch
            const pid_t owner = c.owner();
            assert(exit_code(owner) != 0);
            assert(any_error_contains(c.record(), first));
            assert(!fs::exists(waits));
            continue;
        }
        const pid_t owner = c.owner();
        c.wait_state({"running"});
        if (mode == "unused-card-full") set_counter(unused, 20000 * mib);   // another actor's job on a card the engine does not take
        if (mode == "decays" || mode == "never")
            for (const auto& bdf : engine) set_counter(bdf, 2048 * mib);    // the engine's VRAM, still held when the stop comes
        const auto started = std::chrono::steady_clock::now();
        const auto stopped = ss::control(c.run, "stop", 10s);
        const auto took = std::chrono::steady_clock::now() - started;
        assert(stopped);
        const int code = exit_code(owner);
        const Json record = c.record();
        int n = 0;
        {
            std::ifstream in(waits);
            in >> n;
        }
        if (mode == "never") {
            assert(!stopped->value("ok", true) && code != 0);
            assert(record.value("state", "") == "failed");                // a durable terminal record
            assert(fs::exists(restored));                                  // power restored all the same
            assert(any_error_contains(record, "the engine's cards did not release their VRAM"));
            assert(any_error_contains(record, "ceiling="));
            assert(took >= c.session.timing.stop_grace);                   // the bound is the stop's own
        } else {
            assert(stopped->value("ok", false) && code == 0);
            assert(record.value("state", "") == "stopped");
            for (const auto& bdf : engine) assert(read_counter(bdf) == 128 * mib);   // the reply came after every rank was back
            if (mode == "decays") assert(n >= 4);                          // the later rank was waited for
            else assert(n == 0);                                           // instant, or an unused full card: no wait at all
            if (mode == "unused-card-full") assert(read_counter(unused) == 20000 * mib);
        }
    }
    for (const auto& bdf : all) set_counter(bdf, 128 * mib);
}

// A measuring engine that took cards and then failed before any plan was assigned still gets its cards waited for: the
// owner follows the cards from the moment the engine launch is announced (Hooks::engine_cards), not from a final plan.
void stop_waits_for_a_failed_measuring_engines_cards() {
    const uint64_t mib = uint64_t{1024} * 1024;
    const std::string bdf = "0000:03:00.0";
    const fs::path counter = g_host / "sys/bus/pci/devices" / bdf / "mem_info_vram_used";
    const auto set = [&](uint64_t bytes) { std::ofstream(counter, std::ios::trunc) << bytes << "\n"; };
    set(128 * mib);
    Case c("cards-measuring-failure");
    c.session.card_sys_root = g_host;
    const fs::path waits = c.run / "waits";
    c.session.plan = [&](const fs::path&, const ss::Hooks& hooks) -> ss::EngineStart {
        hooks.engine_cards.require("test.engine_cards", std::vector<std::string>{bdf});   // announced before the launch
        set(3000 * mib);                                                                    // the engine allocated ...
        throw ss::PlanFailed("measuring engine failed before the plan was assigned");     // ... and failed
    };
    c.session.card_release.wait = [&, waits](std::chrono::milliseconds) {
        int n = 0;
        {
            std::ifstream in(waits);
            in >> n;
        }
        std::ofstream(waits, std::ios::trunc) << ++n << "\n";
        if (n >= 3) set(128 * mib);
        return true;
    };
    const pid_t owner = c.owner();
    assert(exit_code(owner) == 97);
    int n = 0;
    std::ifstream in(waits);
    in >> n;
    assert(n >= 3);                                                  // the cards were waited for although no plan existed
    set(128 * mib);
}

int test_main(int argc, char** argv) {
    if (argc == 6 && std::string(argv[1]) == "--owner") {
        // owner mode for start_detached_runs_and_stops: `bc-serve start` re-runs `serve`, which plans in the owner
        // (the real plan step over the native host, its power admission a no-op) and then serves
        ss::Session s;
        s.run_dir = argv[2];
        s.timing.health_interval = 50ms;
        s.timing.stop_grace = 1s;
        s.timing.poll = 20ms;
        const int port = std::stoi(argv[3]);
        const fs::path host = argv[4];
        const Json behaviour = Json::parse(argv[5]);
        s.power_hook.begin_manifest = [](const fs::path&, const bc::serving::v2::Manifest&, bc::serving::v2::PlanUse) -> bc::serving::v2::Status {
            return std::nullopt;
        };
        s.power_hook.verify_serving = [](const fs::path&) -> bc::serving::v2::Status { return std::nullopt; };
        s.power_hook.verified_exit = [] {};
        s.power_hook.restore = []() -> bc::serving::v2::Status { return std::nullopt; };
        s.plan = [port, host, behaviour](const fs::path& rd, const ss::Hooks& hooks) {
            const auto native = bc::test::native_session_inputs(host, rd / "native", port, behaviour);
            fs::create_directories(rd / "plan");
            return ss::plan_engine_only(native.inputs, rd / "plan", hooks);
        };
        return ss::serve(s);
    }
    std::signal(SIGABRT, stop_owners);
    std::string group;
    if (argc == 3 && std::string(argv[1]) == "--group") group = argv[2];
    g_root = fs::current_path() / ("bc-session-fixture" + (group.empty() ? std::string() : "-" + group));
    fs::remove_all(g_root);
    fs::create_directories(g_root);
    g_host = g_root / "host";
    bc::test::write_fake_host(g_host, /*unlimited_memlock=*/true);
    if (argc == 2 && std::string(argv[1]) == "--host-start-only") {
        // Focused CPU-only MRC02 owner receipt regression (no hardware lease).
        feature_state_start_status_and_warning();
        std::cout << "PASS: native owner host-facts start receipt before child\n";
        return 0;
    }
    // Session cases are grouped so CTest can run them side by side. Each
    // group is its own ctest test (`--group N`) with its own fixture directory, and running with no argument runs them
    // all. Every test is in exactly one group.
    static const std::vector<std::vector<void (*)()>> groups = {
        {real_session_power_returned_errors, manifest_writer_before_durable_admission, native_config_inspector_before_admission, callback_exception_matrix, power_hook_returned_status_errors, stop_while_waiting_for_health, stop_during_plan, unwritable_record_still_stops},
        {expert_ownership_remeasured_once, typed_diagnostics_reach_the_engine_at_exec,
         native_only_planning_refusals, stored_plan_follows_the_stated_options,
         limited_pool_is_fixed_across_measurements, zero_pool_that_does_not_hold_falls_back,
         automatic_host_kv_never_causes_a_second_measurement, an_omitted_context_length_is_measured_once_and_sealed},
        {stop_waits_for_the_engines_cards, stop_waits_for_a_failed_measuring_engines_cards,
         power_apply_reaches_the_admitted_plan, native_profile_ops_reaches_the_start, dispatch_stamps_reach_the_engine,
         host_kv_auto_sizes_the_admitted_tier, unstated_host_kv_takes_the_larger_of_the_default_and_auto,
         resumable_checkpoint_store_reaches_the_engine},
        {engine_first_remeasure_is_derived_and_falls_back, runners_without_room_are_planned_again, predicted_host_pool_saves_a_round},
        {premeasurement_manifest_hook_integration, serve_status_stop, kept_cache_shutdown, kept_ram_cache,
         serve_command_keeps_the_cache, helpers_order_and_killed, refused_request_is_named,
         calibration_ingest_never_fails_serving, helper_power_hook_boundary, canary_fails,
         engine_ignores_sigint, unknown_command_and_no_owner, no_record_no_session},
        {injected_owner_plan_exception, feature_state_start_status_and_warning, feature_state_invalid_manifest_prevents_child, helper_failure_unwinds, helper_shared_segment_gate, long_run_dir, shared_run_dir_and_stale_socket, engine_refuses_the_stored_plan, a_refused_stored_measurement_is_measured_in_the_same_start, a_stop_between_the_two_attempts_prevents_the_second, shrunken_host_memory_is_planned_again_in_the_same_start, a_short_time_limit_is_raised_to_its_phases, engine_never_healthy, plan_refused},
        {recorder_parallel_endpoint_pulls_then_final_owner_snapshot,
         recorder_capture_contract_rejects_ambiguous_json, recorder_sigint_timeout_keeps_end_capture,
         recorder_normal_stop_and_concurrent_validation, recorder_partial_and_missing_provider,
         recorder_early_exit_no_fake_totals, recorder_timeout_and_write_failure,
         recorder_owner_death_stays_incomplete,
         native_config_inspector_invalid_report_refused, min_release_refused_before_the_inspector, callback_nonstandard_regression, spawn_and_environment, engine_fails_to_start, engine_refuses_host_room, serving_fault_cause, runner_that_ends_the_engine_is_named, engine_dies_while_serving, signal_stops, start_detached_runs_and_stops, descendant_outliving_the_engine, inherited_descriptor_not_passed, owner_killed_fails_closed},
    };
    size_t first = 0, last = groups.size();
    if (!group.empty()) {
        first = std::stoul(group) - 1;   // "1" .. the number of groups
        if (first >= groups.size()) {
            std::cerr << "session test: no group " << group << '\n';
            return 2;
        }
        last = first + 1;
    }
    for (size_t i = first; i < last; ++i)
        for (const auto test : groups[i]) test();
    std::cout
        << "PASS: session owner lifecycle (start order, canary, failures at every stage, stop via socket and "
           "signal, SIGKILL fallback, one owner per run directory, child environment, detached start)\n";
    return 0;
}

// Integration contract: the owner receives the *real* step-4 transaction's
// returned Status, not a mock return or a discarded void callback. Hardware
// is simulated in memory; DiskRecords use only this test's temporary directory.
class PowerIntegrationHardware final : public bc::serving::power::Hardware {
  public:
    int64_t shader = 2600;

  private:
    bc::serving::v2::Result<bc::serving::power::CardSnapshot>
    do_inspect(const bc::serving::power::PciAddress& address) override {
        using namespace bc::serving::power;
        CardSnapshot result;
        result.pci = address;
        result.identity = "fixture-board:" + address.value;
        result.amdgpu = true;
        result.hwmon = "hwmon2";
        result.controls[static_cast<size_t>(ControlId::voltage)] = Capability{-100, -200, 0, true};
        result.controls[static_cast<size_t>(ControlId::shader)] = Capability{shader, 2000, 3200, true};
        result.controls[static_cast<size_t>(ControlId::memory)] = Capability{1300, 900, 1500, true};
        result.controls[static_cast<size_t>(ControlId::board_cap)] =
            Capability{300000000, 200000000, 350000000, true};
        return result;
    }
    bc::serving::v2::Status do_execute(const bc::serving::power::PowerCommand& command) override {
        if (const auto* set = std::get_if<bc::serving::power::ShaderClock>(&command.value))
            shader = set->value.value;
        return std::nullopt;
    }
};

void real_session_power_returned_errors() {
    namespace pw = bc::serving::power;
    for (bool fail_begin : {true, false}) {
        Case c(fail_begin ? "real-power-begin-error" : "real-power-finish-error");
        PowerIntegrationHardware hardware;
        pw::DiskRecords records(c.run / "power-journals", c.run / "power-receipts");
        pw::PowerPlan plan;
        plan.mode = pw::Mode::apply;
        plan.profile = "card-free-integration";
        plan.profile_digest = pw::Digest{std::string(64, 'a')};
        plan.manifest_digest = pw::Digest{std::string(64, 'b')};
        if (!fail_begin) {
            pw::DevicePolicy policy;
            policy.device = pw::SelectedGpu{pw::Role{pw::RoleKind::engine, 0}, pw::PciAddress{"0000:03:00.0"}};
            policy.tuning.shader_ceiling = pw::Megahertz{2300};
            plan.devices.push_back(policy);
        }
        pw::SessionPower transaction(
            std::move(plan), "owner-binding-" + std::to_string(g_case), hardware, records, [] { return true; },
            [fail_begin] { return fail_begin; });
        // The real methods both return v2::Status. The shared Guarded wrapper
        // must preserve a returned error inside Result<Status>.
        c.session.power_hook = ss::hooks_for_power_transaction(transaction);
        const pid_t owner = c.owner();
        if (!fail_begin) {
            c.wait_state({"running"});
            const auto stop = ss::control(c.run, "stop", 10s);
            assert(stop && !stop->value("ok", true));
        }
        assert(exit_code(owner) != 0);
        const Json record = c.record();
        assert(record.value("state", "") == "failed");
        if (fail_begin) {
            assert(any_error_contains(record, "empty serving GPU inventory"));
            assert(record.value("processes", Json::array()).empty());
        } else {
            assert(any_error_contains(record, "serving process groups may still be alive"));
            assert(hardware.shader == 2600); // parent never touches hardware; only forked owner does
            for (const auto& child : record.value("processes", Json::array()))
                assert(gone(child.at("pid").get<pid_t>()));
        }
    }
}

int main(int argc, char** argv) noexcept {
    try {
        return test_main(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "session test: " << error.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "session test: non-standard exception" << '\n';
        return 1;
    }
}

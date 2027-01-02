#ifdef NDEBUG
#undef NDEBUG // Assertions are test requirements even in RelWithDebInfo.
#endif
#include "managed_kernels.h"
#include "start_rates.h"
#include "records_rekey.h"
#include "records_migrate.h"
#include "jcs.h"
#include "../moe-remote/heat_publication.h"
#include "calibration.h"
#include "config_loader.h"
#include "experts.h"
#include "ledger.h"
#include "live_policy.h"
#include "live_policy_ingest.h"
#include "manifest_writer.h"
#include "plan_cache.h"
#include "resources.h"
#include "test_config_fixture.h"
#include "runtime_guards.h"
#include "s8_replay.h"
#include "sdk_check.h"
#include "serving.h"
#include "yaml_reader.h"
#include "lab_experiment.h"
#include "session.h"
#include "power_profile_file.h"
#include "sha256.h"
#include "serving_codec.h"
#include "stored_manifest_cache.h"
#include "test_manifest_fixture.h"
#include "test_rad_fixture.h"
#include "v2/helper_settings.h"
#include "v2/manifest.h"
#include "v2/p1_producer.h"
#include "worker_footprint.h"

#undef NDEBUG /* the checks below are assert()s: keep them live in Release component builds */
#include <arpa/inet.h>
#include <csignal>
#include <cstdio>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <cerrno>
#include <optional>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sched.h>
#include <thread>
#include <vector>

namespace {
// An engine-free resolver test names a config; production gets it from its YAML through the inspector, so the test hands
// the resolver the matching preset (test_config_fixture.h reads it from the layout of that name).
bc::serving::Resolved tresolve(bc::serving::Options options, const nlohmann::json& facts,
                               const bc::serving::NativeEngineSettings* native = nullptr) {
    if (!options.inspected)
        if (const auto name = bc::serving::session_string(options, "layout", "name");
            name && bc::serving::fixture::has_preset(*name))
            bc::serving::fixture::use(options, *name);
    return bc::serving::resolve(options, facts, native);
}
}  // namespace

namespace {
namespace fs = std::filesystem;
using bc::serving::Json;
using bc::serving::Options;
using bc::serving::Resolved;
Json g_session_manifest_template = Json::object();

int select_free_port() {
    const int sock = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(sock >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    assert(::bind(sock, reinterpret_cast<sockaddr*>(&addr), sizeof addr) == 0);
    socklen_t len = sizeof addr;
    assert(::getsockname(sock, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
    ::close(sock);
    return int(ntohs(addr.sin_port));
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}
void write(const fs::path& path, const std::string& content) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path);
    if (!out)
        throw std::runtime_error("cannot create fixture file");
    out << content;
    if (!out)
        throw std::runtime_error("cannot write fixture file");
}

struct Fixture {
    fs::path root;
    Json facts;
    fs::path work_root() const { return root / "work"; }   // the platform work root a start gets as --work-root

    Fixture() : root(fs::current_path() / "bc-serving-fixture") {
        // This test only writes in its own CTest build directory.
        fs::remove_all(root);
        const auto cache_root = root / "work";
        fs::create_directories(cache_root);
        const auto nodes = root / "sys/class/kfd/kfd/topology/nodes";
        write(nodes / "0/properties", "gfx_target_version 0\n");
        // KFD node order, not BDF sort or device names, defines HIP ordinals.
        const std::vector<int> versions = {110000, 110000, 120001, 100300};
        const std::vector<int> buses = {3, 6, 9, 23};
        const std::vector<int> simds = {192, 192, 128, 160};
        const std::vector<int> vram = {24560, 24560, 32624, 16368};
        for (int i = 0; i != 4; ++i) {
            const auto node = nodes / std::to_string(i + 1) / "properties";
            write(node, "gfx_target_version " + std::to_string(versions[i]) + "\nsimd_count " +
                            std::to_string(simds[i]) + "\nlocation_id " + std::to_string(buses[i] * 256) +
                            "\ndomain 0\ndrm_render_minor " + std::to_string(128 + i) + "\n");
            char bdf[24];
            std::snprintf(bdf, sizeof(bdf), "0000:%02x:00.0", buses[i]);
            const auto pci = root / "sys/bus/pci/devices" / bdf;
            write(pci / "mem_info_vram_total", std::to_string(uint64_t(vram[i]) * 1048576));
            write(pci / "mem_info_vram_used", std::to_string(uint64_t(128) * 1048576));
            write(pci / "current_link_speed", (i == 2 ? "32.0" : "16.0") + std::string(" GT/s PCIe\n"));
            write(pci / "max_link_speed", (i == 2 ? "32.0" : "16.0") + std::string(" GT/s PCIe\n"));
            write(pci / "current_link_width", "16\n");
            write(pci / "max_link_width", "16\n");
            write(pci / "numa_node", "0\n");
        }
        write(root / "proc/meminfo", "MemTotal:       134217728 kB\n"
                                     "MemAvailable:    94371840 kB\n"
                                     "MemFree:         94371840 kB\n"
                                     "SwapTotal:       8388608 kB\n");
        fs::create_directories(root / "dev/shm");
        // A v2 cgroup with a limit at the leaf and none above; memlock limited, no CAP_IPC_LOCK;
        // amdgpu loaded with its system memory limit in force.
        write(root / "proc/self/cgroup", "0::/agents/serve\n");
        write(root / "sys/fs/cgroup/agents/serve/memory.max", std::to_string(uint64_t(64) << 30U) + "\n");
        write(root / "sys/fs/cgroup/agents/serve/memory.current", std::to_string(uint64_t(10) << 30) + "\n");
        write(root / "sys/fs/cgroup/agents/serve/memory.stat",
              "anon 1\nfile " + std::to_string(uint64_t(4) << 30) + "\n");
        write(root / "sys/fs/cgroup/agents/memory.max", "max\n");
        write(root / "sys/fs/cgroup/memory.max", "max\n");
        write(root / "proc/self/limits",
              "Limit                     Soft Limit           Hard Limit           Units\n"
              "Max locked memory         8388608              8388608              bytes\n");
        write(root / "proc/self/status", "Name:\tbc-serve\nCapEff:\t00000000a80425fb\n");
        write(root / "sys/module/amdgpu/parameters/no_system_mem_limit", "N\n");
        bc::test::write_rad(root / "model.rad", 4, 16, 128, 128, {});
        facts = bc::serving::detect(root);
        // detect() counts this machine's CPUs; the fixture fixes the count so the result does not depend on the
        // runner.
        facts["host"]["cpu_count"] = 32;
    }
    ~Fixture() {
        fs::remove_all(root);
    }
    fs::path file(const char* name, const std::string& content) {
        const auto path = root / name;
        write(path, content);
        return path;
    }
    Options standard(const std::string& name = "flashnext-4gpu") {
        Options opts;
        opts.decisions = {{"engine.model", (root / "model.rad").string()}, {"engine.radiance_home", "/runtime"},
                          {"handoff.heat", "/heat.hot-first"}, {"handoff.heat_form", "hot-first"},
                          {"handoff.histogram", "/heat.live"}, {"layout.name", name}};
        return opts;
    }
};

void fail(const Options& opts, const Json& facts, const std::string& needle) {
    try {
        (void)tresolve(opts, facts);
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(needle) == std::string::npos) {
            throw std::runtime_error("wrong diagnostic for " + needle + ": " + e.what());
        }
        return;
    }
    throw std::runtime_error("expected rejection containing " + needle);
}

void flatten_keys(const Json& j, const std::string& prefix, std::vector<std::string>& keys) {
    if (!j.is_object()) {
        keys.push_back(prefix);
        return;
    }
    for (auto it = j.begin(); it != j.end(); ++it)
        flatten_keys(it.value(), prefix.empty() ? it.key() : prefix + "." + it.key(), keys);
}

void detection(const Fixture& t) {
    auto g = t.facts.at("gpus");
    assert(g.size() == 4);
    assert(g[0].at("arch") == "gfx1100");
    assert(g[1].at("arch") == "gfx1100");
    assert(g[2].at("arch") == "gfx1201");
    assert(g[3].at("arch") == "gfx1030");
    assert(g[0].at("hip_ordinal") == 0 && g[3].at("hip_ordinal") == 3);
    assert(g[0].at("vram_total_mib") == 24560);
    assert(g[2].at("vram_total_mib") == 32624);
    assert(g[3].at("vram_total_mib") == 16368);
    assert(g[2].at("bdf") == "0000:09:00.0");
    assert(g[2].at("current_link_speed") == "32.0 GT/s PCIe");
    assert(g[2].at("current_link_width") == 16);
    assert(g[0].at("simd_count") == 192);
    assert(t.facts.at("host").at("mem_total_mib") == 131072);
    assert(t.facts.at("host").at("mem_available_mib") == 92160);
    // cgroup: 64 GiB limit less (10 GiB current - 4 GiB file pages) = 58 GiB; "max" levels skipped.
    const Json cg = t.facts.at("host").at("memory_cgroups");
    assert(cg.size() == 1);
    assert(cg[0].at("dir") == "/sys/fs/cgroup/agents/serve" && cg[0].at("version") == 2);
    assert(cg[0].at("room_mib") == 58 * 1024);
    // memlock 8 MiB soft limit; CapEff bit 14 (CAP_IPC_LOCK) clear in a80425fb.
    assert(t.facts.at("host").at("memlock").at("limit_mib") == 8);
    assert(t.facts.at("host").at("memlock").at("cap_ipc_lock") == false);
    // amdgpu pin cap on 128 GiB: 128 GiB - 2 GiB (1/64) - 1.5 GiB.
    const Json pin = t.facts.at("host").at("amdgpu_pin");
    assert(pin.at("loaded") == true && pin.at("lifted") == false);
    assert(pin.at("cap_mib") == 131072 - 2048 - 1536);
}

void detection_limits(const Fixture& t) {
    // Unlimited memlock, CAP_IPC_LOCK held, the pin cap lifted, a v1 memory controller.
    const fs::path root = fs::current_path() / "bc-serving-limits";
    fs::remove_all(root);
    fs::copy(t.root, root, fs::copy_options::recursive);
    write(root / "proc/self/cgroup", "4:cpu,memory:/job\n1:name=systemd:/\n");
    write(root / "sys/fs/cgroup/memory/job/memory.limit_in_bytes", std::to_string(uint64_t(32) << 30));
    write(root / "sys/fs/cgroup/memory/job/memory.usage_in_bytes", std::to_string(uint64_t(3) << 30));
    write(root / "sys/fs/cgroup/memory/job/memory.stat", "cache 1073741824\ntotal_cache 2147483648\n");
    write(root / "sys/fs/cgroup/memory/memory.limit_in_bytes", "9223372036854771712");
    write(root / "proc/self/limits",
          "Max locked memory         unlimited            unlimited            bytes\n");
    write(root / "proc/self/status", "CapEff:\t0000000000004000\n");
    write(root / "sys/module/amdgpu/parameters/no_system_mem_limit", "Y\n");
    const Json h = bc::serving::detect(root).at("host");
    {   // cpu_count is the CPUs this process may run on (its affinity set), which is what the helper inherits
        cpu_set_t allowed;
        CPU_ZERO(&allowed);
        assert(sched_getaffinity(0, sizeof allowed, &allowed) == 0);
        assert(h.at("cpu_count") == uint64_t(CPU_COUNT(&allowed)));
        cpu_set_t one;
        CPU_ZERO(&one);
        int first = 0;
        while (first < CPU_SETSIZE && !CPU_ISSET(first, &allowed)) ++first;
        CPU_SET(first, &one);
        assert(sched_setaffinity(0, sizeof one, &one) == 0);   // pinned to one CPU: detect must report one
        const Json pinned = bc::serving::detect(root).at("host");
        assert(sched_setaffinity(0, sizeof allowed, &allowed) == 0);
        assert(pinned.at("cpu_count") == 1);
    }
    assert(h.at("memory_cgroups").size() == 1);
    assert(h.at("memory_cgroups")[0].at("version") == 1);
    assert(h.at("memory_cgroups")[0].at("room_mib") == 31 * 1024); // 32 GiB - (3 - 2 total_cache)
    assert(h.at("memlock").at("limit_mib").is_null() && h.at("memlock").at("cap_ipc_lock") == true);
    assert(h.at("amdgpu_pin").at("lifted") == true && h.at("amdgpu_pin").at("cap_mib").is_null());
    fs::remove(root / "proc/self/limits");
    bool refused = false;
    try {
        (void)bc::serving::detect(root);
    } catch (const std::exception& e) {
        refused = std::string(e.what()).find("proc/self/limits") != std::string::npos;
    }
    assert(refused);
    fs::remove_all(root);
}

void unknown_keys(Fixture& t) {
    auto opts = t.standard();
    opts.decisions.emplace_back("engine.max_numm_seqs", 7);
    fail(opts, t.facts, "unknown key engine.max_numm_seqs");
    fail(opts, t.facts, "engine.max_num_seqs");
    opts = t.standard();
    opts.decisions.emplace_back("service.max_sessionz", 7);
    fail(opts, t.facts, "unknown key service.max_sessionz");
    opts = t.standard();
    opts.decisions.push_back({"engine.potr", 1234});
    fail(opts, t.facts, "nearest valid key: engine.port");
}


void type_range_required(Fixture& t) {
    // (engine.model is no longer a missing-key case: a config's YAML always names its model.)
    Options opts = t.standard();
    const auto missing = t.root / "no-experts-per-token.rad";
    bc::test::write_rad(missing, 4, 16, 128, 128, {}, 0, 0, false, {}, 0);
    opts.decisions.emplace_back("engine.model", missing.string());
    fail(opts, t.facts, "n_expert_used");
    opts = t.standard();
    opts.decisions.emplace_back("service.max_sessions", "many");
    fail(opts, t.facts, "service.max_sessions: expected non-negative integer");
    opts = t.standard();
    opts.decisions.emplace_back("helper.combine_threads", 0);
    fail(opts, t.facts, "helper.combine_threads: range 1..1024");
    opts = t.standard();
    opts.decisions.emplace_back("service.objective", "fast");
    fail(opts, t.facts, "service.objective: invalid enum value");
    opts = t.standard();
    opts.decisions.emplace_back("memory.helper_budgets_mib", Json::array({3, "x"}));
    fail(opts, t.facts, "memory.helper_budgets_mib: expected non-negative integer");
    opts = t.standard();
    opts.decisions.emplace_back("helper.count", 1);
    opts.decisions.emplace_back("helper.index", 2);
    fail(opts, t.facts, "helper.index must be below helper.count");
    opts = t.standard();
    opts.decisions.emplace_back("layout.name", "not-a-layout");
    fail(opts, t.facts, "no config was read");
    opts = t.standard();
    opts.decisions.emplace_back("engine.max_num_seqs", 99);
    fail(opts, t.facts, "derived and cannot be overridden");
    { // the combine thread count is derived from the discovered CPUs, never a literal the host may not have
        namespace sv = bc::serving;
        const auto threads_on = [&](uint64_t cpus, Options o) {
            Json host = t.facts;
            host["host"]["cpu_count"] = cpus;
            return tresolve(o, host);
        };
        const Options standard = t.standard();
        const auto four = threads_on(4, standard);
        assert(four.values.at("helper").at("combine_threads") == 4);   // a 4-CPU host resolves instead of refusing
        assert(four.provenance.at("helper.combine_threads").at("origin") == "derived");
        const auto twenty = threads_on(20, standard);
        assert(twenty.values.at("helper").at("combine_threads") == 8);  // the calibrated ceiling on a larger host
        assert(twenty.provenance.at("helper.combine_threads").at("origin") == "derived");
        assert(threads_on(1, standard).values.at("helper").at("combine_threads") == 1);
        // an explicit value is the operator's: it keeps its origin, and one above the CPU count is still refused
        Options explicit_set = standard;
        explicit_set.decisions.push_back({"helper.combine_threads", 6});
        const auto six = threads_on(20, explicit_set);
        assert(six.values.at("helper").at("combine_threads") == 6);
        assert(six.provenance.at("helper.combine_threads").at("origin") != "derived");
        Json few = t.facts;
        few["host"]["cpu_count"] = 4;
        fail(explicit_set, few, "helper.combine_threads exceeds discovered CPU count");
        // The fixture writes a routed W4NL64 container. Derive the verify
        // width only for the unstated native lane; honor explicit settings.
        {
            // flashnext-4gpu states two lanes, which refuses a stated small_rows: the small_rows cases take a layout without.
            const auto two_lanes = tresolve(standard, t.facts);
            assert(two_lanes.values.at("handoff").at("small_lanes") == Json::array({5, 32}));
            const Options bare = t.standard("flashnext-2xtx-rdna2-tail");
            const auto plain = tresolve(bare, t.facts);
            assert(plain.values.at("handoff").at("small_rows") == 4);
            assert(plain.provenance.at("handoff.small_rows").at("origin") == "derived");
            Options stated = bare;
            stated.decisions.push_back({"handoff.small_rows", 6});
            const auto six = tresolve(stated, t.facts);
            assert(six.values.at("handoff").at("small_rows") == 6);
            assert(six.provenance.at("handoff.small_rows").at("origin") == "cli");
            Options private_lane = bare;
            private_lane.decisions.push_back({"handoff.prequeue", "off"});
            const auto eight = tresolve(private_lane, t.facts);
            assert(eight.values.at("handoff").at("small_rows") == 8);
            assert(eight.provenance.at("handoff.small_rows").at("origin") == "schema-default");
            // RSC56: stated small lanes reach the manifest; unstated states none; small_rows with them is refused.
            assert(!plain.values.at("handoff").contains("small_lanes"));
            assert(sv::helper_common_settings(plain.values).at("lanes").at("small_lanes").empty());
            Options two = bare;
            two.decisions.push_back({"handoff.small_lanes", {4, 32}});
            const auto lanes = tresolve(two, t.facts);
            assert(sv::helper_common_settings(lanes.values).at("lanes").at("small_lanes") ==
                   Json::array({4, 32}));
            assert(lanes.provenance.at("handoff.small_lanes").at("origin") == "cli");
            // RSC56 16B: auto is [small_rows, small_rows x sessions up to 32], else one lane with the reason.
            const auto autolanes = [&](int64_t sessions, int64_t depth) {
                Options o = bare;
                o.decisions.push_back({"handoff.small_lanes", "auto"});
                o.decisions.push_back({"service.max_sessions", sessions});
                o.decisions.push_back({"engine.num_speculative_tokens", depth});
                return o;
            };
            const auto resolved_lanes = [&](const Options& o) {
                return tresolve(o, t.facts).values.at("handoff").at("small_lanes");
            };
            const auto lane_reason = [&](const Options& o) {
                return tresolve(o, t.facts).provenance.at("handoff.small_lanes").at("source").get<std::string>();
            };
            assert(resolved_lanes(autolanes(1, 3)) == Json::array());
            assert(lane_reason(autolanes(1, 3)).find("need no more") != std::string::npos);
            assert(resolved_lanes(autolanes(2, 3)) == Json::array({4, 8}));
            assert(resolved_lanes(autolanes(6, 3)) == Json::array({4, 24}));
            assert(resolved_lanes(autolanes(8, 3)) == Json::array({4, 32}));
            assert(resolved_lanes(autolanes(16, 3)) == Json::array({4, 32}));
            assert(resolved_lanes(autolanes(8, 4)) == Json::array({5, 32}));
            const auto refused = [&](const std::string& key, const Json& value, const std::string& reason) {
                Options o = autolanes(8, 3);
                o.decisions.push_back({key, value});
                assert(resolved_lanes(o) == Json::array());
                assert(lane_reason(o).find(reason) != std::string::npos);
            };
            refused("handoff.prequeue", "off", "prequeue is off");
            refused("helper.power_save", false, "power_save is off");
            refused("handoff.live_moves", "on", "live_moves is on");
            refused("handoff.small_rows", 6, "small_rows is set by cli");
            refused("memory.helper_budgets_mib", Json::array({1024, 1024, 1024}), "budget is stated");
            // The session count of a YAML arrives with the native settings, not as a decision.
            {
                std::vector<std::string> kernels;
                std::stringstream listed(plain.values.at("engine").at("kernels").get<std::string>());
                for (std::string kernel; std::getline(listed, kernel, ',');) kernels.push_back(kernel);
                sv::NativeEngineSettings yaml{36081, 262144, 8, 2048, 4096, 3, kernels, "expert_tiered", "ram", "bf16_i8",
                                              "none", "nearest", true, false, std::nullopt, {}, "copy-all"};
                Options o = bare;
                o.decisions.push_back({"handoff.small_lanes", "auto"});
                const std::pair<uint32_t, Json> cases[] = {
                    {1, Json::array()}, {2, Json::array({4, 8})}, {16, Json::array({4, 32})}};
                for (const auto& [sessions, lanes_of] : cases) {
                    yaml.max_sequences = sessions;
                    assert(tresolve(o, t.facts, &yaml).values.at("handoff").at("small_lanes") == lanes_of);
                }
            }
            // The lanes the budget is derived with are the stated ones: #4023 derived it with the single default lane.
            assert(sv::helper_lane_list(lanes.values) == "4,32");
            assert(sv::helper_lane_list(plain.values) == "4");
            Options both = two;
            both.decisions.push_back({"handoff.small_rows", 6});
            fail(both, t.facts, "not both");
            // A ladder within a short large lane: the unused small_rows default (8) does not refuse it.
            Options narrow = bare;
            narrow.decisions.push_back({"handoff.prequeue", "off"});
            narrow.decisions.push_back({"handoff.max_rows", 4});
            fail(narrow, t.facts, "small_rows <= max_rows");
            narrow.decisions.push_back({"handoff.small_lanes", {1, 4}});
            assert(tresolve(narrow, t.facts).values.at("handoff").at("max_rows") == 4);
            // RUM57: live moves are off unless the config turns them on.
            assert(!sv::live_moves_on(eight));
            Options moving = standard;
            moving.decisions.push_back({"handoff.live_moves", "on"});
            assert(sv::live_moves_on(tresolve(moving, t.facts)));
        }
    }
}

void layout_only() {
    const auto fields = bc::serving::json_schema().at("properties");
    assert(!fields.contains("hard_caps") && !fields.contains("hard_floors"));
}

void provenance_hash_and_parity(Fixture& t) {
    auto opts = t.standard();
    opts.decisions.push_back({"layout.name", "flashnext-2xtx-rdna2-tail"});
    const auto r = tresolve(opts, t.facts);
    const auto again = tresolve(opts, t.facts);
    assert(r.hash == again.hash);
    assert(r.manifest.dump() == again.manifest.dump());
    assert(bc::serving::sha256_hex(r.manifest.dump()) == r.hash);
    assert(!r.manifest.contains("content_sha256") &&
           !r.manifest.contains("hash_algorithm")); // no second manifest format
    std::vector<std::string> keys;
    flatten_keys(r.values, "", keys);
    assert(keys.size() == r.provenance.size());
    for (const auto& key : keys) {
        assert(r.provenance.contains(key));
        const auto& pv = r.provenance.at(key);
        for (const char* field : {"origin", "source", "inputs", "lifecycle", "class", "confidence"})
            assert(pv.contains(field));
        assert(pv.at("inputs").is_array());
    }

    const auto schema = bc::serving::json_schema();
    assert(schema["properties"]["helper"]["properties"].size() == 8);
    assert(schema["properties"]["engine"]["properties"]["port"]["maximum"] == 65535);
    assert(schema["properties"]["service"]["properties"]["objective"]["enum"].size() == 3);
    assert(schema["properties"]["memory"]["properties"]["host_pool_mib"].contains("x-origin"));
    assert(schema["properties"]["engine"]["required"].size() == 2);
    assert(!schema["properties"]["handoff"].contains(
        "required")); // heat and histogram are required by a layout with helpers, not by the schema
    assert(schema["properties"]["helper"]["properties"]["index"]["maximum"] == 3);
}
} // namespace

static void sha256_vectors() { /* FIPS 180-4 examples, incl. the two-block 56-byte boundary */
    using bc::serving::sha256_hex;
    assert(sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    assert(sha256_hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
           "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
}

void calibration_store(Fixture& t) {
    using bc::serving::Calibration;
    using bc::serving::CalibrationMatch;
    // The seeds are the release's YAML data file; the refit cache is TOML (the engine writes it).
    const auto yaml = [](const std::string& text) { return bc::serving::parse_yaml(text, "seed.yaml"); };
    const std::string seed =
        "schema_version: 1\n"
        "entry:\n"
        "  - {key: calibration.x.v, value: 1, seeded: \"2026-01-01\", evidence: any}\n"
        "  - {key: calibration.x.v, match: {layout: L}, value: 2, seeded: \"2026-01-02\", evidence: layout L}\n"
        "  - {key: calibration.x.v, match: {layout: L, objective: latency}, value: 3, seeded: \"2026-01-03\",\n"
        "     evidence: L latency}\n";
    const Calibration c = Calibration::load(yaml(seed));
    assert(c.integer("calibration.x.v", {"m", "other", "latency"}) == 1);
    assert(c.integer("calibration.x.v", {"m", "L", "throughput"}) == 2);
    assert(c.integer("calibration.x.v", {"m", "L", "latency"}) == 3);
    const auto got = c.get("calibration.x.v", {"m", "L", "latency"});
    assert(got.source == "seed" && got.seeded == "2026-01-03");
    assert(got.describe("calibration.x.v") == "calibrated (seed: 2026-01-03) calibration.x.v: L latency");
    // A cache refit wins at equal specificity, and a less specific cache entry does not beat a narrower seed.
    const auto cache = t.file("refit.toml", "schema_version = 1\n"
                                            "[[entry]]\nkey = \"calibration.x.v\"\nmatch = { layout = \"L\" "
                                            "}\nvalue = 20\nseeded = \"2026-02-01\"\n"
                                            "evidence = \"RHP12 refit\"\n");
    const Calibration r = Calibration::load(yaml(seed), cache);
    assert(r.integer("calibration.x.v", {"m", "L", "throughput"}) == 20);
    assert(r.get("calibration.x.v", {"m", "L", "throughput"}).source == "cache");
    assert(r.integer("calibration.x.v", {"m", "L", "latency"}) == 3);
    assert(r.problems().empty());
    {   // The cache only refits the seeds: a bad entry, an unparseable file or a missing one is reported and the seeds still serve.
        const auto kept = [&](const Calibration& cal) {   // the seeds, unchanged
            return cal.integer("calibration.x.v", {"m", "other", "latency"}) == 1 &&
                   cal.integer("calibration.x.v", {"m", "L", "latency"}) == 3;
        };
        const std::string good = "[[entry]]\nkey = \"calibration.x.v\"\nmatch = { layout = \"L\" }\nvalue = 20\n"
                                 "seeded = \"2026-02-01\"\nevidence = \"refit\"\n";
        const Calibration mixed = Calibration::load(yaml(seed), t.file("mixed.toml", "schema_version = 1\n" + good +
            "[[entry]]\nkey = \"calibration.x.v\"\nvalue = 1.5\nseeded = \"d\"\nevidence = \"fraction\"\n"
            "[[entry]]\nkey = \"not.calibration\"\nvalue = 1\nseeded = \"d\"\nevidence = \"key\"\n"));
        assert(mixed.integer("calibration.x.v", {"m", "L", "throughput"}) == 20);   // the good entry still refits
        assert(mixed.problems().size() == 2);
        assert(mixed.problems()[0].find("non-integer number") != std::string::npos);
        assert(mixed.problems()[1].find("must start with calibration.") != std::string::npos);
        const Calibration broken = Calibration::load(yaml(seed), t.file("broken.toml", "schema_version = 1\n[[entry\n"));
        assert(kept(broken) && broken.problems().size() == 1 && broken.problems()[0].find("TOML parse error") != std::string::npos);
        const Calibration headerless = Calibration::load(yaml(seed), t.file("headerless.toml", good));
        assert(kept(headerless) && headerless.problems().size() == 1 &&
               headerless.problems()[0].find("schema_version must be 1") != std::string::npos);
        const Calibration absent = Calibration::load(yaml(seed), t.root / "no-such-cache.toml");
        assert(kept(absent) && absent.problems().size() == 1 && absent.problems()[0].find("cannot read") != std::string::npos);
    }
    auto refused = [](const std::function<void()>& f, const std::string& needle) {
        try {
            f();
        } catch (const std::exception& e) {
            if (std::string(e.what()).find(needle) != std::string::npos)
                return;
            throw std::runtime_error("wrong calibration diagnostic for " + needle + ": " + e.what());
        }
        throw std::runtime_error("expected calibration refusal containing " + needle);
    };
    refused([&] { (void)c.get("calibration.y.v", {"m", "L", "latency"}); }, "no entry for calibration.y.v");
    refused(
        [&] {
            (void)Calibration::load(yaml("schema_version: 1\nentry:\n  - {key: calibration.a, value: 1, seeded: d, "
                                         "evidence: e, note: 1}\n"));
        },
        "unknown key note");
    refused(
        [&] {
            (void)Calibration::load(yaml("schema_version: 1\nentry:\n  - {key: calibration.a, value: 1, seeded: d, "
                                         "evidence: e, match: {host: h}}\n"));
        },
        "allowed: model, layout, objective");
    refused(
        [&] {
            (void)Calibration::load(yaml("schema_version: 1\nentry:\n  - {key: calibration.a, value: 1, seeded: d, "
                                         "evidence: \"\"}\n"));
        },
        "evidence must be a non-empty");
    refused(
        [&] {
            (void)Calibration::load(yaml(seed + "  - {key: calibration.x.v, value: 9, seeded: d, evidence: e}\n"));
        },
        "duplicate entry");
    // The release's seeds (calibration.yaml) parse and carry evidence for every rule parameter the plan reads.
    const Calibration standard = Calibration::standard();
    // A layout's value ranks above the release's seed and below the host's refit; it names no layout of its own.
    {
        const Json own = Json::parse(R"([{"key":"calibration.host_reserve.floor_mib","value":1,"seeded":"d","evidence":"e"}])");
        Calibration c = Calibration::standard();
        c.add_layout("mine", own);
        assert(c.integer("calibration.host_reserve.floor_mib", {"m", "mine", "latency"}) == 1);
        assert(c.integer("calibration.host_reserve.floor_mib", {"m", "other", "latency"}) == 4096);
        refused([&] { c.add_layout("mine", Json::parse(R"([{"key":"calibration.x.v","match":{"layout":"a"},"value":1,"seeded":"d","evidence":"e"}])")); },
                "match.layout");
    }
    for (const char* objective : {"latency", "balanced"})
        assert(!standard.get("calibration.kv_backing_floor.fraction_ppm", {"m", "flashnext-4gpu", objective})
                    .evidence.empty());
    refused(
        [&] {
            (void)standard.get("calibration.kv_backing_floor.fraction_ppm",
                               {"m", "flashnext-4gpu", "throughput"});
        },
        "no entry");
    // No floor is selected for throughput: find() says so (the plan check then takes 0), where get() is an
    // error.
    assert(!standard.find("calibration.kv_backing_floor.fraction_ppm", {"m", "flashnext-4gpu", "throughput"}));
    assert(standard.integer("calibration.kv_backing_floor.fraction_ppm", {"m", "flashnext-4gpu", "balanced"}) ==
           600000);
    assert(standard.integer("calibration.kv_backing_floor.fraction_ppm", {"m", "flashnext-4gpu", "latency"}) ==
           500000);
    // v1: a calibration value is an integer, a string or a boolean; a fraction is parts per million.
    refused(
        [&] {
            (void)Calibration::load(yaml(seed + "  - {key: calibration.y.v, value: 0.5, seeded: d, evidence: e}\n"));
        },
        "non-integer number");
}

void host_reserve(Fixture& t) {
    // 128 GiB fixture: the contract system default is 20%; calibrated floors can only raise it.
    auto r = tresolve(t.standard(), t.facts);
    assert(r.values.at("memory").at("host_reserve_mib") == 26215);
    assert(r.values.at("engine").at("host_headroom_mib") == 26215);
    assert(r.provenance.at("engine.host_headroom_mib").at("inputs") ==
           Json::array({"memory.host_reserve_mib"}));
    const Json& p = r.provenance.at("memory.host_reserve_mib");
    assert(p.at("origin") == "calibrated");
    assert(p.at("source").get<std::string>().find(
               "calibrated (seed: 2026-11-02) calibration.host_reserve.floor_mib") != std::string::npos);
    assert(p.at("inputs").size() == 4);
    auto opts = t.standard();
    opts.decisions.push_back({"memory.host_reserve_mib", 1});
    fail(opts, t.facts, "derived and cannot be overridden");
    // Authored fractional/fixed reserve survives config validation and resolves to integer MiB for JCS.
    opts = t.standard();
    opts.decisions.push_back({"memory.host_system_reserve", 0.25});
    r = tresolve(opts, t.facts);
    assert(r.values.at("memory").at("host_system_reserve") == 32768);
    assert(r.values.at("memory").at("host_reserve_mib") == 32768);
    assert(r.provenance.at("memory.host_system_reserve").at("source").get<std::string>().find("0.25") != std::string::npos);
    opts.decisions.push_back({"memory.host_system_reserve", 40960});
    assert(tresolve(opts, t.facts).values.at("memory").at("host_reserve_mib") == 40960);
    opts.decisions.push_back({"memory.host_system_reserve", 1.1});
    fail(opts, t.facts, "memory.host_system_reserve");
    opts = t.standard();
    opts.decisions.emplace_back("memory.host_kv_mib", "2x session");
    r = tresolve(opts, t.facts);
    assert(r.host_kv_request == "2x session" && r.values.at("memory").at("host_kv_mib") == bc::serving::kHostKvProbeMib);
    opts.decisions.push_back({"memory.host_kv_policy", "auto"});
    fail(opts, t.facts, "unknown key memory.host_kv_policy");
    // A refit in the calibration cache moves the reserve, and explain names the cache.
    opts = t.standard();
    opts.calibration_cache =
        t.file("reserve-refit.toml",
               "schema_version = 1\n[[entry]]\nkey = \"calibration.host_reserve.total_fraction_ppm\"\n"
               "match = { layout = \"flashnext-4gpu\" }\nvalue = 300000\nseeded = \"2026-12-01\"\nevidence = "
               "\"refit\"\n");
    r = tresolve(opts, t.facts);
    assert(r.values.at("memory").at("host_reserve_mib") == 39322);
    assert(r.provenance.at("memory.host_reserve_mib")
               .at("source")
               .get<std::string>()
               .find("calibrated (cache: 2026-12-01)") != std::string::npos);
}

void host_ledger_plan() {
    using bc::serving::CheckpointStore;
    using bc::serving::HostConsumer;
    using bc::serving::LedgerInputs;
    using bc::serving::Residence;
    constexpr uint64_t MiB = 1048576;
    // The measured host (flashnext-4gpu, 2026-11-02): 94082 MiB RAM, 83020 MiB available, pin cap 91076 MiB.
    Json host = {{"mem_total_mib", 94082},
                 {"mem_available_mib", 83020}, {"mem_free_mib", 83020},
                 {"memory_cgroups", Json::array()},
                 {"memlock", {{"limit_mib", nullptr}, {"cap_ipc_lock", false}}},
                 {"amdgpu_pin", {{"loaded", true}, {"lifted", false}, {"cap_mib", 91076}}}};
    const std::vector<HostConsumer> measured = {
        {"ngram_table", 48824 * MiB, Residence::pinned, "engine plan (weight_footprint)",
         "set engine.ngram_placement = \"disk\""},
        {"host_pool", 7300 * MiB, Residence::pinned, "owner map + weight_footprint", ""},
        {"helpers", 3072 * MiB, Residence::pageable, "helper plan", ""}};
    // 72 snapshots wanted (8064 MiB), a floor of 16 (1792 MiB).
    const CheckpointStore store{112 * MiB, 16, 72, "engine plan (size_checkpoint_store)", "want", "seed"};
    LedgerInputs in{host, 4705, measured, store, true, 4 * 1024 * MiB};
    auto l = bc::serving::host_ledger(in);
    // 83020 - (48824 + 7300 + 3072) - 8064 - 4705 = 11055 MiB, with the store at its want.
    assert(l.checkpoint_slots == 72);
    assert(l.host_kv_mib == 11055);
    assert(l.explain.at("host_kv_why").get<std::string>().find("MemAvailable") != std::string::npos);
    assert(l.explain.at("checkpoints").at("why").get<std::string>().find("calibrated share (want)") !=
           std::string::npos);
    // The floor share plans only the floor and the tier takes the difference.
    in.checkpoints.share = "floor";
    l = bc::serving::host_ledger(in);
    assert(l.checkpoint_slots == 16 && l.host_kv_mib == 11055 + 8064 - 1792);
    in.checkpoints.share = "want";
    // Want plus the minimum tier does not fit: the store gives the tier its minimum, down toward the floor.
    in.min_tier_bytes = 12000 * MiB; // 945 MiB short: 9 slots of 112 MiB
    l = bc::serving::host_ledger(in);
    assert(l.checkpoint_slots == 63 && l.host_kv_mib == 11055 + 9 * 112);
    assert(l.explain.at("checkpoints").at("why").get<std::string>().find("shrunk from 72 (want) to 63") !=
           std::string::npos);
    // Even the floor leaves too little: the store stops at its floor and the tier is 0, saying so.
    in.min_tier_bytes = 30000 * MiB;
    l = bc::serving::host_ledger(in);
    assert(l.checkpoint_slots == 16 && l.host_kv_mib == 0);
    assert(l.explain.at("checkpoints").at("why").get<std::string>().find("reaching the floor") !=
           std::string::npos);
    assert(l.explain.at("host_kv_why").get<std::string>().find("less than its minimum allocation") != std::string::npos);
    in.min_tier_bytes = 4 * 1024 * MiB;
    // The pin cap binds when the pinned consumers and the store leave less under it than MemAvailable does.
    in.host_facts["amdgpu_pin"]["cap_mib"] = 75000;
    l = bc::serving::host_ledger(in);
    assert(l.host_kv_mib == 75000 - (48824 + 7300 + 8064)); // 10812, under the 11055 MemAvailable leaves
    assert(l.explain.at("host_kv_why").get<std::string>().find("amdgpu pin cap") != std::string::npos);
    in.host_facts = host;
    // A memory cgroup is a limit of its own.
    in.host_facts["memory_cgroups"] =
        Json::array({{{"dir", "/sys/fs/cgroup/job"}, {"version", 2}, {"room_mib", 80000}}});
    l = bc::serving::host_ledger(in);
    assert(l.host_kv_mib == 80000 - (48824 + 7300 + 3072 + 8064) - 4705);
    // Too little room even for the floor: refused, naming the floor, the largest consumer and what to change.
    in.host_facts = host;
    in.host_facts["mem_available_mib"] = 60000;
    bool refused = false;
    try {
        (void)bc::serving::host_ledger(in);
    } catch (const bc::serving::HostLedgerRefused& e) {   // the type a predicted pool falls back on
        const std::string w = e.what();
        refused = w.find("under MemAvailable") != std::string::npos &&
                  w.find("4705 MiB reserve") != std::string::npos &&
                  w.find("checkpoint floor of 16 slot(s), 1792 MiB") != std::string::npos &&
                  w.find("largest consumer is ngram_table (48824 MiB") != std::string::npos &&
                  w.find("engine.ngram_placement = \"disk\"") != std::string::npos;
    }
    assert(refused);
    // RLIMIT_MEMLOCK counts only mlocked copies, and CAP_IPC_LOCK lifts it.
    in.host_facts = host;
    in.host_facts["memlock"] = {{"limit_mib", 64}, {"cap_ipc_lock", false}};
    in.consumers.push_back({"locked_copy", 128 * MiB, Residence::mlocked, "engine plan (copy_table)", ""});
    refused = false;
    try {
        (void)bc::serving::host_ledger(in);
    } catch (const std::exception& e) {
        refused = std::string(e.what()).find("RLIMIT_MEMLOCK") != std::string::npos;
    }
    assert(refused);
    in.host_facts["memlock"]["cap_ipc_lock"] = true;
    assert(bc::serving::host_ledger(in).host_kv_mib == 11055 - 128);
    in.consumers.pop_back();
    in.host_facts = host;
    // The tier is 0 when sessions are evicted; the store keeps its want.
    in.retention_keep = false;
    l = bc::serving::host_ledger(in);
    assert(l.host_kv_mib == 0 && l.checkpoint_slots == 72);
    in.retention_keep = true;
    // resumable: the running want, plus half the bytes of the pages in VRAM and in the tier. Room ample: both as asked.
    {
        LedgerInputs r{host, 4705, measured, store, true, 4 * MiB};
        r.checkpoints.share = "resumable";
        r.checkpoints.cache_vram_bytes = 1120 * MiB;
        r.tier_target_bytes = 2240 * MiB;
        auto got = bc::serving::host_ledger(r);
        assert(got.host_kv_mib == 2240 && got.checkpoint_slots == 72 + 15);
        assert(got.explain.at("checkpoints").at("why").get<std::string>().find("want 72 + 15 for 3360 MiB of cached pages") !=
               std::string::npos);
        // Short of room (11055 MiB after the want): equal shares, and what the slots leave goes back to the tier.
        r.tier_target_bytes = 20000 * MiB;
        r.split_tier = true;
        got = bc::serving::host_ledger(r);
        assert(got.host_kv_mib == 7731 && got.checkpoint_slots == 72 + 29);
        // A tier of 0 MiB: conversations in VRAM still get slots.
        r.tier_target_bytes = 0;
        got = bc::serving::host_ledger(r);
        assert(got.host_kv_mib == 0 && got.checkpoint_slots == 72 + 5);
        r.tier_target_bytes = 2240 * MiB;
        r.retention_keep = false;
        got = bc::serving::host_ledger(r);
        assert(got.host_kv_mib == 0 && got.checkpoint_slots == 72);
        // No linear state: no store, the tier as asked.
        r.retention_keep = true;
        r.checkpoints.slot_bytes = 0;
        r.checkpoints.floor_slots = r.checkpoints.want_slots = 0;
        got = bc::serving::host_ledger(r);
        assert(got.host_kv_mib == 2240 && got.checkpoint_slots == 0);
        // NemoChonk's figures: 430 slots beyond the running sessions'.
        const uint64_t slot = 30916 * uint64_t{1024};
        assert(bc::serving::idle_store(83076 * MiB, 10405 * MiB, 15608 * MiB) / slot == 430);
        // Short of room with no linear state: the whole room to the tier, nothing held back for slots.
        {
            LedgerInputs n{host, 4705, measured, CheckpointStore{0, 0, 0, "engine plan", "resumable", "seed"}, true, MiB};
            n.tier_target_bytes = 40000 * MiB;
            n.split_tier = true;
            const auto want_room = bc::serving::host_ledger(n);
            n.checkpoints.share = "want";
            n.split_tier = false;
            assert(want_room.host_kv_mib == bc::serving::host_ledger(n).host_kv_mib && want_room.checkpoint_slots == 0);
        }
        // Pin-limited, each share: nothing is refused that the floor fits; a margin stays free under the cap.
        for (const char* share : {"want", "floor", "tier_first", "resumable"}) {
            LedgerInputs p{host, 4705, measured, store, true, MiB};
            p.checkpoints.share = share;
            p.tier_target_bytes = 1024 * MiB;
            p.pin_margin_bytes = 256 * MiB;
            p.host_facts["amdgpu_pin"]["cap_mib"] = 56124 + 16 * 112 + 2000;   // pinned consumers + floor + 2000 MiB
            const auto short_of = bc::serving::host_ledger(p);
            assert(short_of.checkpoint_slots >= 16 && short_of.checkpoint_slots < 72);
            // The pin room then loses less than the margin: the same store and tier still fit.
            const uint64_t pinned_mib = 56124 + short_of.checkpoint_slots * 112 + 1024;
            const bool margin = std::string(share) == "resumable";
            assert(pinned_mib + (margin ? 128 : 0) <= 56124 + 16 * 112 + 2000);
        }
        // The production ledger carries the drift margin as a consumer. The default share does not move with the pin margin,
        // RAM-limited or pin-limited; resumable leaves it under the pin cap only, so a roomy cap changes nothing.
        {
            auto consumers = measured;
            consumers.push_back({"drift_margin", 1024 * MiB, Residence::pageable, "calibration", ""});
            LedgerInputs r{host, 4705, consumers, store, true, MiB};
            r.tier_target_bytes = 12288 * MiB;
            for (const char* share : {"tier_first", "resumable"}) {
                r.checkpoints.share = share;
                r.split_tier = std::string(share) == "resumable";
                r.host_facts["amdgpu_pin"]["cap_mib"] = 91076;
                r.pin_margin_bytes = 0;
                const auto plain = bc::serving::host_ledger(r);
                r.pin_margin_bytes = 1024 * MiB;
                const auto with_margin = bc::serving::host_ledger(r);
                assert(with_margin.checkpoint_slots == plain.checkpoint_slots && with_margin.host_kv_mib == plain.host_kv_mib);
                if (std::string(share) != "tier_first") continue;
                assert(plain.checkpoint_slots == 51);
                r.host_facts["amdgpu_pin"]["cap_mib"] = 72000;
                const auto pinned = bc::serving::host_ledger(r);
                assert(pinned.checkpoint_slots == 32 && pinned.host_kv_mib == 12288);
            }
        }
        const auto split = bc::serving::split_store(83076 * MiB, 10405 * MiB, 15608 * MiB, MiB);
        assert(split.tier == 15608 * MiB && split.idle / slot == 430);
    }
    in.checkpoints.share = "most";
    refused = false;
    try {
        (void)bc::serving::host_ledger(in);
    } catch (const std::exception& e) {
        refused = std::string(e.what()).find("want, floor, tier_first or resumable") != std::string::npos;
    }
    assert(refused);
    // tier_first: the tier takes its target out of what the floor leaves, the store the remainder, up to its
    // want.
    in.checkpoints.share = "tier_first";
    in.tier_target_bytes = 12288 * MiB;
    l = bc::serving::host_ledger(in);
    // floor 16 x 112 MiB leaves 83020 - (48824 + 7300 + 3072) - 1792 - 4705 = 17327 MiB; the tier takes 12288
    // and the store 16 + (17327 - 12288) / 112 = 60 slots of a want of 72.
    assert(l.host_kv_mib == 12288 && l.checkpoint_slots == 60);
    assert(l.explain.at("checkpoints").at("want_slots") == 72 &&
           l.explain.at("checkpoints").at("floor_slots") == 16);
    assert(l.explain.at("checkpoints").at("why").get<std::string>().find("takes 12288 MiB first") !=
           std::string::npos);
    assert(l.explain.at("host_kv_why").get<std::string>().find("calibrated target") != std::string::npos);
    {
        auto extra = in;
        extra.checkpoints.target_slots = 144;
        const auto tight = bc::serving::host_ledger(extra);
        assert(tight.host_kv_mib == 12288 && tight.checkpoint_slots == 60);
        extra.tier_target_bytes = 4096 * MiB;
        const auto partial = bc::serving::host_ledger(extra);
        assert(partial.host_kv_mib == 4096 && partial.checkpoint_slots == 134);
        extra.tier_target_bytes = 2048 * MiB;
        extra.min_tier_bytes = MiB;
        const auto roomy = bc::serving::host_ledger(extra);
        assert(roomy.host_kv_mib == 2048 && roomy.checkpoint_slots == 144);
        assert(roomy.explain.at("checkpoints").at("want_slots") == 72);
        // The pin cap leaves room for 100 slots and the drift margin takes two. The tier is unchanged.
        extra.host_facts["amdgpu_pin"]["cap_mib"] = 48824 + 7300 + 2048 + 100 * 112;
        extra.pin_margin_bytes = 224 * MiB;
        const auto pinned = bc::serving::host_ledger(extra);
        assert(pinned.checkpoint_slots == 98 && pinned.host_kv_mib == 2048);
        extra.host_facts["amdgpu_pin"]["cap_mib"] = 48824 + 7300 + 2048 + 72 * 112;
        assert(bc::serving::host_ledger(extra).checkpoint_slots == 72);
        extra.host_facts = host;
        extra.retention_keep = false;
        assert(bc::serving::host_ledger(extra).checkpoint_slots == 72);
        extra.retention_keep = true;
        extra.checkpoints.target_slots = 32;
        assert(bc::serving::host_ledger(extra).checkpoint_slots == 72);
    }
    // A target larger than the room: the tier takes the room the floor leaves and the store stays at its floor.
    in.tier_target_bytes = 40000 * MiB;
    l = bc::serving::host_ledger(in);
    assert(l.host_kv_mib == 17327 && l.checkpoint_slots == 16);
    assert(l.explain.at("host_kv_why").get<std::string>().find("below its calibrated target") !=
           std::string::npos);
    in.checkpoints.share = "want";
    in.tier_target_bytes = 0;
    // The compiled-in share reproduces today's launch: tier first, 12 GiB.
    const auto standard = bc::serving::Calibration::standard();
    const bc::serving::CalibrationMatch long_context{"m", "qwen27b-tp3-long-q8", "latency"};
    assert(standard.get("calibration.checkpoint_share", long_context).value == "tier_first");
    assert(standard.integer("calibration.checkpoint_target_slots", long_context) == 144);
    assert(!standard.find("calibration.checkpoint_target_slots", {"m", "flashnext-4gpu", "latency"}));
    assert(standard.get("calibration.checkpoint_share", {"m", "flashnext-4gpu", "latency"}).value ==
           "tier_first");
    assert(standard.get("calibration.checkpoint_share", {"m", "nemochonk-tp3-xtx", "latency"}).value ==
           "resumable");
    assert(standard.integer("calibration.host_kv_tier.target_mib", {"m", "flashnext-4gpu", "latency"}) ==
           12288);

    // The engine plan (rad0011's JSON) is strict.
    const Json plan = Json::parse(R"json({
      "plan_version": 1, "producer": "radiance --plan-memory (rad0011)",
      "host": [{"name": "ngram_table", "bytes": 51196575744, "residence": "pinned",
                "from": "engine plan (rad0011: weight_footprint, resolve_table_placement)",
                "remedy": "set engine.ngram_placement = \"disk\""}],
      "checkpoints": {"slot_bytes": 117941452, "floor_slots": 8, "want_slots": 72,
                      "from": "engine plan (rad0011: KVManager::checkpoint_bytes, checkpoint_slots_want)"},
      "kv_one_session": {"bytes": 4000000000, "from": "engine plan (rad0011: VramFacts::kv_one)"},
      "host_kv_tier": {"slot_bytes": 262144, "block_tokens": 16, "pool_tokens": 400000, "from": "engine plan (rad0011)"},
      "vram": {"claimable": 31224000000, "statics": 5800000000, "elastic": 25400000000, "experts": 0,
               "kv": 22800000000, "stage": 2600000000, "kv_resolved": 22799187968, "expert_floor": 0, "kv_ceiling": 40000000000,
               "expert_ceiling": 9000000000, "from": "engine plan (rad0011: vram_budget_resolve)",
               "cards": [{"capacity": 34208743424, "free": 33900000000, "engine_expert_plane": 9000000000,
                          "expert_unit_max": 2537472}]},
      "host_pool_mib": 9216})json");
    const auto parsed = bc::serving::decode_engine_plan(plan, "test");
    assert(parsed.host.size() == 1 && parsed.host[0].residence == bc::serving::v2::Residence::kPinned);
    assert(parsed.checkpoints.want_slots == 72 && parsed.checkpoints.floor_slots == 8);
    assert(parsed.kv_one_session.bytes == 4000000000ll && parsed.host_pool_mib == 9216);
    assert(parsed.vram.cards.size() == 1 && parsed.vram.kv_resolved == 22799187968ll);
    auto rejects = [](Json j, const std::string& needle) {
        try {
            (void)bc::serving::decode_engine_plan(j, "test");
        } catch (const std::exception& e) {
            if (std::string(e.what()).find(needle) != std::string::npos)
                return;
            throw std::runtime_error("wrong engine plan diagnostic for " + needle + ": " + e.what());
        }
        throw std::runtime_error("expected engine plan refusal containing " + needle);
    };
    Json bad = plan;
    bad["extra"] = 1;
    rejects(bad, "extra: unknown member");
    bad = plan;
    bad["plan_version"] = 2;
    rejects(bad, "must be 1");
    bad = plan;
    bad["host"][0]["residence"] = "swap";
    rejects(bad, "is not one of pinned, mlocked, pageable");
    bad = plan;
    bad["host"][0]["bytes"] = -1;
    rejects(bad, "below the minimum 0");
    bad = plan;
    bad["host"].push_back(plan["host"][0]);
    rejects(bad, "duplicate consumer ngram_table");
    bad = plan;
    bad["host"][0].erase("from");
    rejects(bad, "from: missing required member");
    bad = plan;
    bad["checkpoints"]["floor_slots"] = 99;
    rejects(bad, "floor_slots exceeds want_slots");
    bad = plan;
    bad["vram"].erase("kv");
    rejects(bad, "kv: missing required member");
    bad = plan;
    bad["vram"]["cards"] = Json::array();
    rejects(bad, "needs at least 1 item");
    bad = plan;
    bad["vram"]["cards"][0]["arch"] = "gfx1201";
    rejects(bad, "arch: unknown member");
}

// Extreme byte counts must refuse rather than wrap into apparently empty room.
void host_ledger_overflow() {
    using namespace bc::serving;
    constexpr uint64_t MiB = 1048576;
    LedgerInputs base;
    base.host_facts = {{"mem_available_mib", 1024}, {"mem_free_mib", 1024},
                       {"memory_cgroups", Json::array()}, {"amdgpu_pin", {{"loaded", false}}},
                       {"memlock", {{"limit_mib", nullptr}, {"cap_ipc_lock", false}}}};
    const auto refuses = [&](const LedgerInputs& in, const std::string& name) {
        bool refused = false;
        try { (void)host_ledger(in); }
        catch (const std::runtime_error& e) {
            const std::string why(e.what());
            refused = why.find("overflow") != std::string::npos && why.find(name) != std::string::npos;
        }
        assert(refused);
    };
    auto in = base;
    in.checkpoints = {uint64_t{1} << 63, 2, 2, "measured", "want", "plan"};
    refuses(in, "checkpoint");
    in = base;
    in.consumers = {{"enormous", UINT64_MAX}, {"one_more", 1}};
    refuses(in, "one_more");
    in = base;
    in.reserve_mib = uint64_t{1} << 44;
    refuses(in, "host_reserve_mib");
    in = base;
    in.host_facts["mem_available_mib"] = uint64_t{1} << 44;
    refuses(in, "MemAvailable");
    in = base;
    in.host_facts["memory_cgroups"].push_back({{"dir", "fixture"}, {"room_mib", uint64_t{1} << 44}});
    refuses(in, "cgroup");
    in = base;
    in.host_facts["amdgpu_pin"] = {{"loaded", true}, {"lifted", false}, {"cap_mib", uint64_t{1} << 44}};
    refuses(in, "pin cap");
    in = base;
    in.host_facts["memlock"]["limit_mib"] = uint64_t{1} << 44;
    refuses(in, "MEMLOCK");
    // Ceiling MiB conversion itself must be safe at UINT64_MAX.
    in = base;
    in.consumers = {{"enormous", UINT64_MAX}};
    try { (void)host_ledger(in); assert(false); }
    catch (const std::runtime_error& e) {
        assert(std::string(e.what()).find("17592186044416 MiB planned") != std::string::npos);
    }
    in = base;
    in.reserve_mib = 1;
    in.checkpoints = {UINT64_MAX, 1, 1, "measured", "want", "plan"};
    refuses(in, "reserve + checkpoint");
    // The rounded slot give-back must not wrap when short_by + slot_bytes would overflow.
    in = base;
    in.host_facts["mem_available_mib"] = UINT64_MAX / MiB;
    in.checkpoints = {uint64_t{1} << 63, 0, 1, "measured", "want", "plan"};
    in.min_tier_bytes = UINT64_MAX;
    const auto rounded = host_ledger(in);
    assert(rounded.checkpoint_slots == 0 && rounded.host_kv_mib == 0);
    assert(host_ledger(base).host_kv_mib == 1024);
    // Page-cache pressure must not deny an otherwise admissible pinned tier.
    in = base;
    in.host_facts["mem_free_mib"] = 1;
    in.host_facts["amdgpu_pin"] = {{"loaded", true}, {"lifted", false}, {"cap_mib", 1024}};
    in.consumers = {{"pinned pool", 512 * MiB, Residence::pinned}};
    assert(host_ledger(in).host_kv_mib == 512);
    in.host_facts["mem_available_mib"] = 256;
    try { (void)host_ledger(in); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string(e.what()).find("MemAvailable") != std::string::npos); }
    in.host_facts["mem_available_mib"] = 1024;
    in.host_facts["amdgpu_pin"]["cap_mib"] = 256;
    try { (void)host_ledger(in); assert(false); }
    catch (const std::runtime_error& e) { assert(std::string(e.what()).find("pin cap") != std::string::npos); }
    in = base;
    in.reserve_mib = 512;
    in.consumers = {{"exact", 512 * MiB}};
    assert(host_ledger(in).host_kv_mib == 0);
}

// RSC26: `memory.host_kv_mib = auto`. Round figures, not a model's.
void host_kv_auto_rule() {
    using namespace bc::serving;
    const std::string automatic(v2::kOwnerDefault_host_kv_auto);
    constexpr uint64_t MiB = 1048576;
    const auto size = [&](const HostKvDemand& d, uint64_t room, const Json& request) {
        return size_host_kv(d, room, request, automatic);
    };
    for (const Json& value : {Json(0), Json(61440), Json("auto"), Json("1.5x kv"), Json("2x session"), Json("0.25x kv")})
        (void)parse_host_kv_setting(value);
    for (const Json& bad : {Json(-1), Json(1.5), Json(true), Json("0x kv"), Json("-1x kv"), Json("nanx kv"),
                           Json("1e2x kv"), Json("2x cache"), Json("1.5 x kv"), Json("1.x kv"), Json("auto ")}) {
        bool refused = false;
        try { (void)parse_host_kv_setting(bad); }
        catch (const std::invalid_argument& e) { refused = std::string(e.what()).find("memory.host_kv_mib") != std::string::npos; }
        assert(refused);
    }
    const HostKvDemand d{MiB, 16, 0, 320, 640};
    // Nothing stated (RSC59): auto only where it asks for more than the fixed default (here 60 MiB).
    assert(unstated_host_kv(d, 59, automatic) == Json("auto"));
    assert(unstated_host_kv(d, 60, automatic) == Json(60));
    assert(unstated_host_kv(d, 12288, automatic) == Json(12288));
    assert(unstated_host_kv(HostKvDemand{0, 0, 0, 320, 640}, 12288, automatic) == Json(12288));
    assert(size(d, 1000, "auto").mib == 60);
    assert(size(d, 1000, "2x session").mib == 40);
    assert(size(d, 1000, "0.25x kv").mib == 10);
    assert(size(d, 1000, "0.3x kv").mib == 12);
    assert(size(d, 1000, 17).mib == 17);
    assert(size(d, 1000, 0).mib == 0);
    for (const Json& request : {Json("auto"), Json("2x session"), Json(61440)}) {
        assert(size(d, 7, request).mib == 7);
        assert(size(d, 7, request).why.find("room after system reserve") != std::string::npos);
        assert(size(d, 0, request).mib == 0);
    }
    assert(host_system_reserve_mib(0.2, 192512) == 38503); // fractional MiB rounds up
    // Real 2x450560 geometry. slot_bytes is aggregate across ranks; no extra TP factor.
    const HostKvDemand incident{802816, 16, 72, 450560, 959488};
    auto out = size(incident, 163605, "auto");
    assert(out.mib == 68870 && out.mib < 163605 / 2);
    assert(size(incident, 152740, "auto").mib == 68870); // never the incident's 149 GiB
    assert(size(incident, 163605, "2x session").mib == 43120);
    // Available room and reserve apply before every expression/fixed cap.
    LedgerInputs in;
    in.host_facts = {{"mem_total_mib", 192512}, {"mem_available_mib", 163605}, {"mem_free_mib", 120000},
                     {"memory_cgroups", Json::array()}, {"amdgpu_pin", {{"loaded", false}}},
                     {"memlock", {{"limit_mib", nullptr}, {"cap_ipc_lock", false}}}};
    in.reserve_mib = host_system_reserve_mib(0.2, 192512);
    in.consumers.push_back({"engine", 1000 * MiB, Residence::pageable, "measured", ""});
    in.checkpoints = {MiB, 1, 72, "measured", "want", "plan"};
    in.min_tier_bytes = incident.slot_bytes;
    const auto ledger = host_ledger(in);
    assert(ledger.host_kv_mib == 163605 - in.reserve_mib - 1000 - 72);
    assert(size(incident, ledger.host_kv_mib, "auto").mib == 68870);
    assert(size(incident, ledger.host_kv_mib, 149 * 1024).mib == ledger.host_kv_mib);
    // Expression capacities ceil to sufficient MiB, while fixed and room caps stay ceilings.
    const HostKvDemand uneven{MiB + 1, 16, 0, 16, 16};
    assert(size(uneven, 10, "1x session").mib == 2);
    assert(size(uneven, 10, "1x kv").mib == 2);
    assert(size(uneven, 10, "1.5x kv").mib == 2);
    assert(size(uneven, 10, "0.9999999x session").mib == 2);
    assert(size(uneven, 10, "0.5x kv").mib == 0); // ceil target still cannot hold a block
    assert(size(uneven, 1, "1x kv").mib == 0);
    assert(size(uneven, 10, 1).mib == 0);
    assert(size(uneven, 10, 2).mib == 2);
    assert(size({MiB + 1, 16, 1, 16, 160}, 10, "100x kv").mib == 2);
    // Checkpoint-backed history and exact manifest limits remain defensible bounds.
    assert(size({MiB, 16, 8, 321, 100000}, 100000, "100x kv").mib == 168);
    assert(size({MiB + 1, 16, 0, 320, 640}, 1, "auto").mib == 0);
    for (const HostKvDemand& none : {HostKvDemand{0, 16}, HostKvDemand{MiB, 0}})
        assert(size(none, 100000, "auto").mib == 0);
    assert(size({MiB, 16, 0, 16, UINT64_MAX}, UINT64_MAX, "999999999999999999999x kv").mib == kWireUintMax / MiB);
}

void measured_plan_cache(Fixture& t) {
    namespace sv = bc::serving;
    // Container identity: the metadata tables, not the payload.
    const auto model = t.root / "plan-model.rad";
    bc::test::write_rad(model, 2, 8, 128, 128, {});
    const std::string id = sv::container_identity(model);
    assert(id.size() == 64 && sv::container_identity(model) == id);
    // Where the file sits and when it was touched are not part of it: a moved model keeps its stored plan.
    const auto moved = t.root / "moved" / "other-name.rad";
    std::filesystem::create_directories(moved.parent_path());
    std::filesystem::rename(model, moved);
    std::filesystem::last_write_time(moved, std::filesystem::last_write_time(moved) + std::chrono::hours(1));
    assert(sv::container_identity(moved) == id);
    std::filesystem::rename(moved, model);
    bc::test::write_rad(model, 2, 9, 128, 128, {});
    assert(sv::container_identity(model) != id);
    // Engine identity: the binary and every runtime-home file.
    const auto bin = t.file("engine/bin/radiance", "engine-binary-v1");
    (void)t.file("engine/runtime-home/kernels/libr4d.so", "kernels-v1");
    const std::string eid = sv::engine_identity(bin, t.root / "engine/runtime-home");
    (void)t.file("engine/runtime-home/kernels/libr4d.so", "kernels-v2");
    assert(sv::engine_identity(bin, t.root / "engine/runtime-home") != eid);
    // Identity validation must not allocate entire runtime libraries on the
    // heap: that changes live host room while a native start measures it.
    // The child derives a memory limit from its own address space and the
    // fixture size; there is no machine-specific memory budget in this test.
    {
        const fs::path large = t.file("engine/runtime-home/kernels/large-test.so",
                                      std::string(32u * 1024u * 1024u, 'x'));
        const std::string expected = sv::engine_identity(bin, t.root / "engine/runtime-home");
        const pid_t child = ::fork();
        assert(child >= 0);
        if (child == 0) {
            size_t pages = 0;
            std::ifstream("/proc/self/statm") >> pages;
            struct rlimit limit{};
            if (pages == 0 || ::getrlimit(RLIMIT_AS, &limit) != 0) _exit(2);
            const rlim_t extra = static_cast<rlim_t>(fs::file_size(large) / 8);
            const rlim_t requested = static_cast<rlim_t>(pages) * static_cast<rlim_t>(::sysconf(_SC_PAGESIZE)) + extra;
            limit.rlim_cur = limit.rlim_max == RLIM_INFINITY ? requested : std::min(requested, limit.rlim_max);
            if (::setrlimit(RLIMIT_AS, &limit) != 0) _exit(3);
            try {
                _exit(sv::engine_identity(bin, t.root / "engine/runtime-home") == expected ? 0 : 4);
            } catch (...) {
                _exit(5);
            }
        }
        int status = 0;
        assert(::waitpid(child, &status, 0) == child);
        assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
    }
    // The key covers the planning inputs, the card and the host pool the plan echoes; not the memory outputs
    // the plan feeds (host KV tier, headroom) nor where the engine listens or lives (port, runtime home, model
    // path).
    const auto r = tresolve(t.standard(), t.facts);
    const auto native_file = t.file("plan-key-fleet.yaml", "cards: [0]\nmodels: {tiny: {model: tiny.rad}}\n");
    const auto native = sv::NativeConfigSnapshot::read(native_file, t.root);
    const Json k = sv::plan_key_inputs(r.values, t.facts, id, "", native);
    assert(k.at("card").at("arch") == "gfx1201" && k.at("card").at("vram_total_mib") == 32624);
    assert(k.at("layout") == "flashnext-4gpu");
    for (const char* absent : {"prefix_cache_mib", "host_headroom_mib", "port", "radiance_home", "model"})
        assert(!k.at("engine").contains(absent));
    assert(k.at("engine").contains("host_pool_mib") && k.at("engine").contains("max_num_seqs"));
    const auto worker = t.file("engine/runtime-home/helpers/r3_moe_worker", "helper-binary-v1");
    Json native_values = r.values;
    native_values["engine"]["radiance_home"] = (t.root / "engine/runtime-home").string();
    const Json native_key = sv::plan_key_inputs(native_values, t.facts, id, "", native);
    assert(native_key.at("cache_version") == 5 && native_key.at("native_config").at("sha256") == native.sha256() &&
           native_key.at("native_config").at("resolution_root") == t.root.string());
    assert(native_key.at("native_config").at("rank_devices").size() == r.values.at("layout").at("engine_cards").size() +
                                                                          r.values.at("layout").at("helper_cards").size());
    // Volatile free host/GPU memory is checked by fresh admission, not
    // included in the reusable plan identity or its derived helper budgets.
    // Re-resolve between captures to catch a hidden dependency as well as
    // an accidental facts field added directly to the plan key.
    {
        Json live = t.facts;
        live["host"]["mem_available_mib"] = live["host"].at("mem_available_mib").get<int64_t>() - 1;
        for (auto& card : live["gpus"])
            card["vram_available_mib"] = card.at("vram_available_mib").get<int64_t>() - 1;
        const Resolved changed = tresolve(t.standard(), live);
        Json changed_native_values = changed.values;
        changed_native_values["engine"]["radiance_home"] = native_values.at("engine").at("radiance_home");
        assert(sv::plan_key_inputs(changed_native_values, live, id, "", native) == native_key);
        assert(sv::plan_key_inputs(changed.values, live, id, "", native) == k);
        // Physical VRAM capacity, unlike availability, genuinely changes the
        // card's identity and must invalidate this exact key.
        live["gpus"][2]["vram_total_mib"] = live["gpus"][2].at("vram_total_mib").get<int64_t>() - 1;
        assert(sv::plan_key_inputs(native_values, live, id, "", native) != native_key);
    }
    Json reordered_values = native_values;
    assert(reordered_values.at("layout").at("helper_cards").size() > 1);
    std::swap(reordered_values["layout"]["helper_cards"][0],
              reordered_values["layout"]["helper_cards"][1]);
    assert(sv::plan_key(sv::plan_key_inputs(reordered_values, t.facts, id, "", native)) !=
           sv::plan_key(native_key));
    const auto other_root = t.root / "other-root";
    std::filesystem::create_directories(other_root);
    const auto same_bytes_other_root = sv::NativeConfigSnapshot::read(native_file, other_root);
    assert(sv::plan_key(sv::plan_key_inputs(native_values, t.facts, id, "", same_bytes_other_root)) !=
           sv::plan_key(native_key));
    write(worker, "helper-binary-v2");   // a rebuilt helper keeps the key: no build is part of it
    assert(sv::plan_key(sv::plan_key_inputs(native_values, t.facts, id, "", native)) ==
           sv::plan_key(native_key));
    Json v = r.values;
    for (const char* moved : {"prefix_cache_mib", "host_headroom_mib", "port"}) {
        v = r.values;
        v["engine"][moved] = 1;
        assert(sv::plan_key(sv::plan_key_inputs(v, t.facts, id, "", native)) == sv::plan_key(k));
    }
    v = r.values;
    v["engine"]["host_pool_mib"] =
        1; // the plan echoes the pool: a plan measured under another pool is another plan
    assert(sv::plan_key(sv::plan_key_inputs(v, t.facts, id, "", native)) != sv::plan_key(k));
    v = r.values;
    v["engine"]["checkpoint_interval"] = 2048;
    assert(sv::plan_key(sv::plan_key_inputs(v, t.facts, id, "", native)) != sv::plan_key(k));
    // Engine arguments passed through verbatim can change the plan, so they are part of the key.
    assert(sv::plan_key(sv::plan_key_inputs(r.values, t.facts, id, "--kv-resident 65536", native)) !=
           sv::plan_key(k));
    assert(sv::plan_key(sv::plan_key_inputs(r.values, t.facts, id, "--kv-resident 65536", native)) ==
           sv::plan_key(sv::plan_key_inputs(r.values, t.facts, id, "--kv-resident 65536", native)));
    // Every launcher setting that reaches the engine changes the key (a plan is never found for another
    // configuration); only the port, the runtime-home and model paths and the memory outputs the plan feeds do
    // not.
    {
        const std::string base_key = sv::plan_key(k);
        const std::pair<const char*, Json> changes[] = {
            {"service.objective", "latency"},
            {"service.max_sessions", 4},
            {"service.max_context", 131072},
            {"engine.max_num_batched_tokens", 1024},
            {"engine.checkpoint_interval", 2048},
            {"engine.kv_cache_dtype", "bf16"},
            {"engine.num_speculative_tokens", 2},
            {"engine.rope_scaling", "yarn:4"},
            {"engine.ngram_placement", "disk"},
            {"engine.prefix_resume", "exact"},
            {"engine.tp", 2},
            {"memory.helper_budgets_mib", {22528,22528,7168}},
            };   // tuning options move the key through the native YAML digest, not through the resolved values
        for (const auto& [key, value] : changes) {
            auto opts = t.standard();
            opts.decisions.emplace_back(key, value);
            try {
                const auto changed = tresolve(opts, t.facts);
                if (sv::plan_key(sv::plan_key_inputs(changed.values, t.facts, id, "", native)) == base_key)
                    throw std::runtime_error(std::string("the plan key ignores ") + key);
            } catch (const std::exception& e) {
                // a value the schema refuses is no configuration at all; every other change must move the key
                if (std::string(e.what()).find(key) == std::string::npos)
                    throw;
            }
        }
        const std::pair<const char*, Json> same[] = {{"engine.port", 36081},
                                                            {"memory.host_kv_mib", 6144}};
        for (const auto& [key, value] : same) {
            auto opts = t.standard();
            opts.decisions.emplace_back(key, value);
            assert(sv::plan_key(sv::plan_key_inputs(tresolve(opts, t.facts).values, t.facts, id, "", native)) ==
                   base_key);
        }
    }
    // RSC30: the host KV tier's cache method is recorded when the native YAML states it, and only from there.
    {
        std::vector<std::string> kernels;   // the config's own list, as the engine's parser would report it
        std::stringstream listed(r.values.at("engine").at("kernels").get<std::string>());
        for (std::string kernel; std::getline(listed, kernel, ',');) kernels.push_back(kernel);
        sv::NativeEngineSettings stated{36081, 262144, 8, 2048, 4096, 3, kernels, "expert_tiered", "ram", "bf16_i8",
                                        "none", "nearest", true, false, std::nullopt, {}, "copy-all"};
        auto opts = t.standard();
        const auto recorded = tresolve(opts, t.facts, &stated);
        assert(recorded.values.at("engine").at("kv_cache_method") == "copy-all");
        assert(!recorded.values.at("engine").contains("overlap_size"));
        auto sized = stated;
        sized.kv_cache_method = "overlap";
        sized.overlap_size = "responsive";
        const auto resolved = tresolve(opts, t.facts, &sized);
        assert(resolved.values.at("engine").at("kv_cache_method") == "overlap");
        assert(resolved.values.at("engine").at("overlap_size") == "responsive");
        assert(recorded.provenance.at("engine.kv_cache_method").at("origin") == "native");
        assert(sv::plan_key(sv::plan_key_inputs(recorded.values, t.facts, id, "", native)) != std::string());
        opts.decisions.push_back({"engine.kv_cache_method", "copy-all"});
        for (const char* authored : {"copy-all", ""}) {   // beside the YAML's own, and with the YAML silent
            stated.kv_cache_method = authored;
            bool refused = false;
            try {
                tresolve(opts, t.facts, &stated);
            } catch (const std::runtime_error& e) {
                refused = std::string(e.what()).find("models.<id>.kv-cache-method") != std::string::npos;
            }
            assert(refused);
        }
        stated.kv_cache_method.clear();
        assert(!tresolve(t.standard(), t.facts, &stated).values.at("engine").contains("kv_cache_method"));
    }
    // Store, then lookup; a miss is nothing; a tampered entry is an error.
    const auto dir = t.root / "plan-cache";
    assert(!sv::plan_cache_lookup(dir, k).has_value());
    const Json plan = Json::parse(R"json({
      "plan_version": 1, "producer": "radiance --plan-memory (rad0011)", "host": [],
      "checkpoints": {"slot_bytes": 1048576, "floor_slots": 8, "want_slots": 72, "from": "engine plan (test)"},
      "kv_one_session": {"bytes": 4096, "from": "engine plan (test)"},
      "host_kv_tier": {"slot_bytes": 64, "block_tokens": 16, "pool_tokens": 4096, "from": "engine plan (test)"},
      "vram": {"claimable": 10, "statics": 1, "elastic": 9, "experts": 0, "kv": 9, "stage": 0, "kv_resolved": 9, "expert_floor": 0,
               "kv_ceiling": 9, "expert_ceiling": 0, "from": "engine plan (test)",
               "cards": [{"capacity": 10, "free": 10, "engine_expert_plane": 0, "expert_unit_max": 1}]},
      "host_pool_mib": 9216})json");
    const Json ranks = {{"schema_version", 1},
                        {"kind", "radiance_p1_rank_demand"},
                        {"gpu", Json::array()},
                        {"resident_other_bytes", 0}};
    const auto native_dir = t.root / "native-plan-cache";
    Json native_plan = plan;
    if (r.values.at("engine").at("ngram_placement") == "ram")
        native_plan["host"].push_back({{"name", "ngram_table"}, {"bytes", 1048576},
                                       {"residence", "pinned"}, {"from", "rad0011 native test"},
                                       {"remedy", ""}});
    Json native_ranks = ranks;
    native_ranks["gpu"].push_back({{"bdf", r.values.at("layout").at("engine_cards").at(0)},
                                   {"required_bytes", 10}, {"fixed_bytes", 1}, {"claimable_bytes", 10},
                                   {"evidence", "rad0011 test rank"}});
    auto refuse_owned_ranks = [&](Json bad_ranks, const std::string& expected) {
        try {
            (void)sv::plan_cache_store_owned(
                native_dir, native_key, native_plan, bad_ranks, r.values, sv::HostResident{2304, 1536},
                sv::OwnerMeasurementEvidence{"invalid-native-attempt", sv::sha256_hex("measuring-manifest")});
        } catch (const std::runtime_error& error) {
            assert(std::string(error.what()).find(expected) != std::string::npos);
            return;
        }
        assert(false && "invalid owned rank demand must refuse");
    };
    Json bad_bdf = native_ranks;
    bad_bdf["gpu"][0]["bdf"] = "0000:ff:00.0";
    refuse_owned_ranks(bad_bdf, "differs from selected ordered engine devices");
    Json bad_bytes = native_ranks;
    bad_bytes["gpu"][0]["required_bytes"] = 0;
    refuse_owned_ranks(bad_bytes, "out of measured wire range");
    Json inconsistent_claimable = native_ranks;
    inconsistent_claimable["gpu"][0]["claimable_bytes"] = 11;
    refuse_owned_ranks(inconsistent_claimable,
                       "owner rank claimable VRAM differs from the engine plan's same-rank free VRAM facts");
    const auto native_stored = sv::plan_cache_store_owned(
        native_dir, native_key, native_plan, native_ranks, r.values, sv::HostResident{2304, 1536},
        sv::OwnerMeasurementEvidence{"native-test-attempt", sv::sha256_hex("measuring-manifest")});
    const auto native_found = sv::plan_cache_lookup(native_dir, native_key);
    assert(native_found && native_found->key == native_stored.key);
    const fs::path native_entry_path = native_dir / (native_stored.key + ".json");
    Json native_entry;
    {
        std::ifstream in(native_entry_path, std::ios::binary);
        in >> native_entry;
    }
    assert(native_entry.at("cache_version") == 5);
    Json changed_resident = native_entry;
    changed_resident["resident"]["engine_mib"] = 1537;
    write(native_entry_path, changed_resident.dump(2) + "\n");
    try {
        (void)sv::plan_cache_lookup(native_dir, native_key);
        assert(false && "owned measurement receipt must bind resident memory");
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find("owner measurement digest mismatch") != std::string::npos);
    }
    write(native_entry_path, native_entry.dump(2) + "\n");
    native_entry["cache_version"] = 4;
    write(native_entry_path, native_entry.dump(2) + "\n");
    try {
        (void)sv::plan_cache_lookup(native_dir, native_key);
        assert(false && "an entry of another cache version must be refused");
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find("cache_version differs from key inputs") != std::string::npos);
    }
    native_entry["cache_version"] = 5;
    write(native_entry_path, native_entry.dump(2) + "\n");
    // A plan is stored only for the configuration it belongs to: the host pool it echoes and the expected host
    // consumer list (the n-gram table exactly when it lives in RAM; nothing unknown).
    {
        auto decoded = [&](Json j) { return sv::decode_engine_plan(j, "test"); };
        auto refused_for = [&](const Json& values, const Json& plan_json, const std::string& needle) {
            try {
                sv::check_plan_for_configuration(values, decoded(plan_json));
            } catch (const std::exception& e) {
                if (std::string(e.what()).find(needle) != std::string::npos)
                    return;
                throw std::runtime_error("wrong store diagnostic for " + needle + ": " + e.what());
            }
            throw std::runtime_error("expected store refusal containing " + needle);
        };
        Json values = r.values;
        values["engine"]["ngram_placement"] = "disk";
        sv::check_plan_for_configuration(values, decoded(plan)); // host [] with the table on disk: fine
        Json with_table = plan;
        with_table["host"] = Json::array({{{"name", "ngram_table"},
                                           {"bytes", 1},
                                           {"residence", "pinned"},
                                           {"from", "engine plan (test)"},
                                           {"remedy", ""}}});
        refused_for(values, with_table, "places the n-gram table on disk");
        Json in_ram = r.values;
        in_ram["engine"]["ngram_placement"] = "ram";
        refused_for(in_ram, plan, "no ngram_table consumer");
        sv::check_plan_for_configuration(in_ram, decoded(with_table));
        Json other_pool = values;
        other_pool["engine"]["host_pool_mib"] = 1024;
        refused_for(other_pool, plan, "measured with a 9216 MiB host pool");
        Json unknown = with_table;
        unknown["host"].push_back(unknown["host"][0]);
        unknown["host"][1]["name"] = "mystery";
        refused_for(in_ram, unknown, "unknown host consumer mystery");
    }
    // An owned entry binds its plan, rank demand and resident memory to the owner measurement digest: an entry edited
    // by one byte, or missing its resident memory, is refused; a record filed under other key inputs is refused too.
    {
        const auto file = native_dir / (native_stored.key + ".json");
        const std::string original = [&] {
            std::ifstream in(file);
            std::ostringstream t;
            t << in.rdbuf();
            return t.str();
        }();
        auto refused_with = [&](Json e, const char* expected) {
            std::ofstream(file, std::ios::trunc) << e.dump();
            try {
                (void)sv::plan_cache_lookup(native_dir, native_key);
            } catch (const std::exception& error) {
                assert(std::string(error.what()).find(expected) != std::string::npos);
                return;
            }
            assert(false && "a tampered cache entry must be refused");
        };
        Json e = Json::parse(original);
        Json edited = e;
        edited["plan"]["host"] = Json::array({{{"name", "host_arenas"}, {"bytes", 100}, {"residence", "pinned"},
                                               {"from", "engine plan (test)"}, {"remedy", ""}}});
        refused_with(edited, "owner measurement digest mismatch");
        Json no_resident = e;
        no_resident.erase("resident");
        refused_with(no_resident, "missing resident");
        Json zero_engine = e;
        zero_engine["resident"] = {{"helpers_mib", 5}, {"engine_mib", 0}};
        refused_with(zero_engine, "");
        Json other_layout = e;
        other_layout["key_inputs"]["layout"] = "other";
        refused_with(other_layout, "");
        std::ofstream(file, std::ios::trunc) << original;
        assert(sv::plan_cache_lookup(native_dir, native_key));
    }
    // Plans and cache entries are read as the engine reads them: a repeated member is refused before any
    // decoding.
    {
        const std::string text = plan.dump();
        auto dup_refused = [&](const std::string& doc, const char* what) {
            try {
                (void)sv::parse_plan_json(doc, "dup.json");
            } catch (const std::exception& e) {
                return std::string(e.what()).find("dup.json") != std::string::npos;
            }
            std::fprintf(stderr, "duplicate member accepted: %s\n", what);
            return false;
        };
        assert(sv::parse_plan_json(text, "ok.json") == plan);
        assert(dup_refused("{\"host_pool_mib\":1,\"host_pool_mib\":2}", "top level"));
        assert(dup_refused("{\"vram\":{\"statics\":1,\"statics\":2}}", "nested vram"));
        assert(dup_refused("{\"host\":[{\"name\":\"a\",\"name\":\"b\"}]}", "inside a host consumer"));
        assert(dup_refused("{\"plan_version\":1", "truncated"));
        const auto dup_file = dir / "dup-plan.json";
        std::ofstream(dup_file) << "{\"a\":1,\"a\":1}";
        std::ostringstream read_back;
        read_back << std::ifstream(dup_file).rdbuf();
        assert(dup_refused(read_back.str(), "from a file"));
    }
    Json bad = plan;
    bad.erase("vram");
    bool refused = false;
    try {
        (void)sv::plan_cache_store_owned(
            native_dir, native_key, bad, native_ranks, r.values, sv::HostResident{2304, 1536},
            sv::OwnerMeasurementEvidence{"bad-plan-attempt", sv::sha256_hex("measuring-manifest")});
    } catch (const std::exception& e) {
        refused = std::string(e.what()).find("vram: missing required member") != std::string::npos;
    }
    assert(refused);
}



// RAD49 steps 3-4: two helpers behind a TP2 engine. The budgets are each card less its archs.yaml reserve (no
// budget-mib), the RX 6900 XT is the tail, the combine is on, and the manifest carries both helpers behind the
// two ranks.


/* RSC12: a config resolves exactly as the layout it replaces (every effective value; only the provenance names
 * the config file), a variant changes only what it states, and the loader refuses what it does not know. */

// Exercise the shipped bc-serve executable against the actual native
// config-loader/resolver/detector with a fake sys-root. No GPU or planner
// stubs and no Python parsing or permission-dependent assertions.
struct CommandResult {
    int exit_code;
    std::string output;
};
std::string serve_test_executable = BC_SERVE_EXE;
CommandResult run_bc_serve(const std::vector<std::string>& arguments,
                           const bc::serving::session::Env& env = {}) {
    int fds[2];
    if (::pipe(fds) != 0)
        throw std::runtime_error("cli test: pipe failed");
    const pid_t pid = ::fork();
    if (pid == -1)
        throw std::runtime_error("cli test: fork failed");
    if (pid == 0) {
        ::close(fds[0]);
        if (::dup2(fds[1], STDOUT_FILENO) == -1 || ::dup2(fds[1], STDERR_FILENO) == -1)
            ::_exit(127);
        ::close(fds[1]);
        std::vector<char*> argv;
        for (const auto& [key, value] : env) ::setenv(key.c_str(), value.c_str(), 1);
        const char* binary = serve_test_executable.c_str();
        argv.push_back(const_cast<char*>(binary));
        for (const auto& arg : arguments)
            argv.push_back(const_cast<char*>(arg.c_str()));
        argv.push_back(nullptr);
        ::execv(binary, argv.data());
        ::_exit(127);
    }
    ::close(fds[1]);
    std::string output;
    char buf[2048];
    for (;;) {
        const auto n = ::read(fds[0], buf, sizeof(buf));
        if (n == 0)
            break;
        if (n < 0) {
            if (errno == EINTR)
                continue;
            ::close(fds[0]);
            (void)::waitpid(pid, nullptr, 0);
            throw std::runtime_error("cli test: read failed");
        }
        output.append(buf, static_cast<size_t>(n));
    }
    ::close(fds[0]);
    int status = 0;
    if (::waitpid(pid, &status, 0) != pid)
        throw std::runtime_error("cli test: child wait failed");
    return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, output};
}
namespace sv = bc::serving;

// A build-tree start derives its runtime home: it is <build>/radiance_home of the --engine-binary, and this bc-serve
// must be the one in it.
void build_tree_runtime_home(Fixture& t) {
    namespace ss = bc::serving::session;
    const fs::path build = t.root / "tree-build";
    fs::create_directories(build / "bin");
    fs::create_directories(build / "radiance_home/bin");
    std::ofstream(build / "bin/radiance") << "#!/bin/sh\n";
    const fs::path owner = build / "radiance_home/bin/bc-serve";
    std::ofstream(owner) << "#!/bin/sh\n";
    const fs::path home = fs::weakly_canonical(build / "radiance_home");
    assert(ss::derive_build_runtime_home(owner, build / "bin/radiance") == home);
    const auto refused = [&](const fs::path& self, const fs::path& engine, const std::string& why) {
        try {
            (void)ss::derive_build_runtime_home(self, engine);
        } catch (const ss::PlanFailed& error) {
            assert(std::string(error.what()).find(why) != std::string::npos);
            return;
        }
        throw std::runtime_error("derive_build_runtime_home accepted: " + why);
    };
    // another build's bc-serve with this build's engine
    const fs::path other = t.root / "other-build";
    fs::create_directories(other / "radiance_home/bin");
    std::ofstream(other / "radiance_home/bin/bc-serve") << "#!/bin/sh\n";
    refused(other / "radiance_home/bin/bc-serve", build / "bin/radiance", "run the bc-serve of the build");
    // an engine that is not <build>/bin/radiance, and a build without a runtime home
    refused(owner, build / "radiance", "is not <build>/bin/radiance");
    fs::create_directories(t.root / "bare/bin");
    std::ofstream(t.root / "bare/bin/radiance") << "#!/bin/sh\n";
    refused(owner, t.root / "bare/bin/radiance", "has no radiance_home");
}

void layout_only_cli() {
    auto refused = [](std::vector<std::string> args, const std::string& flag) {
        args.push_back(flag);
        args.push_back("unused");
        auto result = run_bc_serve(args);
        if (result.exit_code == 0 || result.output.find("unknown option " + flag) == std::string::npos)
            throw std::runtime_error("expected rejection of " + flag + ": " + result.output);
    };
    for (const char* flag : {"--site", "--profile", "--set"}) {
        refused({}, flag);
        for (const char* command : {"explain", "serve", "start", "calibrate", "quality"})
            refused({command, "fixture"}, flag);
    }
    refused({}, "--validate");
    refused({}, "--explain");
}

// The lab calibration and live-policy options of the foreground owner no longer exist, so they are unknown options,
// not a refusal that a later start could lift. (--lab-experiment is checked below.)
void serve_has_no_lab_options() {
    for (const std::vector<std::string>& option :
         std::vector<std::vector<std::string>>{{"--calibration-run"}, {"--live-policy", "x.json"}, {"--calibration-prompts-a", "a"},
                                               {"--calibration-prompts-b", "b"}, {"--calibration-store", "s"}}) {
        std::vector<std::string> args = {"serve", "qwen27b-tp3-long-q8", "--run-dir", "lab-option-run"};
        args.insert(args.end(), option.begin(), option.end());
        const auto result = run_bc_serve(args);
        if (result.exit_code == 0 || result.output.find("serve: unknown option " + option.front()) == std::string::npos)
            throw std::runtime_error("serve accepted the removed lab option " + option.front() + ": " + result.output);
    }
}

// `calibrate` is the one command that takes --calibration-store: it records into the named, existing store and takes no --calibration; no other command
// accepts the option, so a serving start can neither name a store to ingest into nor ask for calibration.
void calibrate_takes_only_its_store() {
    const auto refused = [](const std::vector<std::string>& args, const std::string& why) {
        const auto result = run_bc_serve(args);
        if (result.exit_code == 0 || result.output.find(why) == std::string::npos)
            throw std::runtime_error("expected '" + why + "': " + result.output);
    };
    refused({"calibrate", "qwen27b-tp3-long-q8", "--run-dir", "cal-run"}, "--calibration-store FILE is required");
    refused({"calibrate", "qwen27b-tp3-long-q8", "--run-dir", "cal-run", "--calibration-store", "no-such-store.toml"}, "must be an existing ordinary file");
    refused({"calibrate", "qwen27b-tp3-long-q8", "--run-dir", "cal-run", "--calibration", "a.toml", "--calibration-store", "b.toml"}, "--calibration is not taken");
    {   // a zero-byte store, the documented way to begin, is seeded with the empty-store header before anything reads it
        { std::ofstream("cal-seed-store.toml", std::ios::trunc).flush(); }
        const auto result = run_bc_serve({"calibrate", "qwen27b-tp3-long-q8", "--run-dir", "cal-run", "--calibration-store", "cal-seed-store.toml"});
        std::ifstream in("cal-seed-store.toml");
        const std::string body((std::istreambuf_iterator<char>(in)), {});
        if (body != "schema_version = 1\n" || result.output.find("schema_version must be 1") != std::string::npos)
            throw std::runtime_error("calibrate did not seed a zero-byte store: [" + body + "] " + result.output);
    }
    refused({"start", "qwen27b-tp3-long-q8", "--run-dir", "cal-run", "--calibration-store", "s"}, "start: unknown option --calibration-store");
    refused({"quality", "qwen27b-tp3-long-q8", "--run-dir", "cal-run", "--calibration-store", "s"}, "quality: unknown option --calibration-store");
}

// `quality` and foreground `serve` take a forced placement schedule with --lab-experiment and nothing else; every
// malformed file is refused before any plan, `start` has no such option, and a lab serve takes no power apply.
void quality_lab_experiment_file(Fixture& t) {
    const auto read = [&](const std::string& name, const std::string& text) {
        return bc::serving::read_lab_placement_experiment(t.file(name.c_str(), text));
    };
    const auto refused = [&](const std::string& name, const std::string& text, const std::string& why) {
        try {
            read(name, text);
        } catch (const std::runtime_error& e) {
            if (std::string(e.what()).find(why) != std::string::npos) return;
            throw std::runtime_error("lab experiment " + name + " refused for another reason: " + e.what());
        }
        throw std::runtime_error("lab experiment " + name + " was accepted");
    };
    const auto swaps = read("lab-swaps.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":2,"steps":[
        {"kind":"swap","a_layer":0,"a_expert":3,"b_layer":0,"b_expert":9},
        {"kind":"move","a_layer":1,"a_expert":4,"destination":1}]}}})");
    if (swaps.transactions != 4 || swaps.helper_limit != 2)
        throw std::runtime_error("lab experiment: the explicit swap list was not counted");
    const auto automatic = read("lab-auto.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":3,"steps":[
        {"kind":"auto_swap","a_layer":0,"a_expert":2}]}}})");
    if (automatic.transactions != 3 || automatic.helper_limit != 3)
        throw std::runtime_error("lab experiment: the auto_swap schedule was not counted");
    bc::serving::require_experiment_helpers(automatic, 3);
    for (const size_t too_few : {size_t{0}, size_t{1}, size_t{2}}) {
        try {
            bc::serving::require_experiment_helpers(automatic, too_few);
        } catch (const std::runtime_error&) {
            continue;
        }
        throw std::runtime_error("lab experiment: a schedule naming helper 2 was accepted for " +
                                 std::to_string(too_few) + " helpers");
    }
    // The diagnostic same-placement epoch cycle (RHP11): observe mode, a period, no schedule; one helper is enough.
    const auto cycle = read("lab-epoch-cycle.json", R"({"placement":{"mode":"observe","epoch_cycle_s":2}})");
    if (cycle.epoch_cycle_s != 2 || cycle.transactions != 0 || cycle.helper_limit != 0)
        throw std::runtime_error("lab experiment: the epoch cycle form was not read");
    for (const size_t helpers : {size_t{0}, size_t{1}, size_t{3}}) bc::serving::require_experiment_helpers(cycle, helpers);
    refused("lab-cycle-zero.json", R"({"placement":{"mode":"observe","epoch_cycle_s":0}})", "epoch_cycle_s");
    refused("lab-not-json.json", "{", "is not a JSON object");
    refused("lab-array.json", "[]", "is not a JSON object");
    refused("lab-shape.json", R"({"shape":{"helper_common":{"combine":{"enabled":true}}}})", "must hold exactly `placement`");
    refused("lab-two.json", R"({"placement":{"mode":"observe"},"diagnostics":{}})", "must hold exactly `placement`");
    // ENG05: the lane trace alone is the one diagnostic a lab serve takes; it needs a helper to trace.
    const auto traced = read("lab-trace.json", R"({"diagnostics":{"lanes":{"trace_level":1}}})");
    if (traced.trace_level != 1 || traced.transactions || traced.epoch_cycle_s || traced.helper_limit)
        throw std::runtime_error("lab experiment: the lane trace was not read");
    bc::serving::require_experiment_helpers(traced, 1);
    try {
        bc::serving::require_experiment_helpers(traced, 0);
        throw std::runtime_error("lab experiment: a lane trace without a helper was accepted");
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("needs a layout with a helper") == std::string::npos) throw;
    }
    refused("lab-trace-zero.json", R"({"diagnostics":{"lanes":{"trace_level":0}}})", "trace_level");
    refused("lab-trace-more.json", R"({"diagnostics":{"lanes":{"trace_level":1,"capture_max":1}}})", "trace_level");
    refused("lab-observe.json", R"({"placement":{"mode":"observe"}})", "forced_churn");
    refused("lab-cycle.json", R"({"placement":{"mode":"forced_churn","epoch_cycle_s":5,"forced":{"repeat":1,"steps":[
        {"kind":"auto_swap","a_layer":0,"a_expert":1}]}}})", "forced_churn");
    refused("lab-no-steps.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":1,"steps":[]}}})", "steps");
    refused("lab-swap-b.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":1,"steps":[
        {"kind":"swap","a_layer":0,"a_expert":3}]}}})", "swap names both experts");
    refused("lab-move.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":1,"steps":[
        {"kind":"move","a_layer":0,"a_expert":3}]}}})", "a move needs a destination");
    refused("lab-same.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":1,"steps":[
        {"kind":"auto_swap","a_layer":1,"a_expert":1}]}}})", "two different helpers");
    refused("lab-unknown.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":1,"steps":[
        {"kind":"auto_swap","a_layer":0,"a_expert":1,"colour":1}]}}})", "colour");
    try {
        bc::serving::read_lab_placement_experiment(t.root / "no-such-experiment.json");
        throw std::runtime_error("a missing lab experiment file was accepted");
    } catch (const std::runtime_error& e) {
        if (std::string(e.what()).find("cannot read") == std::string::npos) throw;
    }

    // Through the command line: quality names the file, a bad one is refused before the plan; serve and start never
    // read it.
    const std::string bad = t.file("lab-cli-bad.json", R"({"placement":{"mode":"observe"}})").string();
    const std::string good = t.file("lab-cli-good.json", R"({"placement":{"mode":"forced_churn","forced":{
        "repeat":1,"steps":[{"kind":"auto_swap","a_layer":0,"a_expert":1}]}}})").string();
    const auto quality = [&](const std::string& file) {
        return run_bc_serve({"quality", "qwen27b-tp3-long-q8", "--run-dir", (t.root / "lab-cli-run").string(),
                             "--lab-experiment", file});
    };
    const auto refusal = quality(bad);
    if (refusal.exit_code == 0 || refusal.output.find("--lab-experiment") == std::string::npos ||
        refusal.output.find("forced_churn") == std::string::npos)
        throw std::runtime_error("quality did not refuse a non-forced experiment: " + refusal.output);
    const auto accepted = quality(good);
    if (accepted.output.find("--lab-experiment") != std::string::npos)
        throw std::runtime_error("quality refused a valid forced placement file: " + accepted.output);
    const auto lab_cli = [&](const std::string& cmd, const std::vector<std::string>& more) {
        std::vector<std::string> args = {cmd, "qwen27b-tp3-long-q8", "--run-dir", (t.root / "lab-cli-run").string()};
        args.insert(args.end(), more.begin(), more.end());
        return run_bc_serve(args);
    };
    const auto started = lab_cli("start", {"--lab-experiment", good});
    if (started.exit_code == 0 || started.output.find("start: unknown option --lab-experiment") == std::string::npos)
        throw std::runtime_error("start accepted --lab-experiment: " + started.output);
    const auto serve_bad = lab_cli("serve", {"--lab-experiment", bad});
    if (serve_bad.exit_code == 0 || serve_bad.output.find("forced_churn") == std::string::npos)
        throw std::runtime_error("serve did not refuse a non-forced experiment: " + serve_bad.output);
    const auto serve_good = lab_cli("serve", {"--lab-experiment", good});
    if (serve_good.output.find("unknown option") != std::string::npos ||
        serve_good.output.find("--lab-experiment") != std::string::npos)
        throw std::runtime_error("serve refused a valid forced placement file: " + serve_good.output);
    const auto powered = lab_cli("serve", {"--lab-experiment", good, "--allow-power-apply"});
    if (powered.exit_code == 0 || powered.output.find("takes no --allow-power-apply") == std::string::npos)
        throw std::runtime_error("a lab serve accepted --allow-power-apply: " + powered.output);
}

#ifndef BC_FAKE_ENGINE
#error "BC_FAKE_ENGINE must name the fake engine binary (session_fake_engine.cpp)"
#endif
// RSC02 step 1: the session owner's native plan step against the fixture's cards: the qwen27b config's YAML
// admitted, its engine's device visibility from the resolver's rank order, a cache miss measured by the engine
// (--plan-memory against the unmeasured manifest) and stored with the engine's reported start-up memory, and a
// derived host pool measured once more.
// Every plan also names its power profile on stderr; these checks count the plan-reuse lines.
std::string without_power_line(std::string text) {
    const size_t at = text.find("bc-serve: power profile default -> stock; no settings");
    assert(at != std::string::npos);
    return text.erase(at, text.find('\n', at) + 1 - at);
}

/* Every start lists its limits, one line each. */
std::string without_limit_lines(const std::string& text) {
    std::istringstream in(text);
    std::string line, out;
    size_t dropped = 0;
    while (std::getline(in, line)) {
        if (line.starts_with("limit ")) ++dropped;
        else out += line + '\n';
    }
    assert(dropped > 0);
    return out;
}

void session_engine_plan(Fixture& t) {
    namespace ss = bc::serving::session;
    const fs::path configs = fs::path(BC_CONFIGS_DIR);
    const auto model = t.root / "session-model.rad";
    bc::test::write_rad(model, 0, 0, 128, 128, {}, 0, 0, false, {}, 0);
    const fs::path home = t.root / "session-build" / "radiance_home";
    fs::create_directories(home);
    const int port = select_free_port();
    const fs::path run = t.root / "session-run";
    fs::create_directories(run);
    ss::EnginePlanInputs in;
    in.work_root = t.work_root();
    in.options.sys_root = t.root;
    in.options.configs = {configs};
    in.options.model_root = t.root / "model-root";
    in.options.decisions = {{"engine.model", model.string()}, {"engine.radiance_home", home.string()}, {"engine.port", port},
                       {"layout.name", "qwen27b-tp3-long-q8"}, {"memory.host_pool_mib", 1024}};
    in.self = t.root / "bc-serve-test";
    fs::create_symlink(BC_SERVE_EXE, in.self);
    in.engine_binary = BC_FAKE_ENGINE;
    const Json session_facts = bc::serving::detect(t.root);
    const auto session_resolved = tresolve(in.options, session_facts);
    for (const Json& bdf : session_resolved.values.at("layout").at("engine_cards")) {
        const fs::path gtt = t.root / "sys/bus/pci/devices" / bdf.get<std::string>() / "mem_info_gtt_used";
        fs::create_directories(gtt.parent_path());
        std::ofstream(gtt) << "0\n";
    }
    { // Private native admission inspects exact bytes before measurement; the v2 build refuses the v3 path.
        ss::EnginePlanInputs gated = in;
        const fs::path native_root = t.root / "native-admission-root";
        fs::create_directories(native_root);
        const fs::path native_yaml = native_root / "fleet.yaml";
        const std::string native_yaml_bytes = "# caf\xc3\xa9\r\ncards: [0]\r\nmodels:\r\n  tiny: {model: " +
                                               Json(model.string()).dump() + "}\r\n";
        std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
        Json expected_kernels = Json::array();
        const std::string kernel_text = session_resolved.values.at("engine").at("kernels").get<std::string>();
        for (size_t begin = 0; begin < kernel_text.size();) {
            const size_t end = kernel_text.find(',', begin);
            expected_kernels.push_back(kernel_text.substr(begin, end == std::string::npos
                                                                    ? std::string::npos
                                                                    : end - begin));
            if (end == std::string::npos) break;
            begin = end + 1;
        }
        assert(expected_kernels.at(0) == "libexchange_gfx11");
        assert(expected_kernels.at(1) == "libexchange");
        std::reverse(expected_kernels.begin() + 2, expected_kernels.end());  // Keep both exchange providers first.
        const int native_port = select_free_port();
        const Json execution_settings = {
            {"max_batched_tokens", 384}, {"checkpoint_interval", 1536}, {"kv_dtype", "i8"},
            {"ngram_placement", session_resolved.values.at("engine").at("ngram_placement")},
            {"speculative_tokens", 2}, {"rope_scaling", "yarn:4"}, {"prefix_resume", "exact"},
            {"prefill_interleave", 1}, {"kv_cache_method", "copy-all"}};   // the inspector's one optional setting
        ss::Env native_overrides = {
            {"TEST_NATIVE_INSPECT_TP", "3"},
            {"TEST_NATIVE_INSPECT_TP_WIRE", "exact"},
            {"TEST_NATIVE_INSPECT_XBIGCHERRY",
             Json{{"schema", 1}, {"description", "qwen27b-tp3-long-q8 fixture"},
                  {"ranks", Json::array({{{"arch", "gfx1100"}, {"count", 2}}, {{"arch", "gfx1201"}, {"count", 1}}})},
                  {"memory", {{"host-pool-mib", 0}, {"host-kv-mib", 0}}}}   // a dense model: the engine sizes its own
                 .dump()},
            {"TEST_NATIVE_INSPECT_RANK_DEVICES", session_resolved.values.at("layout").at("engine_cards").dump()},
            {"TEST_NATIVE_INSPECT_CARDS", "[0,1,2]"},
            {"TEST_NATIVE_INSPECT_MODEL", model.string()},
            {"TEST_NATIVE_INSPECT_EXPECT_YAML", native_yaml_bytes},
            {"TEST_NATIVE_INSPECT_PORT", std::to_string(native_port)},
            {"TEST_NATIVE_INSPECT_SETTINGS", execution_settings.dump()},
            {"TEST_NATIVE_INSPECT_MAX_CONTEXT",
             std::to_string(session_resolved.values.at("service").at("max_context").get<int>())},
            {"TEST_NATIVE_INSPECT_MAX_SEQUENCES",
             std::to_string(session_resolved.values.at("service").at("max_sessions").get<int>())},
            {"TEST_NATIVE_INSPECT_KERNELS", expected_kernels.dump()}};
        {   // The inventory reader gets the same rank order from a named layout without a second settings source.
            const auto build = t.root / "explain-build";
            fs::create_directories(build / "bin");
            fs::create_directories(build / "radiance_home/bin");
            fs::copy_file(BC_FAKE_ENGINE, build / "bin/radiance");
            fs::create_symlink(fs::absolute(serve_test_executable), build / "radiance_home/bin/bc-serve");
            fs::copy_file(native_yaml, native_root / "qwen27b-tp3-long-q8.yaml");
            const auto result = run_bc_serve({"explain", "qwen27b-tp3-long-q8", "--json", "--configs", native_root.string(),
                                              "--model-root", native_root.string(), "--sys-root", t.root.string(),
                                              "--engine-binary", (build / "bin/radiance").string()}, native_overrides);
            if (result.exit_code != 0) throw std::runtime_error("named explain failed: " + result.output);
            const auto decoded = Json::parse(result.output);
            assert(decoded.at("expert_placement").empty());
            const auto manifest = decoded.at("manifest");
            assert(manifest.at("values").at("layout").at("engine_cards") == session_resolved.values.at("layout").at("engine_cards"));
            assert(manifest.at("values").at("engine").at("model") == model.string());
            assert(manifest.at("facts").at("gpus") == session_facts.at("gpus"));
            assert(manifest.at("process_helpers").empty());
        }
        gated.native_admission = ss::NativeAdmissionRequest{native_yaml, native_root, std::move(native_overrides)};
        gated.named_config = "qwen27b-tp3-long-q8";
        // The installed runtime home comes from the build and stays out of the plan key.
        // Offline preflight (`bc-serve explain CONFIG --native-config YAML`): the planner's inspection and reconcile,
        // stopped before any writer, power admission, engine or helper child. One pass and one refusal per rule.
        if (bc::serving::v2::kContractVersion == 3) {
            int preflight_runs = 0;
            const auto preflight = [&](auto&& tweak, bool trace = false) -> std::string {
                ss::EnginePlanInputs pre = gated;
                pre.native_preflight = true;
                pre.step_phase_trace = trace;
                tweak(pre.native_admission->runtime_overrides);
                const fs::path pre_run = run / ("native-preflight-" + std::to_string(++preflight_runs));
                fs::create_directories(pre_run);
                std::vector<ss::ChildKind> kinds;
                ss::Hooks hooks;
                hooks.wait = [](std::chrono::milliseconds) { return true; };
                hooks.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
                    kinds.push_back(kind);
                };
                std::string refusal;
                try {
                    const ss::EngineStart plan = ss::plan_engine_only(pre, pre_run, hooks);
                    assert(plan.native_preflight_receipt.at("protocol") == "bigcherry.native-fleet-inspect/v4");
                    assert(plan.argv.empty() && plan.helpers.empty());   // nothing was prepared to start
                } catch (const ss::PlanFailed& error) {
                    refusal = error.what();
                } catch (const std::runtime_error& error) {
                    // resolve() checks provider presence and order before the planner wraps failures.
                    refusal = error.what();
                    if (refusal.find("native config admission: kernel list lacks topology plugin libexchange") != 0 &&
                        refusal.find("native config admission: libexchange") != 0)
                        throw;
                }
                for (const ss::ChildKind kind : kinds)
                    assert(kind == ss::ChildKind::native_config_inspector);   // never a writer, helper or engine
                return refusal;
            };
            const auto refused_for = [&](const std::string& why, auto&& tweak) {
                const std::string refusal = preflight(tweak);
                if (refusal.find(why) == std::string::npos)
                    throw std::runtime_error("preflight: expected a refusal naming '" + why + "', got '" + refusal + "'");
            };
            if (const std::string pass = preflight([](ss::Env&) {}); !pass.empty())
                throw std::runtime_error("preflight: a matching YAML was refused: " + pass);
            // No server.kernels: the list comes from archs.yaml engine-plugins, so the start is not refused.
            if (const std::string pass = preflight([](ss::Env& env) { env["TEST_NATIVE_INSPECT_KERNELS"] = "[]"; });
                !pass.empty())
                throw std::runtime_error("preflight: a YAML without server.kernels was refused: " + pass);
            for (size_t i : {0u, 1u}) {
                const auto exchange = expected_kernels.at(i).get<std::string>();
                Json list = expected_kernels;
                list.erase(i);
                refused_for("kernel list lacks topology plugin " + exchange, [&](ss::Env& env) {
                    env["TEST_NATIVE_INSPECT_KERNELS"] = list.dump();
                });
                list.push_back(exchange);
                refused_for(exchange + " must precede", [&](ss::Env& env) {
                    env["TEST_NATIVE_INSPECT_KERNELS"] = list.dump();
                });
            }
            // Trace is a property of the matched binary, not an authored config or runtime flag.
            for (const std::string capability : {"false", "missing", "true", "1"}) {
                const auto failure = preflight([&](ss::Env& env) {
                    env["TEST_NATIVE_INSPECT_PHASE_TRACE"] = capability;
                }, true);
                if (capability == "true") assert(failure.empty());
                else if (capability == "1") assert(failure.find("invalid step_phase_trace") != std::string::npos);
                else assert(failure.find("requires the radiance-diag source") != std::string::npos);
            }
            // The tuning options the YAML states are the resolver's tuning values; ill-typed ones are refused.
            {
                ss::EnginePlanInputs pre = gated;
                pre.native_preflight = true;
                pre.native_admission->runtime_overrides["TEST_NATIVE_INSPECT_TUNING"] =
                    Json{{"tp_ownership", "kv=1,1,2;ffn=5632,5632,6144;lk=5,5,6;lv=15,15,18"},
                         {"expert_split", "128,128"},
                         {"p2p", "off"}, {"pipelined_prefill_min_rows", 256},
                         {"busy_prefill_chunk", "512"},
                         {"state_cache_dtype", "f32"}, {"tp_wire_min_kb", 128}}
                        .dump();
                const fs::path tuned_run = run / "native-preflight-tuning";
                fs::create_directories(tuned_run);
                const ss::EngineStart tuned = ss::plan_engine_only(pre, tuned_run, ss::Hooks{});
                const Json& tuning = tuned.native_preflight_values.at("tuning");
                assert(tuning.at("tp_ownership") == "kv=1,1,2;ffn=5632,5632,6144;lk=5,5,6;lv=15,15,18");
                assert(tuning.at("expert_split") == "128,128");
                assert(tuning.at("p2p") == "off");
                assert(tuning.at("pipelined_prefill_min_rows") == 256 && !tuning.contains("prefill_governor"));
                assert(tuning.at("busy_prefill_chunk") == "512");
                assert(tuning.at("state_cache_dtype") == "f32" && tuning.at("tp_wire_min_kb") == 128);
            }
            {   // The BigCherry-owned section: one pass with every table, then one refusal per rule.
                const auto section = [](Json section) {
                    return [section](ss::Env& e) { e["TEST_NATIVE_INSPECT_XBIGCHERRY"] = section.dump(); };
                };
                const Json ranks = Json::array({{{"arch", "gfx1100"}, {"count", 2}}, {{"arch", "gfx1201"}, {"count", 1}}});
                const Json full = {{"schema", 1}, {"description", "d"}, {"ranks", ranks},
                                   {"service", {{"objective", "balanced"}}},
                                   {"memory", {{"host-pool-mib", 0}}},
                                   {"handoff", {{"heat", "@layouts/heat/x"}, {"moe-down-tile", true}}},
                                   {"helper", {{"combine", true}}}, {"kernels", {{"attn-native", true}}}};
                if (const std::string pass = preflight(section(full)); !pass.empty())
                    throw std::runtime_error("preflight: a full x-bigcherry section was refused: " + pass);
                const auto with = [&](const char* key, Json value) { Json j = full; j[key] = value; return j; };
                refused_for("x-bigcherry.ranks name 2 ranks, but the YAML's tp is 3",
                            section({{"schema", 1}, {"description", "d"},
                                     {"ranks", Json::array({{{"arch", "gfx1100"}, {"count", 2}}})}}));
                refused_for("x-bigcherry.bogus is not a key", section(with("bogus", 1)));
                refused_for("x-bigcherry.helper.combine must be true or false", section(with("helper", {{"combine", "yes"}})));
                refused_for("x-bigcherry.helper.nope is not a key", section(with("helper", {{"nope", true}})));
                // Keys that never reached the manifest are refused, not dropped.
                for (const char* gone : {"cpu", "cpu-set-auto", "queue-warm", "index"})
                    refused_for(std::string("x-bigcherry.helper.") + gone + " is not a key",
                                section(with("helper", {{gone, true}})));
                refused_for("x-bigcherry.kernels.dec11 is not a key", section(with("kernels", {{"dec11", true}})));
                refused_for("x-bigcherry.kernels.gemv is not a key", section(with("kernels", {{"gemv", true}})));
                refused_for("x-bigcherry.schema is 2", section(with("schema", 2)));
                refused_for("x-bigcherry.description is required", section({{"schema", 1}, {"ranks", ranks}}));
                refused_for("x-bigcherry.helpers[0].placement must be head or tail",
                            section(with("helpers", Json::array({{{"arch", "a"}, {"count", 1}, {"placement", "mid"}}}))));
                refused_for("x-bigcherry.memory.host-pool-mib must be an integer",
                            section(with("memory", {{"host-pool-mib", "0"}})));
                refused_for("x-bigcherry.variant-of needs differs",
                            section(with("variant-of", "other")));
                refused_for("is required: a serving config file carries an x-bigcherry section", section(nullptr));
            }
            refused_for("ill-typed tuning tp_ownership", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_TUNING"] = Json{{"tp_ownership", 5}}.dump(); });
            refused_for("ill-typed tuning expert_split", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_TUNING"] = Json{{"expert_split", ""}}.dump(); });
            refused_for("ill-typed tuning pipelined_prefill_min_rows", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_TUNING"] = Json{{"pipelined_prefill_min_rows", "256"}}.dump(); });
            // Strict JSON safe-integer bound is also INT64_MAX / 1024, the native wire-byte limit.
            refused_for("report failed strict protocol", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_TUNING"] = Json{{"tp_wire_min_kb", INT64_MAX}}.dump(); });
            for (const auto& share : {"0.25", "1.0", "0.12345678901234568"}) {
                const std::string pass = preflight([&](ss::Env& e) {
                    e["TEST_NATIVE_INSPECT_SETTINGS"] = Json{{"prefill_interleave", nullptr}}.dump();
                    e["TEST_NATIVE_INSPECT_SCHEDULER"] = Json{{"interleave_authored", true},
                        {"interleave_steps", -1}, {"interleave_share", share}}.dump();
                });
                if (!pass.empty()) throw std::runtime_error("preflight: valid automatic interleave refused: " + pass);
            }
            refused_for("invalid scheduler preempt_wait_authored", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_SCHEDULER"] = Json{{"preempt_wait_authored", "on"}}.dump(); });
            refused_for("invalid scheduler interleave", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_SCHEDULER"] = Json{{"interleave_steps", -1}, {"interleave_share", "5.0"}}.dump(); });
            refused_for("inconsistent scheduler interleave", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_SCHEDULER"] = Json{{"interleave_steps", 2}}.dump(); });
            // No max-model-len is admitted: the engine's measuring start decides the length (RSC42).
            if (const std::string pass = preflight([](ss::Env& e) { e["TEST_NATIVE_INSPECT_MAX_CONTEXT"] = "0"; });
                !pass.empty())
                throw std::runtime_error("preflight: an omitted context length was refused: " + pass);
            // Radiance's measured auto n-gram placement is admitted as an intent (the engine decides, the owner seals it).
            if (const std::string pass = preflight([](ss::Env& e) {
                    e["TEST_NATIVE_INSPECT_SETTINGS"] = Json{{"ngram_placement", "auto"}}.dump(); });
                !pass.empty())
                throw std::runtime_error("preflight: an auto ngram placement was refused: " + pass);
            refused_for("set num-speculative-tokens", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_SETTINGS"] = Json{{"speculative_tokens", -1}}.dump(); });
            refused_for("set rope-scaling", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_SETTINGS"] = Json{{"rope_scaling", ""}}.dump(); });
            refused_for("YAML model differs", [](ss::Env& e) { e["TEST_NATIVE_INSPECT_MODEL"] = "/elsewhere/other.rad"; });
            // (tp against the selected ranks cannot differ: the resolver's ranks are the YAML's x-bigcherry.ranks, and
            // their count against the YAML's tp is the refusal tested above.)
            refused_for("card ordinals differ", [](ss::Env& e) { e["TEST_NATIVE_INSPECT_CARDS"] = "[2,1,0]"; });
            refused_for("rank-device order differs", [](ss::Env& e) {
                e["TEST_NATIVE_INSPECT_RANK_DEVICES"] = Json::array({"0000:09:00.0", "0000:09:01.0", "0000:09:02.0"}).dump(); });
            refused_for("loopback listener", [](ss::Env& e) { e["TEST_NATIVE_INSPECT_HOST"] = "0.0.0.0"; });
            refused_for("runtime home differs", [](ss::Env& e) { e["TEST_NATIVE_INSPECT_REPORTED_HOME"] = "/another/home"; });
        }
        const fs::path gated_run = run / "native-admission";
        fs::create_directories(gated_run);
        // The measured manifest is stored for the next start of this config, from any run dir, in the work root.
        // One index, named by the reuse key.
        const auto stored_index = [&] {
            std::vector<fs::path> found;
            const fs::path store = t.work_root() / "cache" / "named-configs";
            if (fs::is_directory(store))
                for (const auto& item : fs::directory_iterator(store))
                    if (item.is_regular_file() && item.path().extension() == ".json") found.push_back(item.path());
            return found.size() == 1 ? found.front() : fs::path{};
        };
        fs::path cache_tripwire;
        int writer_calls = 0;
        bool power_admitted = false;
        int power_admit_calls = 0;
        std::string admitted_measurement_manifest_sha256;
        std::vector<std::string> inspector_roles;
        std::vector<pid_t> reaped;
        ss::Hooks admission_hooks;
        admission_hooks.wait = [](std::chrono::milliseconds) { return true; };
        admission_hooks.started = [&](ss::ChildKind kind, const std::string& role, pid_t,
                                      const fs::path&) {
            assert(kind == ss::ChildKind::native_config_inspector ||
                   kind == ss::ChildKind::measuring_engine);
            inspector_roles.push_back(role);
        };
        admission_hooks.ended = [&](pid_t pid) {
            if (reaped.empty()) {
                std::error_code remove_error;
                fs::remove(native_yaml, remove_error);
                if (remove_error) throw std::runtime_error("cannot remove authored YAML after inspection");
            }
            reaped.push_back(pid);
        };
        admission_hooks.admit_power = [&](const fs::path& manifest_path, const bc::serving::v2::Manifest&, bc::serving::v2::PlanUse) {
            power_admitted = true;
            ++power_admit_calls;
            std::ifstream manifest_file(manifest_path, std::ios::binary);
            if (!manifest_file) throw std::runtime_error("cannot read pinned native measuring manifest in test hook");
            const std::string manifest_bytes((std::istreambuf_iterator<char>(manifest_file)),
                                             std::istreambuf_iterator<char>());
            admitted_measurement_manifest_sha256 = bc::serving::sha256_hex(manifest_bytes);
            return bc::serving::v2::Status{};
        };
        bool admitted_expected_path = false;
        std::string native_gate_error;
        try {
            const auto plan = ss::plan_engine_only(gated, gated_run, admission_hooks);
            admitted_expected_path = plan.native_launch && plan.pinned_manifest && plan.helpers.empty() &&
                plan.execution_manifest() != plan.manifest;
        } catch (const ss::PlanFailed& error) {
            native_gate_error = error.what();
        }
        const fs::path attempts = gated_run / "measurement-attempts";
        std::vector<fs::path> attempt_dirs;
        if (fs::is_directory(attempts))
            for (const auto& attempt : fs::directory_iterator(attempts))
                if (attempt.is_directory()) attempt_dirs.push_back(attempt.path());
        bool owner_receipt_verified = false;
        bool measured_artifact_verified = false;
        fs::path original_manifest;
        if (attempt_dirs.size() == 1 && !admitted_measurement_manifest_sha256.empty()) {
            const fs::path attempt = attempt_dirs.front();
            std::vector<fs::path> cache_entries;
            const fs::path owner_cache = attempt / "plan-cache";
            if (fs::is_directory(owner_cache))
                for (const auto& entry : fs::directory_iterator(owner_cache))
                    if (entry.is_regular_file() && entry.path().extension() == ".json")
                        cache_entries.push_back(entry.path());
            if (cache_entries.size() == 1) {
                std::ifstream cache_file(cache_entries.front(), std::ios::binary);
                Json cache_record;
                cache_file >> cache_record;
                const Json& owner = cache_record.at("owner");
                const Json& rank_demand = cache_record.at("rank_demand");
                owner_receipt_verified = owner.at("attempt_id") == attempt.filename().string() &&
                    owner.at("measuring_manifest_sha256") == admitted_measurement_manifest_sha256 &&
                    cache_record.at("resident").at("engine_mib") ==
                        std::max<int64_t>(1, (rank_demand.at("resident_other_bytes").get<int64_t>() +
                                               ((int64_t{1} << 20) - 1)) / (int64_t{1} << 20));
                const fs::path measured_path = gated_run / ("manifest-native-" + attempt.filename().string() + ".json");
                std::ifstream measured_file(measured_path, std::ios::binary);
                if (owner_receipt_verified && measured_file) {
                    const std::string measured_bytes((std::istreambuf_iterator<char>(measured_file)),
                                                     std::istreambuf_iterator<char>());
                    const auto parsed = bc::serving::v2::read_manifest(
                        measured_bytes, "native v3 session measurement test", bc::serving::v2::PlanUse::serving);
                    if (parsed.ok()) {
                        const auto& spec = parsed.value().spec;
                        const auto native = bc::serving::v2::native_config_view(parsed.value());
                        const auto& engine = spec.processes.engine;
                        measured_artifact_verified = native && native->yaml_utf8 == native_yaml_bytes &&
                            engine.server.port == native_port &&
                            engine.runtime.kernels == expected_kernels.get<std::vector<std::string>>() &&
                            engine.scheduler.max_num_batched_tokens == 384 &&
                            engine.scheduler.checkpoint_interval == 1536 &&
                            engine.execution.kv_cache_dtype == bc::serving::v2::KvCacheDtype::kI8 &&
                            engine.execution.num_speculative_tokens == 2 &&
                            engine.execution.rope_scaling == "yarn:4" &&
                            engine.execution.prefix_resume == bc::serving::v2::PrefixResume::kExact &&
                            engine.tuning && engine.tuning->prefill_interleave == 1 &&
                            spec.intent.model == model.string() && spec.processes.engine.device.gpus ==
                                session_resolved.values.at("layout").at("engine_cards").get<std::vector<std::string>>() &&
                            spec.plan.engine_memory &&
                            bc::serving::v2::encode(spec.plan.engine_memory->expected) == cache_record.at("plan") &&
                            spec.plan.engine_memory->model_identity == bc::serving::container_identity(model) &&
                            spec.plan.resource_inputs &&
                            spec.plan.resource_inputs->resident_other_bytes ==
                                rank_demand.at("resident_other_bytes").get<int64_t>();
                        if (measured_artifact_verified) original_manifest = measured_path;
                    }
                }
            }
        }
        cache_tripwire = stored_index();
        if (!(admitted_expected_path && writer_calls == 0 && power_admitted && inspector_roles.size() == 3 &&
              inspector_roles[0] == "native config inspector" &&   // the device-free parse that resolves the config
              inspector_roles[1] == "native config inspector" &&   // the admission inspect with the selected cards
              inspector_roles[2] == "native v3 measuring engine" &&   // the manifests are written in the owner, not by children
              reaped.size() == 3 && owner_receipt_verified &&
              measured_artifact_verified && !fs::exists(native_yaml) && fs::exists(cache_tripwire)))
            throw std::runtime_error("native v3 session did not complete one owner-tracked measurement and measured "
                                     "writer with a sealed serving handoff: " +
                                     native_gate_error);

        write(t.root / "proc/self/limits",
              "Limit                     Soft Limit           Hard Limit          Units\n"
              "Max locked memory         unlimited            unlimited           bytes\n");
        const auto attestation_path = original_manifest.string() + ".replay-index.json";
        const auto original_index = ss::read_stored_index(attestation_path);
        assert(original_index.native_measurement &&
               original_index.manifest_filename == original_manifest.filename().string());
        ss::EnginePlanInputs replay = gated;
        replay.stored_manifest = original_manifest;
        replay.options.model_root.clear();
        ss::Hooks stored_hooks;
        stored_hooks.wait = [](std::chrono::milliseconds) { return true; };
        unsigned replay_inspections = 0;
        unsigned replay_admissions = 0;
        stored_hooks.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
            assert(kind == ss::ChildKind::native_config_inspector);
            ++replay_inspections;
        };
        stored_hooks.admit_power = [&](const fs::path&, const bc::serving::v2::Manifest&, bc::serving::v2::PlanUse use) {
            assert(use == bc::serving::v2::PlanUse::serving && replay_inspections > replay_admissions);
            ++replay_admissions;
            return bc::serving::v2::Status{};
        };
        const auto refuse_stored = [&](const ss::EnginePlanInputs& rejected, std::string_view why) {
            try {
                (void)ss::replay_stored_manifest(rejected, gated_run, stored_hooks);
            } catch (const std::exception& error) {
                if (std::string_view(error.what()).find(why) != std::string_view::npos) return;
                throw;
            }
            throw std::runtime_error("stored v3 replay unexpectedly admitted: " + std::string(why));
        };
        auto tampered = original_index;
        tampered.native_measurement->sha256 = std::string(64, '0');
        ss::write_stored_index(attestation_path, tampered);
        refuse_stored(replay, "owner measurement no longer matches");
        ss::write_stored_index(attestation_path, original_index);
        const auto replace_fixture_bytes = [&](const fs::path& path, const std::string& bytes) {
            const fs::path replacement = path.string() + ".fixture-replacement";
            write(replacement, bytes);
            fs::rename(replacement, path);
        };
        const auto change_bytes_and_refuse = [&](const fs::path& path, std::string_view why) {
            std::ifstream original(path, std::ios::binary);
            const std::string bytes((std::istreambuf_iterator<char>(original)), std::istreambuf_iterator<char>());
            assert(!bytes.empty());
            replace_fixture_bytes(path, bytes + '\n');
            assert(ss::complete_file_identity(path) != ss::complete_file_identity_bytes(bytes));
            refuse_stored(replay, why);
            replace_fixture_bytes(path, bytes);
        };
        change_bytes_and_refuse(original_manifest, "no longer binds the original manifest bytes");
        change_bytes_and_refuse(original_manifest.string() + ".s8-evidence.json", "producer evidence was tampered");
        auto changed_build = replay;
        changed_build.engine_binary = t.root / "changed-native-engine";
        fs::copy_file(BC_FAKE_ENGINE, changed_build.engine_binary);
        std::ofstream(changed_build.engine_binary, std::ios::binary | std::ios::app) << '\n';
        {   // a rebuilt engine replays the same stored bytes: no build identity is compared
            const auto replayed = ss::replay_stored_manifest(changed_build, gated_run, stored_hooks);
            assert(replayed.stored_sha256 == bc::serving::file_sha256(original_manifest) && replay_admissions == 1);
            replay_admissions = 0;
        }
        auto wrong_root = replay;
        wrong_root.native_admission->resolution_root = t.root;
        refuse_stored(wrong_root, "requested resolution root differs");
        auto low_replay = replay;
        low_replay.replay_live_room = [](const auto&, const auto&) {
            return bc::serving::v2::P1LiveRoom{1, 1, 1};
        };
        refuse_stored(low_replay, "live MemAvailable/cgroup room");
        assert(replay_admissions == 0 && !fs::exists(native_yaml));
        replay_inspections = 0;

        std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
        std::ostringstream hit_err;
        std::streambuf* const err_before = std::cerr.rdbuf(hit_err.rdbuf());
        const auto hit = [&] {
            struct Restore { std::streambuf* b; ~Restore() { std::cerr.rdbuf(b); } } restore{err_before};
            return ss::plan_engine_only(gated, gated_run, stored_hooks);
        }();
        // The reuse is named once on stderr and recorded with the planning phase durations.
        const std::string hit_line = without_limit_lines(without_power_line(hit_err.str()));
        assert(hit_line.find("bc-serve: stored plan reused") == 0 &&
               std::count(hit_line.begin(), hit_line.end(), '\n') == 1);
        assert(hit.plan_reuse.at("outcome") == "hit" && hit.phase_ms.contains("yaml_inspect") &&
               hit.phase_ms.contains("runtime_identity") && hit.phase_ms.contains("store_lookup") &&
               hit.phase_ms.contains("replay"));
        const fs::path stored_copy = fs::path(ss::read_stored_index(cache_tripwire).directory) /
                                     original_manifest.filename();
        assert(cache_tripwire.parent_path() == stored_copy.parent_path().parent_path() &&
               stored_copy.parent_path().filename().string().starts_with(ss::read_stored_index(cache_tripwire).key + "."));
        assert(hit.manifest == stored_copy && hit.summary.at("replay") == true &&
               hit.stored_sha256 == bc::serving::file_sha256(original_manifest));
        assert(replay_inspections == 2 && replay_admissions == 1);   // the device-free config parse and the admission inspect
        fs::remove(native_yaml);

        // A later start of the same config in ANOTHER run directory reuses the stored measurement: no writer,
        // no measuring engine, the admission inspect only.
        replay_inspections = 0;
        replay_admissions = 0;
        const fs::path later_run = run / "native-later-start";
        fs::create_directories(later_run);
        std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
        // The run directory that measured is gone (a launcher deletes it): the store's own copy is what is reused.
        fs::rename(gated_run, gated_run.string() + ".gone");
        const auto later = ss::plan_engine_only(gated, later_run, stored_hooks);
        fs::rename(gated_run.string() + ".gone", gated_run);
        assert(later.manifest == stored_copy && later.summary.at("replay") == true &&
               later.summary.at("plan_measurement_attempt") == original_index.native_measurement->attempt_id);
        assert(replay_inspections == 2 && replay_admissions == 1 && !fs::exists(later_run / "measurement-attempts"));
        fs::remove(native_yaml);

        // A start from ANOTHER runtime home still reuses the stored measurement: no replay is attempted (the stored
        // bytes name the old home) and no measuring engine runs; it is sealed again with this start's paths, the old
        // build's identity is kept as provenance, and the new manifest replaces the stored one.
        const fs::path rebuilt_run = run / "native-rebuilt-start";
        fs::create_directories(rebuilt_run);
        std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
        auto rebuilt = gated;
        // The installed layout of a newer release: <root>/releases/<tag>/radiance_home.
        const fs::path rebuilt_home = t.root / "installed-root/releases/bc-radiance-2020.0.0/radiance_home";
        fs::create_directories(rebuilt_home);
        rebuilt.options.decisions.emplace_back("engine.radiance_home", rebuilt_home.string());
        rebuilt.engine_binary = t.root / "rebuilt-native-engine";
        fs::copy_file(BC_FAKE_ENGINE, rebuilt.engine_binary);
        std::ofstream(rebuilt.engine_binary, std::ios::binary | std::ios::app) << '\n';
        const size_t roles_before = inspector_roles.size();
        const auto carried = ss::plan_engine_only(rebuilt, rebuilt_run, admission_hooks);
        const std::vector<std::string> carried_roles(inspector_roles.begin() + static_cast<long>(roles_before),
                                                     inspector_roles.end());
        assert(!carried.summary.contains("replay") && carried.manifest.parent_path() == rebuilt_run);
        assert(carried.plan_reuse.at("outcome") == "carried" && carried.phase_ms.contains("measure"));
        assert(std::find(carried_roles.begin(), carried_roles.end(), "native v3 measuring engine") ==
                   carried_roles.end() &&
               carried_roles.size() == 2);   // the two inspectors only: the plan is sealed again in the owner
        assert(carried.summary.at("plan_carried_from").at("attempt") == original_index.native_measurement->attempt_id &&
               carried.summary.at("plan_carried_from").at("engine_identity") !=
                   bc::serving::engine_identity(rebuilt.engine_binary, home));
        assert(ss::lookup_stored_manifest(cache_tripwire, ss::read_stored_index(cache_tripwire).key).manifest ==
               fs::path(ss::read_stored_index(cache_tripwire).directory) / carried.manifest.filename());
        fs::remove(native_yaml);

        // A release change preserves the lookup key. Recreate an old helper field in an
        // otherwise current hit, keeping the index and S8 evidence consistent with it.
        const auto old_helper_plan = [&] {
            auto entry = ss::read_stored_index(cache_tripwire);
            const fs::path path = fs::path(entry.directory) / entry.manifest_filename;
            Json old = Json::parse(read_text(path));
            // This engine-only fixture has no helper_common. Use the retired diagnostic
            // so migration must remove its now-empty optional ancestors as well.
            old["spec"]["experiment"]["diagnostics"]["gemv"]["probe_mode"] = 1;
            std::string digest, why;
            assert(bc::serving::manifest_content_digest(old, &digest, &why));
            old["metadata"]["content_digest"] = digest;
            fs::permissions(path, fs::perms::owner_write, fs::perm_options::add);
            std::ofstream(path) << old.dump(2) << '\n';
            const fs::path evidence = path.string() + ".s8-evidence.json";
            Json s8 = Json::parse(read_text(evidence));
            s8["manifest_digest"] = digest;
            fs::permissions(evidence, fs::perms::owner_write, fs::perm_options::add);
            std::ofstream(evidence) << s8.dump(2) << '\n';
            assert(Json::parse(read_text(path)) == old && Json::parse(read_text(evidence)) == s8);
            entry.digest = ss::complete_file_identity(path);
            entry.s8_digest = ss::complete_file_identity_bytes(read_text(evidence));
            ss::write_stored_index(cache_tripwire, entry);
            const fs::path index = path.string() + ".replay-index.json";
            auto beside = ss::read_stored_index(index);
            beside.digest = entry.digest;
            beside.s8_digest = entry.s8_digest;
            ss::write_stored_index(index, beside);
            assert(ss::lookup_stored_manifest(cache_tripwire, entry.key).manifest == path);
        };

        // A stored measurement the new inputs cannot use measures afresh: here the stored plan's rank record is
        // removed, so nothing can be carried.
        // An unconverted helper field must also fall back to measuring without stopping.
        for (bool old_helper : {false, true}) {
            const auto entry = ss::read_stored_index(cache_tripwire);
            const fs::path attempt_cache = fs::path(entry.directory) / "measurement-attempts" /
                                           entry.native_measurement->attempt_id / "plan-cache";
            if (old_helper) old_helper_plan();
            else for (const auto& file : fs::directory_iterator(attempt_cache)) fs::remove(file.path());
            const fs::path unusable_run = run / (old_helper ? "native-old-helper" : "native-unusable-store");
            fs::create_directories(unusable_run);
            std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
            const size_t before = inspector_roles.size();
            std::ostringstream miss_err;
            std::streambuf* const miss_before = std::cerr.rdbuf(miss_err.rdbuf());
            const auto measured_again = [&] {
                struct Restore { std::streambuf* b; ~Restore() { std::cerr.rdbuf(b); } } restore{miss_before};
                return ss::plan_engine_only(rebuilt, unusable_run, admission_hooks);
            }();
            // A miss that measures again says why, in one line.
            const std::string miss_line = without_limit_lines(without_power_line(miss_err.str()));
            assert(measured_again.plan_reuse.at("outcome") == "carried_plan_unusable" &&
                   miss_line.find("bc-serve: no stored plan reused (stored plan unusable: ") == 0 &&
                   std::count(miss_line.begin(), miss_line.end(), '\n') == 1);
            assert(!measured_again.summary.contains("plan_carried_from") &&
                   std::find(inspector_roles.begin() + static_cast<long>(before), inspector_roles.end(),
                             "native v3 measuring engine") != inspector_roles.end());
            fs::remove(native_yaml);
        }

        // The same release installed in a SECOND prefix, the first prefix since removed. That is decided up front
        // from the runtime home: no replay is attempted (it would refuse for the paths the stored manifest embeds), the one reuse line names
        // the carry, no measuring engine runs, and the stored measurement is sealed again under this prefix.
        {
            old_helper_plan();
            const auto converted = bc::serving::records_migrate({cache_tripwire.parent_path()}, true);
            assert(converted.size() == 1 && converted.front().converted == 1 && converted.front().failed.empty());
            const auto entry_before = ss::read_stored_index(cache_tripwire);
            const fs::path first_prefix = rebuilt_home.parent_path().parent_path().parent_path();
            fs::remove_all(first_prefix);
            const fs::path second_home = t.root / "installed-root-second/releases/bc-radiance-2020.0.0/radiance_home";
            fs::create_directories(second_home);
            auto second = rebuilt;
            second.options.decisions.emplace_back("engine.radiance_home", second_home.string());
            const fs::path second_run = run / "native-second-prefix";
            fs::create_directories(second_run);
            std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
            const unsigned replays_before = replay_inspections;
            const size_t before = inspector_roles.size();
            std::ostringstream carry_err;
            std::streambuf* const carry_before = std::cerr.rdbuf(carry_err.rdbuf());
            const auto second_start = [&] {
                struct Restore { std::streambuf* b; ~Restore() { std::cerr.rdbuf(b); } } restore{carry_before};
                return ss::plan_engine_only(second, second_run, admission_hooks);
            }();
            const std::string carry_line = without_limit_lines(without_power_line(carry_err.str()));
            assert(carry_line.find("bc-serve: stored plan carried") == 0 && carry_line.find("not replayable") == std::string::npos &&
                   carry_line.find("measuring") == std::string::npos &&
                   std::count(carry_line.begin(), carry_line.end(), '\n') == 1);
            assert(second_start.plan_reuse.at("outcome") == "carried" && replay_inspections == replays_before &&
                   !second_start.summary.contains("replay") && second_start.manifest.parent_path() == second_run);
            assert(std::find(inspector_roles.begin() + static_cast<long>(before), inspector_roles.end(),
                             "native v3 measuring engine") == inspector_roles.end());
            assert(second_start.summary.at("plan_carried_from").at("attempt") ==
                   entry_before.native_measurement->attempt_id);
            assert(ss::lookup_stored_manifest(cache_tripwire, ss::read_stored_index(cache_tripwire).key).manifest ==
                   fs::path(ss::read_stored_index(cache_tripwire).directory) / second_start.manifest.filename());
            fs::remove(native_yaml);

            // A comment in the YAML: same key, so no measuring engine; the stored bytes are not replayed either.
            // `warned` runs when the fallback warning is printed: before the same call goes on to measure.
            struct Said : std::stringbuf {
                bc::serving::callback::Guarded<void()> warned;
                std::streamsize xsputn(const char* text, std::streamsize n) override {
                    if (warned && std::string_view(text, static_cast<size_t>(n)).find(
                                      "WARNING the stored measurement was refused") != std::string_view::npos)
                        warned.require("test.warned");
                    return std::stringbuf::xsputn(text, n);
                }
            };
            bc::serving::callback::Guarded<void()> on_warning;
            const auto commented = [&](const ss::Hooks& hooks, const std::string& name, std::string& said,
                                       const bc::serving::callback::Guarded<void(ss::EnginePlanInputs&)>& tweak = {}) {
                const fs::path dir = run / name;
                fs::create_directories(dir);
                const std::string bytes = native_yaml_bytes + "\r\n# " + name + "\r\n";
                std::ofstream(native_yaml, std::ios::binary) << bytes;
                auto edited = second;
                edited.native_admission->runtime_overrides["TEST_NATIVE_INSPECT_EXPECT_YAML"] = bytes;
                if (tweak) tweak.require("test.tweak", edited);
                Said err;
                err.warned = on_warning;
                std::streambuf* const before_err = std::cerr.rdbuf(&err);
                const auto started = [&] {
                    struct Restore { std::streambuf* b; ~Restore() { std::cerr.rdbuf(b); } } restore{before_err};
                    return ss::plan_engine_only(edited, dir, hooks);
                }();
                said = err.str();
                fs::remove(native_yaml);
                return started;
            };
            std::string said;
            const size_t before_comment = inspector_roles.size();
            const auto tweaked = commented(admission_hooks, "native-comment", said);
            assert(tweaked.plan_reuse.at("outcome") == "carried" && tweaked.manifest.parent_path() == run / "native-comment");
            assert(said.find("changed since it was stored") != std::string::npos);
            assert(std::find(inspector_roles.begin() + static_cast<long>(before_comment), inspector_roles.end(),
                             "native v3 measuring engine") == inspector_roles.end());

            // A renamed config and another power profile are the same measurement: no measuring engine runs.
            const auto carried_without_measuring = [&](const std::string& name,
                                                       const bc::serving::callback::Guarded<void(ss::EnginePlanInputs&)>& change) {
                const size_t before = inspector_roles.size();
                const auto started = commented(admission_hooks, name, said, change);
                assert(started.plan_reuse.at("outcome") == "carried" && started.manifest.parent_path() == run / name);
                assert(std::find(inspector_roles.begin() + static_cast<long>(before), inspector_roles.end(),
                                 "native v3 measuring engine") == inspector_roles.end());
            };
            carried_without_measuring("native-renamed", [](ss::EnginePlanInputs& renamed) {
                renamed.named_config = "qwen27b-tp3-q8-renamed";
                renamed.options.decisions.emplace_back("layout.name", "qwen27b-tp3-q8-renamed");
            });
            carried_without_measuring("native-power", [](ss::EnginePlanInputs& powered) {
                auto& env = powered.native_admission->runtime_overrides;
                Json described = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
                described["power"] = {{"profile", "efficient"}};
                env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = described.dump();
                env["TEST_NATIVE_INSPECT_POWER_PROFILES"] =
                    Json{{"schema", 1},
                         {"profiles", {{"stock", {{"default_mode", "observe"}}},
                                       {"efficient", {{"default_mode", "observe"}}}}}}.dump();
            });

            // records-rekey: a plan stored under the old path-and-mtime identity is converted once, and the start after the
            // model is then moved reuses the measurement.
            {
                const auto rekey = [&](bool dry_run) {
                    ss::EnginePlanInputs pre = gated;
                    pre.native_preflight = true;
                    pre.rekey_dry_run = dry_run;
                    std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
                    const fs::path dir = run / "native-rekey";
                    fs::create_directories(dir);
                    ss::EngineStart plan = ss::plan_engine_only(pre, dir, admission_hooks);
                    fs::remove(native_yaml);
                    return plan;
                };
                const auto first = rekey(true);
                assert(first.rekey_outcome == "already new" && first.rekey_old_key != first.rekey_new_key);
                const fs::path new_index = ss::named_store_index(gated.work_root, first.rekey_new_key);
                const fs::path old_index = ss::named_store_index(gated.work_root, first.rekey_old_key);
                const std::string content = bc::serving::container_identity(model);
                const std::string stat_id = ss::stat_model_identity_before_rekey(model);
                // Put the entry back the way an earlier release stored it.
                assert(ss::rekey_stored_measurement(new_index, old_index, first.rekey_old_key, stat_id,
                                                    bc::serving::sha256_hex('"' + stat_id + '"'), false) ==
                       ss::RekeyOutcome::rekeyed);
                assert(rekey(true).rekey_outcome == "would re-key" && fs::exists(old_index) && !fs::exists(new_index));
                assert(rekey(false).rekey_outcome == "re-keyed" && !fs::exists(old_index));
                assert(ss::read_stored_index(new_index).model_digest == content);
                assert(rekey(false).rekey_outcome == "already new");

                const fs::path moved = t.root / "moved-models" / "session-model.rad";
                fs::create_directories(moved.parent_path());
                fs::rename(model, moved);
                const auto moved_yaml = [&](std::string text) {
                    for (size_t at = text.find(model.string()); at != std::string::npos;
                         at = text.find(model.string(), at + moved.string().size()))
                        text.replace(at, model.string().size(), moved.string());
                    return text;
                };
                const size_t before_move = inspector_roles.size();
                const auto after_move = commented(admission_hooks, "native-moved", said, [&](ss::EnginePlanInputs& changed) {
                    const std::string bytes = moved_yaml(native_yaml_bytes);
                    std::ofstream(native_yaml, std::ios::binary) << bytes;
                    auto& env = changed.native_admission->runtime_overrides;
                    env["TEST_NATIVE_INSPECT_EXPECT_YAML"] = bytes;
                    env["TEST_NATIVE_INSPECT_MODEL"] = moved.string();
                    changed.options.decisions.emplace_back("engine.model", moved.string());
                });
                assert(after_move.plan_reuse.at("outcome") == "carried" &&
                       said.find("bc-serve: stored plan carried") != std::string::npos);
                assert(after_move.summary.contains("plan_carried_from"));
                assert(std::find(inspector_roles.begin() + static_cast<long>(before_move), inspector_roles.end(),
                                 "native v3 measuring engine") == inspector_roles.end());
                fs::rename(moved, model);
            }

            // Another configured host pool is another measurement: the stored pool is never applied over it.
            {
                int measured_for_pool = 0;
                ss::Hooks watching = admission_hooks;
                watching.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
                    measured_for_pool += kind == ss::ChildKind::measuring_engine;
                };
                const auto repooled = commented(watching, "native-pool", said, [](ss::EnginePlanInputs& changed) {
                    changed.options.decisions.emplace_back("memory.host_pool_mib", 2048);
                });
                assert(measured_for_pool >= 1 && repooled.plan_reuse.at("outcome") == "absent" &&
                       !repooled.summary.contains("plan_carried_from"));
            }

            // A store that cannot be written warns and does not fail a start that measured.
            {
                const fs::path blocked = t.root / "work-store-blocked";
                fs::create_directories(blocked / "cache");
                std::ofstream(blocked / "cache" / "named-configs") << "not a directory\n";
                const auto unstored = commented(admission_hooks, "native-unstored", said,
                                                [&](ss::EnginePlanInputs& changed) { changed.work_root = blocked; });
                assert(said.find("WARNING the measurement could not be stored") != std::string::npos);
                assert(unstored.pinned_manifest && !unstored.argv.empty() && unstored.reused_store.empty());
            }

            // A carried measurement the writer refuses (too little room for it now) is measured in the SAME call, with
            // power admitted once. The room returns when the measuring engine starts.
            const fs::path meminfo_now = t.root / "proc/meminfo";
            std::ifstream room_file(meminfo_now);
            const std::string full_room((std::istreambuf_iterator<char>(room_file)), std::istreambuf_iterator<char>());
            std::string no_room = full_room;
            const size_t at = no_room.find("MemAvailable:");
            no_room.replace(at, no_room.find('\n', at) - at, "MemAvailable: 1024 kB");
            ss::Hooks refusing = admission_hooks;
            int measured = 0;
            refusing.started = [&](ss::ChildKind kind, const std::string&, pid_t, const fs::path&) {
                measured += kind == ss::ChildKind::measuring_engine;
            };
            // Room that stays short fails the start and leaves the stored entry as it was.
            {
                const std::string kept = ss::read_stored_index(cache_tripwire).directory;
                write(meminfo_now, no_room);
                bool refused_start = false;
                try {
                    (void)commented(admission_hooks, "native-no-room", said);
                } catch (const ss::PlanFailed&) {
                    refused_start = true;
                }
                write(meminfo_now, full_room);
                fs::remove(native_yaml);
                assert(refused_start && ss::read_stored_index(cache_tripwire).directory == kept &&
                       fs::is_directory(kept));
            }
            on_warning = [&] { write(meminfo_now, full_room); };
            write(meminfo_now, no_room);
            const int admissions_before = power_admit_calls;
            const auto recovered = commented(refusing, "native-refused-carry", said);
            write(meminfo_now, full_room);
            assert(measured == 1 && power_admit_calls == admissions_before + 1);
            assert(said.find("WARNING the stored measurement was refused") != std::string::npos);
            assert(recovered.plan_reuse.at("outcome") == "carried_plan_unusable" &&
                   !recovered.summary.contains("plan_carried_from") && recovered.reused_store.empty());
        }

        std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
        const fs::path owner_run = run / "native-serving-owner";
        fs::create_directories(owner_run);
        ss::EnginePlanInputs fresh = gated;
        fresh.work_root = t.root / "work-owner-measures";   // no stored measurement here: this owner measures
        fresh.native_admission->runtime_overrides["TEST_NATIVE_EXPECT_FROZEN"] = "before";
        assert(::setenv("TEST_NATIVE_FROZEN", "before", 1) == 0);
        ss::Session owner;
        owner.run_dir = owner_run;
        owner.timing.health_timeout = std::chrono::seconds(6);
        owner.timing.health_interval = std::chrono::milliseconds(30);
        owner.timing.stop_grace = std::chrono::seconds(1);
        owner.timing.poll = std::chrono::milliseconds(20);
        owner.plan = [&](const fs::path& dir, const ss::Hooks& hooks) {
            return fresh.stored_manifest.empty() ? ss::plan_engine_only(fresh, dir, hooks)
                                                : ss::replay_stored_manifest(fresh, dir, hooks);
        };
        bool serving_power_verified = false;
        bool cleared_children = false;
        owner.power_hook.begin_manifest = [&](const fs::path& path, const bc::serving::v2::Manifest&, bc::serving::v2::PlanUse use) {
            assert(use == (fresh.stored_manifest.empty() ? bc::serving::v2::PlanUse::measuring
                                                        : bc::serving::v2::PlanUse::serving));
            assert(bc::serving::v2::load_manifest(path, use));
            fs::remove(native_yaml);
            return bc::serving::v2::Status{};
        };
        owner.power_hook.verify_serving = [&](const fs::path& path) {
            const auto parsed = bc::serving::v2::load_manifest(path, bc::serving::v2::PlanUse::serving);
            assert(parsed && parsed.value().spec.plan.engine_memory);
            serving_power_verified = true;
            return bc::serving::v2::Status{};
        };
        owner.power_hook.verified_exit = [&] { cleared_children = true; };
        owner.power_hook.restore = [&] {
            assert(cleared_children);
            return bc::serving::v2::Status{};
        };
        owner.before_gpu_start = [&](const ss::EngineStart& plan) {
            assert(serving_power_verified && plan.execution_manifest() != plan.manifest);
            replace_fixture_bytes(plan.manifest, "{}\n");
            assert(::setenv("TEST_NATIVE_FROZEN", "changed-after-admission", 1) == 0);
            return bc::serving::v2::Status{};
        };
        bool serving_handoff_seen = false;
        owner.runtime_guard = [&](const ss::EngineStart&, const fs::path& log) {
            std::ifstream file(log);
            const std::string contents((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
            serving_handoff_seen = contents.find("native v3 serving snapshot, root and environment verified") !=
                                   std::string::npos;
            return bc::serving::v2::Status{};
        };
        const auto run_owner = [&] {
            auto stop_owner = std::async(std::launch::async, [&] {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(12);
                while (std::chrono::steady_clock::now() < deadline) {
                    const auto record = ss::read_record(owner.run_dir).value_or(Json::object());
                    const std::string state = record.value("state", std::string());
                    if (state == "failed" || state == "stopped") return false;
                    if (state == "running") {
                        const auto reply = ss::control(owner.run_dir, "stop", std::chrono::seconds(3));
                        return reply && reply->value("ok", false);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
                (void)ss::control(owner.run_dir, "stop", std::chrono::seconds(3));
                return false;
            });
            const int owner_result = ss::serve(owner);
            const bool owner_stopped = stop_owner.get();
            assert(::unsetenv("TEST_NATIVE_FROZEN") == 0);
            const auto completed = ss::read_record(owner.run_dir).value_or(Json::object());
            if (!(owner_result == 0 && owner_stopped && serving_handoff_seen && cleared_children &&
                  completed.value("state", std::string()) == "stopped" && ss::alive_recorded(completed).empty()))
                throw std::runtime_error("native v3 session did not complete sealed serving and verified stop: " +
                                         completed.dump());
            return completed;
        };
        (void)run_owner();
        assert(!fs::exists(native_yaml));
        owner.run_dir = run / "native-stored-owner";
        fs::create_directories(owner.run_dir);
        fresh.stored_manifest = original_manifest;
        assert(::setenv("TEST_NATIVE_FROZEN", "before", 1) == 0);
        serving_power_verified = cleared_children = serving_handoff_seen = false;
        const auto replay_record = run_owner();
        if (replay_record.at("selection").value("replay", false) != true ||
            replay_record.at("selection").at("plan_measurement_attempt") != original_index.native_measurement->attempt_id ||
            replay_record.at("processes").size() != 3)   // the two inspectors (config parse, admission) and the engine
            throw std::runtime_error("native v3 stored replay record: " + replay_record.at("processes").dump() + replay_record.at("selection").dump());
        assert(replay_record.at("selection").at("replay") == true &&
               replay_record.at("selection").at("plan_measurement_attempt") == original_index.native_measurement->attempt_id &&
               replay_record.at("processes").size() == 3);

        std::ofstream(native_yaml, std::ios::binary) << native_yaml_bytes;
        const fs::path low_room_run = run / "native-low-room";
        fs::create_directories(low_room_run);
        const fs::path meminfo = t.root / "proc/meminfo";
        std::ifstream prior_room_file(meminfo);
        const std::string prior_room((std::istreambuf_iterator<char>(prior_room_file)), std::istreambuf_iterator<char>());
        ss::Hooks low_room = admission_hooks;
        pid_t measuring_child = -1;
        int measured_children = 0;
        low_room.started = [&](ss::ChildKind kind, const std::string&, pid_t pid, const fs::path&) {
            if (kind == ss::ChildKind::measuring_engine) {
                measuring_child = pid;
                ++measured_children;
            }
        };
        const auto& memory = session_resolved.values.at("memory");
        const int64_t ranks = session_resolved.values.at("engine").at("tp").get<int64_t>();
        const int64_t room_mib = memory.at("host_pool_mib").get<int64_t>() * ranks +
            memory.at("host_kv_mib").get<int64_t>() + memory.at("host_reserve_mib").get<int64_t>();
        std::string reduced_room = prior_room;
        const size_t available = reduced_room.find("MemAvailable:");
        assert(available != std::string::npos);
        reduced_room.replace(available, reduced_room.find('\n', available) - available,
                             "MemAvailable: " + std::to_string(room_mib * 1024) + " kB");
        low_room.ended = [&](pid_t pid) {
            if (pid == measuring_child)
                write(meminfo, reduced_room);
        };
        std::string low_room_error;
        try {
            auto measuring = gated;
            measuring.work_root = t.root / "work-low-room";   // nothing stored: measure, so the room check can fire
            (void)ss::plan_engine_only(measuring, low_room_run, low_room);
        } catch (const ss::PlanFailed& error) {
            low_room_error = error.what();
        }
        write(meminfo, prior_room);
        const auto measured_attempts = low_room_run / "measurement-attempts";
        const auto attempt = fs::is_directory(measured_attempts) ? fs::directory_iterator(measured_attempts)
                                                                : fs::directory_iterator{};
        if (measured_children != 1 ||
            low_room_error.find("native v3 measured writer refused") == std::string::npos ||
            low_room_error.find("host memory plan refused") == std::string::npos ||
            low_room_error.find("MemAvailable (" + std::to_string(room_mib) + " MiB)") == std::string::npos ||
            low_room_error.find("checkpoint floor") == std::string::npos ||
            attempt == fs::directory_iterator{} ||
            fs::exists(low_room_run / ("manifest-native-" + attempt->path().filename().string() + ".json")))
            throw std::runtime_error("native v3 post-measure admission did not refuse live host room: " + low_room_error);

        const fs::path home_alias = t.root / "native-runtime-home-link";
        const fs::path replacement_home = t.root / "native-runtime-home-identical";
        fs::create_directories(replacement_home);
        fs::create_directory_symlink(home, home_alias);
        const fs::path drift_yaml = native_root / "fleet-runtime-drift.yaml";
        std::ofstream(drift_yaml, std::ios::binary) << native_yaml_bytes;
        ss::EnginePlanInputs home_drift = gated;
        home_drift.options.decisions.emplace_back("engine.radiance_home", home_alias.string());
        home_drift.work_root = t.root / "native-runtime-drift-work";
        fs::create_directories(home_drift.work_root);
        home_drift.native_admission = ss::NativeAdmissionRequest{
            drift_yaml, native_root, gated.native_admission->runtime_overrides};
        const fs::path drift_run = t.root / "native-runtime-drift-run";
        fs::create_directories(drift_run);
        ss::Hooks drift_hooks;
        std::map<pid_t, std::string> drift_roles;
        std::vector<std::string> drift_role_order;
        drift_hooks.wait = [](std::chrono::milliseconds) { return true; };
        drift_hooks.started = [&](ss::ChildKind, const std::string& role, pid_t pid, const fs::path&) {
            drift_roles.emplace(pid, role);
            drift_role_order.push_back(role);
        };
        int drift_inspections = 0;
        drift_hooks.ended = [&](pid_t pid) {
            // The first inspector is the device-free config parse; the drift lands after the admission inspect.
            if (drift_roles.at(pid) == "native config inspector" && ++drift_inspections == 2) {
                fs::remove(drift_yaml);
                fs::remove(home_alias);
                fs::create_directory_symlink(replacement_home, home_alias);
            }
        };
        bool drift_power_admitted = false;
        drift_hooks.admit_power = [&](const fs::path&, const bc::serving::v2::Manifest&, bc::serving::v2::PlanUse) {
            drift_power_admitted = true;
            return bc::serving::v2::Status{};
        };
        bool runtime_home_drift_refused = false;
        std::string runtime_home_drift_error;
        try {
            (void)ss::plan_engine_only(home_drift, drift_run, drift_hooks);
        } catch (const ss::PlanFailed& error) {
            runtime_home_drift_error = error.what();
            runtime_home_drift_refused =
                std::string_view(error.what()).find("runtime home changed during measurement") != std::string_view::npos;
        }
        std::vector<fs::path> drift_attempt_dirs;
        const fs::path drift_attempts = drift_run / "measurement-attempts";
        if (fs::is_directory(drift_attempts))
            for (const auto& attempt : fs::directory_iterator(drift_attempts))
                if (attempt.is_directory()) drift_attempt_dirs.push_back(attempt.path());
        if (!(runtime_home_drift_refused && drift_power_admitted && drift_role_order.size() == 3 &&
              drift_role_order[0] == "native config inspector" &&
              drift_role_order[1] == "native config inspector" &&
              drift_role_order[2] == "native v3 measuring engine" && drift_attempt_dirs.size() == 1 &&
              !fs::exists(drift_attempt_dirs.front() / "plan-cache") &&
              !fs::exists(drift_run / ("manifest-native-" + drift_attempt_dirs.front().filename().string() + ".json"))))
            throw std::runtime_error("native v3 session did not refuse runtime-home symlink retarget before owner-cache "
                                     "publication: " + runtime_home_drift_error);

        ss::EnginePlanInputs reserved_override = gated;
        reserved_override.native_admission->runtime_overrides["CUDA_VISIBLE_DEVICES"] = "0";
        const int power_calls_before_invalid_override = power_admit_calls;
        bool selector_refused = false;
        try {
            (void)ss::plan_engine_only(reserved_override, gated_run, admission_hooks);
        } catch (const ss::PlanFailed& error) {
            selector_refused = std::string_view(error.what()).find("runtime override cannot select CUDA_VISIBLE_DEVICES") !=
                               std::string_view::npos;
        }
        assert(selector_refused && power_admit_calls == power_calls_before_invalid_override);
        reserved_override.native_admission->runtime_overrides.erase("CUDA_VISIBLE_DEVICES");
        for (const char* key : {"RADIANCE_TUNE", "RADIANCE_KERNELS", "RADIANCE_OP_ORACLE", "RADIANCE_DUMP_BUF", "RADIANCE_LOG"}) {
            reserved_override.native_admission->runtime_overrides[key] = "unmanaged";
            bool refused = false;
            try { (void)ss::plan_engine_only(reserved_override, gated_run, admission_hooks); }
            catch (const ss::PlanFailed& error) {
                refused = std::string_view(error.what()).find(std::string("runtime override cannot select ") + key)
                          != std::string_view::npos;
            }
            assert(refused && power_admit_calls == power_calls_before_invalid_override);
            reserved_override.native_admission->runtime_overrides.erase(key);
        }
    }
}

// Real plan_engine_only + real session owner, with the fake KFD/proc tree,
// a child-gated CPU manifest writer and a fake engine. Both manifest cache
// branches must preserve writer -> durable power admission -> first GPU child.
// The injected writer response and power transaction never touch hardware.

// End-to-end CPU-only planner boundary: real resolver and bc-serve writer,
// fake engine/helper process boundary and BDF-specific sysfs fixtures.
void helper_vram_owner_graph(Fixture& t) {
    namespace ss = bc::serving::session;
    const fs::path configs = fs::path(BC_CONFIGS_DIR);
    const fs::path home = t.root / "session-build" / "radiance_home";
    const fs::path model = t.root / "helper-vram-model.rad";
    bc::test::write_rad(model, 4, 16, 128, 128, {});
    const int port = select_free_port();
    ss::EnginePlanInputs in;
    in.work_root = t.work_root();
    in.options.sys_root = t.root;
    in.options.configs = {configs};
    in.options.model_root = t.root;
    in.options.decisions = {{"engine.model", model.string()}, {"engine.radiance_home", home.string()}, {"engine.port", port},
                       {"layout.name", "flashnext-2xtx"}, {"helper.combine_threads", 1},
                       {"handoff.heat", (t.root / "writer.hot-first").string()}, {"handoff.heat_form", "hot-first"},
                       {"handoff.histogram", (t.root / "vram-histogram").string()}};
    in.self = BC_SERVE_EXE;
    in.engine_binary = BC_FAKE_ENGINE;
    in.helper_binary = BC_FAKE_ENGINE;
    const fs::path heat = t.root / "writer.hot-first";
    std::vector<uint32_t> counts(128 * 16, 0);
    for (uint32_t l = 0; l < 4; ++l)
        for (uint32_t e = 0; e < 16; ++e)
            counts[l * 16 + e] = (e * 7 + l * 3) % 16 + 1;
    std::ofstream(heat, std::ios::binary).write(reinterpret_cast<const char*>(counts.data()),
        static_cast<std::streamsize>(counts.size() * sizeof(counts[0])));
    fs::create_directories(home / "helpers");
    fs::create_symlink(BC_FAKE_ENGINE, home / "helpers/r3_moe_worker");
    in.named_config = "flashnext-2xtx";
    in.options.decisions.insert(in.options.decisions.end(),
                          {{"memory.helper_budgets_mib", {1,1}}, {"memory.host_pool_mib", 2048}, {"memory.host_kv_mib", 0}});
    const auto selected = tresolve(in.options, bc::serving::detect(t.root));
    const auto& value = selected.values;
    const auto& engine = value.at("engine");
    const auto& service = value.at("service");
    Json kernels = Json::array();
    std::istringstream list(engine.at("kernels").get<std::string>());
    for (std::string kernel; std::getline(list, kernel, ',');)
        kernels.push_back(kernel);
    for (const auto& gpu : t.facts.at("gpus"))
        write(t.root / "sys/bus/pci/devices" / gpu.at("bdf").get<std::string>() / "mem_info_gtt_used", "0\n");
    const std::string yaml = "cards: [0]\nmodels:\n  tiny: {model: " + Json(model.string()).dump() + "}\n";
    const auto authored = t.file("native-helpers.yaml", yaml);
    in.native_admission = ss::NativeAdmissionRequest{authored, t.root, {
        {"TEST_NATIVE_INSPECT_EXPECT_YAML", yaml},
        {"TEST_NATIVE_INSPECT_MODEL", model.string()},
        {"TEST_NATIVE_INSPECT_RANK_DEVICES", value.at("layout").at("engine_cards").dump()},
        {"TEST_NATIVE_INSPECT_PORT", std::to_string(port)},
        {"TEST_NATIVE_INSPECT_MAX_CONTEXT", service.at("max_context").dump()},
        {"TEST_NATIVE_INSPECT_MAX_SEQUENCES", service.at("max_sessions").dump()},
        {"TEST_NATIVE_INSPECT_KERNELS", kernels.dump()},
        {"TEST_NATIVE_INSPECT_SETTINGS", Json({{"ngram_placement", engine.at("ngram_placement")}}).dump()},
        // flashnext-2xtx: the R9700 engine, both 7900 XTX as head helpers (as layouts/radiance/test/flashnext-2xtx.yaml)
        {"TEST_NATIVE_INSPECT_XBIGCHERRY",
         Json{{"schema", 1}, {"description", "flashnext-2xtx fixture"},
              {"ranks", Json::array({{{"arch", "gfx1201"}, {"count", 1}}})},
              {"helpers", Json::array({{{"arch", "gfx1100"}, {"count", "all"}, {"placement", "head"}}})}}.dump()},
    }};
    std::map<std::string, unsigned> samples;
    in.helper_vram.read_used = [&](const fs::path& path) {
        ++samples[path.parent_path().filename().string()];
        return uint64_t{128} << 20;
    };
    ss::Session owner;
    owner.run_dir = t.root / "native-helper-owner";
    fs::create_directories(owner.run_dir);
    owner.timing.health_timeout = owner.timing.helper_timeout = std::chrono::seconds(6);
    owner.timing.health_interval = owner.timing.helper_interval = std::chrono::milliseconds(30);
    owner.timing.stop_grace = std::chrono::seconds(1);
    owner.timing.poll = std::chrono::milliseconds(20);
    owner.plan = [&](const fs::path& dir, const ss::Hooks& hooks) {
        return in.stored_manifest.empty() ? ss::plan_engine_only(in, dir, hooks)
                                          : ss::replay_stored_manifest(in, dir, hooks);
    };
    std::vector<bc::serving::v2::PlanUse> admissions;
    owner.power_hook.begin_manifest = [&](const fs::path& manifest, const bc::serving::v2::Manifest&, bc::serving::v2::PlanUse use) {
        assert(bc::serving::v2::load_manifest(manifest, use));
        admissions.push_back(use);
        if (use == bc::serving::v2::PlanUse::measuring)
            fs::remove(authored);
        return bc::serving::v2::Status{};
    };
    owner.power_hook.verify_serving = [](const fs::path& manifest) {
        const auto measured = bc::serving::v2::load_manifest(manifest, bc::serving::v2::PlanUse::serving);
        assert(measured && measured.value().spec.plan.resource_inputs &&
               measured.value().spec.plan.resource_inputs->helper_footprints.size() == 2);
        return bc::serving::v2::Status{};
    };
    owner.power_hook.verified_exit = [] {};
    owner.power_hook.restore = [] { return bc::serving::v2::Status{}; };
    const auto serve_and_stop = [&](const std::vector<std::string>& expected_roles) {
        auto stop = std::async(std::launch::async, [&] {
            // A slow but healthy measured writer must not be stopped by a test deadline.
            // Wait for the owner's durable running event; CTest owns the overall test timeout.
            for (;;) {
                const auto record = ss::read_record(owner.run_dir).value_or(Json::object());
                const auto state = record.value("state", std::string{});
                if (state == "failed" || state == "exit_unverified") return false;
                if (state == "running") {
                    const auto reply = ss::control(owner.run_dir, "stop", std::chrono::seconds(4));
                    return reply && reply->value("ok", false);
                }
                // This schedules a recheck; elapsed time never authorizes a stop.
                std::this_thread::sleep_for(owner.timing.poll);
            }
        });
        const int code = ss::serve(owner);
        const bool stopped = stop.get();
        const auto record = ss::read_record(owner.run_dir).value_or(Json::object());
        if (code != 0 || !stopped || record.value("state", std::string{}) != "stopped" ||
            !ss::alive_recorded(record).empty())
            throw std::runtime_error("native helper owner did not serve and stop: " + record.dump());
        std::vector<std::string> roles;
        for (const auto& child : record.at("processes")) {
            assert(child.at("exited") == true);
            roles.push_back(child.at("role").get<std::string>());
        }
        if (roles != expected_roles)
            throw std::runtime_error("native helper owner started unexpected roles: " + record.dump());
        return record;
    };
    // The first inspector is the device-free config parse; the second is the admission inspect.
    const auto fresh = serve_and_stop({"native config inspector", "native config inspector",
        "helper0 measuring", "helper1 measuring", "native v3 measuring engine",
        "helper0 measuring", "helper1 measuring", "native v3 measuring engine", "helper0", "helper1", "engine"});
    assert(samples.size() == 2 && !fs::exists(authored));
    for (const auto& [bdf, count] : samples) {
        assert(count >= 4);
        assert(std::find(value.at("layout").at("engine_cards").begin(),
                         value.at("layout").at("engine_cards").end(), bdf) ==
               value.at("layout").at("engine_cards").end());
    }
    const auto measured_samples = samples;
    const auto stored = fs::path(fresh.at("manifest").get<std::string>());
    const auto attempt = fresh.at("selection").at("plan_measurement_attempt");
    const auto scheduler = fresh.at("selection").at("native_scheduler");
    assert(scheduler.at("parsed").is_object());
    size_t attempts = 0;
    for (const auto& dir : fs::directory_iterator(owner.run_dir / "measurement-attempts")) {
        ++attempts;
        assert(fs::is_regular_file(dir.path() / "plan.json"));
        if (dir.path().filename() != attempt.get<std::string>())
            assert(!fs::exists(owner.run_dir / ("manifest-native-" + dir.path().filename().string() + ".json")));
    }
    assert(attempts == 2);
    const auto final = bc::serving::v2::load_manifest(stored, bc::serving::v2::PlanUse::serving);
    assert(final && final.value().spec.resources.host.pool_mib == 1024 &&
           final.value().spec.native_config.yaml_utf8 == yaml);
    const std::vector<std::string> replay_roles{"native config inspector", "native config inspector", "helper0",
                                                "helper1", "engine"};
    const auto check_replay = [&](const Json& replayed) {
        assert(replayed.at("selection").at("replay") == true);
        assert(replayed.at("selection").at("native_scheduler") == scheduler);
        // a named start replays the store's own copy, an explicit replay the file it was given
        assert(fs::path(replayed.at("manifest").get<std::string>()).filename() == stored.filename());
        assert(replayed.at("handoff_shm") == fresh.at("handoff_shm"));
        assert(replayed.at("selection").at("plan_measurement_attempt") == attempt);
        assert(replayed.at("selection").at("manifest_digest") == fresh.at("selection").at("manifest_digest"));
        assert(samples == measured_samples);
    };
    write(authored, yaml);
    check_replay(serve_and_stop(replay_roles));
    fs::remove(authored);
    in.stored_manifest = stored;
    check_replay(serve_and_stop(replay_roles));
    using PlanUse = bc::serving::v2::PlanUse;
    assert(admissions == std::vector<PlanUse>({PlanUse::measuring, PlanUse::serving, PlanUse::serving}));

    const std::string segment = fresh.at("handoff_shm");
    const int occupied = ::shm_open(segment.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    assert(occupied >= 0);
    ::close(occupied);
    const int conflict = ss::serve(owner);
    const auto refused = ss::read_record(owner.run_dir).value_or(Json::object());
    const int still_occupied = ::shm_open(segment.c_str(), O_RDONLY | O_CLOEXEC, 0);
    if (still_occupied >= 0)
        ::close(still_occupied);
    const int cleaned = ::shm_unlink(segment.c_str());
    assert(conflict != 0 && still_occupied >= 0 && cleaned == 0);
    assert(admissions.size() == 3 && samples == measured_samples);
    assert(refused.at("errors").dump().find("still exists after an unverified stop") != std::string::npos);
    assert(refused.at("processes").size() == 2 &&   // the config parse and the admission inspect, then the refusal
           refused.at("processes").at(0).at("role") == "native config inspector" &&
           refused.at("processes").at(1).at("role") == "native config inspector" &&
           ss::alive_recorded(refused).empty());

    const auto meminfo = t.root / "proc/meminfo";
    std::ifstream prior(meminfo);
    const std::string prior_room((std::istreambuf_iterator<char>(prior)), std::istreambuf_iterator<char>());
    const auto reduced = std::regex_replace(prior_room, std::regex("MemAvailable:[^\n]+"),
                                           "MemAvailable: 1024 kB");
    assert(reduced != prior_room);
    owner.before_gpu_start = [&](const ss::EngineStart& plan) {
        assert(plan.summary.at("replay") == true && admissions.size() == 4);
        write(meminfo, reduced);
        return bc::serving::v2::Status{};
    };
    const int low_room = ss::serve(owner);
    write(meminfo, prior_room);
    const auto room_refused = ss::read_record(owner.run_dir).value_or(Json::object());
    assert(low_room != 0 && admissions.size() == 4 && samples == measured_samples);
    assert(room_refused.at("errors").dump().find("host bytes required=") != std::string::npos);
    assert(room_refused.at("processes").size() == 2 &&
           room_refused.at("processes").at(0).at("role") == "native config inspector" &&
           room_refused.at("processes").at(1).at("role") == "native config inspector" &&
           ss::alive_recorded(room_refused).empty());

    owner.before_gpu_start = {};
    const fs::path reference = t.root / "recorded-quality";
    fs::create_directory(reference);
    write(reference / "kld.json", "{}");
    owner.quality = ss::QualityScore{reference, t.root / "helper-quality.json"};
    const int scored = ss::serve(owner);
    const auto quality = ss::read_record(owner.run_dir).value_or(Json::object());
    check_replay(quality);
    const auto& engine_args = quality.at("processes").back().at("argv");
    const auto events = quality.at("events").dump();
    if (scored != 0 || quality.value("state", "") != "stopped" || !ss::alive_recorded(quality).empty() ||
        engine_args.size() != 5 || engine_args[1] != "--config" || engine_args[3] != "--bc-admission-fd" ||   // the run's files are in the admission
        !fs::is_regular_file(owner.quality->output) ||
        events.find("quality_completed") == std::string::npos || events.find("power_restored") == std::string::npos ||
        events.find("canary_passed") != std::string::npos || events.find("healthy") != std::string::npos)
        throw std::runtime_error("native helper finite score did not complete and clean up: " + quality.dump());
    assert(admissions.size() == 5 && fs::file_size(owner.quality->output.string() + ".rows") == 16);

    // Recording a reference is the same finite run with --kld-record DIR --kld-corpus FILE: no --kld-ref or --kld-out,
    // and it only succeeds when the engine wrote the reference's kld.json.
    {
        const fs::path recorded = t.root / "recorded-reference";
        fs::create_directory(recorded);
        const fs::path corpus = t.root / "record-corpus.jsonl";
        write(corpus, "{\"prompt\":\"a\"}\n");
        owner.quality = ss::QualityScore{recorded, {}, corpus};
        const int recorded_exit = ss::serve(owner);
        const auto record_run = ss::read_record(owner.run_dir).value_or(Json::object());
        const auto& record_args = record_run.at("processes").back().at("argv");
        const auto record_events = record_run.at("events").dump();
        if (recorded_exit != 0 || record_run.value("state", "") != "stopped" || !ss::alive_recorded(record_run).empty() ||
            record_args.size() != 5 || record_args[1] != "--config" || record_args[3] != "--bc-admission-fd" ||
            !fs::is_regular_file(recorded / "kld.json") ||
            record_events.find("quality_recorded") == std::string::npos ||
            record_events.find("power_restored") == std::string::npos)
            throw std::runtime_error("native finite reference recording did not complete and clean up: " + record_run.dump());
        // A reference directory that already holds one, or a missing corpus, is refused before any child starts.
        const int again = ss::serve(owner);
        assert(again != 0);
        owner.quality = ss::QualityScore{t.root / "no-such-reference", {}, corpus};
        assert(ss::serve(owner) != 0);
        fs::create_directory(t.root / "empty-reference");
        owner.quality = ss::QualityScore{t.root / "empty-reference", {}, t.root / "no-corpus.jsonl"};
        assert(ss::serve(owner) != 0);
        owner.quality = ss::QualityScore{reference, t.root / "helper-quality.json"};
    }

    // A finite run that times out still stops every helper and restores power.
    owner.quality->output = t.root / "helper-quality-timeout.json";
    owner.timing.quality_timeout = std::chrono::milliseconds(100);
    write(reference / "kld.json", R"({"fake_delay_ms":5000})");
    const int timed_out = ss::serve(owner);
    const auto timeout_record = ss::read_record(owner.run_dir).value_or(Json::object());
    if (timed_out == 0 || timeout_record.value("state", "") != "failed" ||
        !ss::alive_recorded(timeout_record).empty() ||
        timeout_record.at("errors").dump().find("KL scoring timed out") == std::string::npos ||
        timeout_record.at("events").dump().find("power_restored") == std::string::npos)
        throw std::runtime_error("native helper finite score timeout did not clean up: " + timeout_record.dump());

    // A forced placement schedule: measured afresh into a lab-profile manifest that carries it, the named store left
    // as it was, helper0's report read when the score ends, and the owner map written for the next schedule.
    const fs::path stored_before = stored;
    const auto stored_bytes_before = read_text(stored_before);
    const fs::path swaps = t.file("lab-swaps-run.json", R"({"placement":{"mode":"forced_churn","forced":{"repeat":2,
        "steps":[{"kind":"swap","a_layer":0,"a_expert":3,"b_layer":0,"b_expert":9},
                 {"kind":"auto_swap","a_layer":0,"a_expert":1}]}}})");
    in.stored_manifest.clear();   // an explicit replay input is production-only; the schedule needs a fresh plan
    in.lab_experiment = bc::serving::read_lab_placement_experiment(swaps);
    owner.timing.quality_timeout = std::chrono::minutes(1);
    // The owner waits this long for helper0's forced-placement report (and for a process to stop). A
    // loaded CI container can leave a freshly started helper unscheduled for a second.
    owner.timing.stop_grace = std::chrono::seconds(10);
    owner.quality->output = t.root / "helper-quality-forced.json";
    write(reference / "kld.json", "{}");
    write(authored, yaml);   // the measuring admission consumes the authored file
    const int forced = ss::serve(owner);
    const auto forced_record = ss::read_record(owner.run_dir).value_or(Json::object());
    const auto forced_events = forced_record.at("events").dump();
    if (forced != 0 || forced_record.value("state", "") != "stopped" || !ss::alive_recorded(forced_record).empty() ||
        forced_events.find("\"forced_placement\"") == std::string::npos ||
        forced_events.find("\"committed\":4") == std::string::npos ||
        forced_events.find("\"swaps\"") == std::string::npos ||
        forced_events.find("owner_map_written") == std::string::npos)
        throw std::runtime_error("forced placement score did not complete and report: " + forced_record.dump());
    const auto lab_manifest = bc::serving::v2::load_manifest(fs::path(forced_record.at("manifest").get<std::string>()),
                                                             bc::serving::v2::PlanUse::serving);
    if (!lab_manifest || lab_manifest.value().spec.intent.service.profile != bc::serving::v2::Profile::kLab ||
        !lab_manifest.value().spec.experiment || !lab_manifest.value().spec.experiment->placement ||
        !lab_manifest.value().spec.experiment->placement->forced ||
        lab_manifest.value().spec.experiment->placement->forced->steps.size() != 2 ||
        lab_manifest.value().spec.experiment->placement->forced->steps[0].kind != bc::serving::v2::ForcedKind::kSwap ||
        lab_manifest.value().spec.experiment->placement->forced->steps[1].kind != bc::serving::v2::ForcedKind::kAutoSwap ||
        lab_manifest.value().spec.experiment->placement->forced->repeat != 2)
        throw std::runtime_error("the forced schedule did not reach the manifest the engine ran");
    if (read_text(stored_before) != stored_bytes_before ||
        read_text(owner.run_dir / "lab-experiment.json").find("auto_swap") == std::string::npos)
        throw std::runtime_error("a lab experiment changed the stored plan, or its file was not kept");
    const Json owner_map = Json::parse(read_text(owner.run_dir / "owner-map.json"));
    if (owner_map.at("helpers").size() != 2 || owner_map.at("helpers").at(0).at("role") != "helper0" ||
        owner_map.at("helpers").at(0).at("experts").size() != owner_map.at("helpers").at(0).at("count") ||
        !owner_map.at("helpers").at(0).contains("arch") || !owner_map.at("helpers").at(1).contains("tier"))
        throw std::runtime_error("the owner map dump is incomplete: " + owner_map.dump());

    // Swaps that did not all commit fail the score, and the report names them.
    owner.quality->output = t.root / "helper-quality-forced-short.json";
    write(authored, yaml);
    ::setenv("TEST_FAKE_FORCED_COMMITTED", "3", 1);
    const int short_forced = ss::serve(owner);
    ::unsetenv("TEST_FAKE_FORCED_COMMITTED");
    const auto short_record = ss::read_record(owner.run_dir).value_or(Json::object());
    if (short_forced == 0 || short_record.value("state", "") != "failed" || !ss::alive_recorded(short_record).empty() ||
        short_record.at("errors").dump().find("forced placement incomplete: committed 3 of 4") == std::string::npos)
        throw std::runtime_error("an incomplete forced schedule did not fail the score: " + short_record.dump());

    // The engine runs the helpers itself (ENG29): the same report, from the engine's log.
    owner.quality->output = t.root / "helper-quality-forced-engine.json";
    write(authored, yaml);
    in.options.decisions.emplace_back("helper.run", "engine");
    const int engine_forced = ss::serve(owner);
    in.options.decisions.pop_back();
    const auto engine_record = ss::read_record(owner.run_dir).value_or(Json::object());
    if (engine_forced != 0 || engine_record.value("state", "") != "stopped" ||
        engine_record.at("events").dump().find("\"committed\":4") == std::string::npos)
        throw std::runtime_error("a forced schedule inside the engine did not complete and report: " + engine_record.dump());

    // The same schedule under `serve --lab-experiment`: checked when the stop is asked, while helper0 still runs.
    {
        const auto lab_stop = [&](const ss::Session& lab) {
            auto stopper = std::async(std::launch::async, [&] {
                for (;;) {
                    const auto record = ss::read_record(lab.run_dir).value_or(Json::object());
                    const auto state = record.value("state", std::string{});
                    if (state == "failed" || state == "stopped" || state == "exit_unverified") return false;
                    if (state == "running") {
                        const auto reply = ss::control(lab.run_dir, "stop", std::chrono::seconds(60));
                        return reply && reply->value("ok", false);
                    }
                    std::this_thread::sleep_for(lab.timing.poll);
                }
            });
            const int code = ss::serve(lab);
            return std::pair<int, bool>(code, stopper.get());
        };
        ss::Session lab = owner;
        lab.quality.reset();
        lab.lab_run = true;
        lab.run_dir = t.root / "lab-serve";
        fs::create_directories(lab.run_dir);
        write(authored, yaml);
        const auto [ok_code, ok_reply] = lab_stop(lab);
        const auto ok_record = ss::read_record(lab.run_dir).value_or(Json::object());
        const auto ok_events = ok_record.at("events").dump();
        const auto stop_at = ok_events.find("stop_requested");
        if (ok_code != 0 || !ok_reply || ok_record.value("state", "") != "stopped" ||
            !ss::alive_recorded(ok_record).empty() || ok_events.find("\"lab_run\"") == std::string::npos ||
            stop_at == std::string::npos || ok_events.find("\"forced_placement\"", stop_at) == std::string::npos ||
            ok_events.find("\"committed\":4") == std::string::npos)
            throw std::runtime_error("a complete lab serve did not stop clean with its report: " + ok_record.dump());
        const auto served_manifest = bc::serving::v2::load_manifest(
            fs::path(ok_record.at("manifest").get<std::string>()), bc::serving::v2::PlanUse::serving);
        if (!served_manifest || served_manifest.value().spec.intent.service.profile != bc::serving::v2::Profile::kLab ||
            !served_manifest.value().spec.experiment || !served_manifest.value().spec.experiment->placement ||
            !served_manifest.value().spec.experiment->placement->forced)
            throw std::runtime_error("a lab serve did not run a lab manifest carrying the schedule");
        if (read_text(stored_before) != stored_bytes_before)
            throw std::runtime_error("a lab serve changed the stored plan");

        // The lane trace under `serve --lab-experiment` (ENG05): a measured lab manifest carries it, nothing is stored,
        // and a stop is clean with no placement report to check.
        {
            const auto scheduled = in.lab_experiment;
            in.lab_experiment = bc::serving::read_lab_placement_experiment(
                t.file("lab-trace-run.json", R"({"diagnostics":{"lanes":{"trace_level":1}}})"));
            write(authored, yaml);
            ss::Session trace = lab;
            trace.run_dir = t.root / "lab-serve-trace";
            fs::create_directories(trace.run_dir);
            const auto [trace_code, trace_reply] = lab_stop(trace);
            const auto trace_record = ss::read_record(trace.run_dir).value_or(Json::object());
            const auto trace_events = trace_record.at("events").dump();
            if (trace_code != 0 || !trace_reply || trace_record.value("state", "") != "stopped" ||
                !ss::alive_recorded(trace_record).empty() || trace_events.find("\"trace_level\":1") == std::string::npos ||
                trace_events.find("\"forced_placement\"") != std::string::npos)
                throw std::runtime_error("a lab serve with the lane trace did not run and stop clean: " + trace_record.dump());
            const auto trace_manifest = bc::serving::v2::load_manifest(
                fs::path(trace_record.at("manifest").get<std::string>()), bc::serving::v2::PlanUse::serving);
            if (!trace_manifest || trace_manifest.value().spec.intent.service.profile != bc::serving::v2::Profile::kLab ||
                !trace_manifest.value().spec.experiment || !trace_manifest.value().spec.experiment->diagnostics ||
                !trace_manifest.value().spec.experiment->diagnostics->lanes ||
                trace_manifest.value().spec.experiment->diagnostics->lanes->trace_level.value_or(0) != 1 ||
                trace_manifest.value().spec.experiment->placement)
                throw std::runtime_error("a lab serve with the lane trace did not run a lab manifest carrying only the trace");
            if (read_text(stored_before) != stored_bytes_before)
                throw std::runtime_error("a traced lab serve changed the stored plan");
            in.lab_experiment = scheduled;
        }

        // One transaction short: the stop is answered as failed and the owner exits nonzero.
        write(authored, yaml);
        lab.timing.stop_grace = std::chrono::seconds(3);
        lab.run_dir = t.root / "lab-serve-short";   // its own record: the stopper must not read the finished one
        fs::create_directories(lab.run_dir);
        ::setenv("TEST_FAKE_FORCED_COMMITTED", "3", 1);
        const auto [short_code, short_reply] = lab_stop(lab);
        ::unsetenv("TEST_FAKE_FORCED_COMMITTED");
        const auto record = ss::read_record(lab.run_dir).value_or(Json::object());
        if (short_code == 0 || short_reply || record.value("state", "") != "failed" || !ss::alive_recorded(record).empty() ||
            record.at("errors").dump().find("serve: forced placement incomplete: committed 3 of 4") == std::string::npos)
            throw std::runtime_error("an incomplete lab serve did not fail at stop: " + record.dump());

        // A stop before the engine serves never looks like a completed lab run.
        ss::Session early = lab;
        early.run_dir = t.root / "lab-serve-early";
        early.plan = [&](const fs::path& dir, const ss::Hooks& hooks) {
            ss::Hooks observing = hooks;
            observing.started = [&](ss::ChildKind kind, const std::string& role, pid_t pid, const fs::path& log) {
                hooks.started.require("session.hooks.started", kind, role, pid, log);
                if (role == "native v3 measuring engine") ::raise(SIGTERM);
            };
            return ss::plan_engine_only(in, dir, observing);
        };
        write(authored, yaml);
        const int early_code = ss::serve(early);
        const auto early_record = ss::read_record(early.run_dir).value_or(Json::object());
        if (early_code == 0 || early_record.value("state", "") != "failed" || !ss::alive_recorded(early_record).empty() ||
            early_record.at("errors").dump().find("lab run stopped before it was serving") == std::string::npos)
            throw std::runtime_error("a lab serve stopped during measurement was not a failure: " + early_record.dump());

        // A plan that would apply power is refused before the power admission: a config selecting a capped profile, a
        // site naming every card's cap, and the operator's authorization.
        const auto power_before = in.power;
        const auto admission_before = in.native_admission;
        {
            auto& env = in.native_admission->runtime_overrides;
            Json x = Json::parse(env.at("TEST_NATIVE_INSPECT_XBIGCHERRY"));
            x["power"] = {{"profile", "capped"}};
            env["TEST_NATIVE_INSPECT_XBIGCHERRY"] = x.dump();
            Json devices = Json::object();
            for (const auto& gpu : t.facts.at("gpus"))
                devices[gpu.at("bdf").get<std::string>()] = {{"settings", {{"power_cap_w", 200}}}, {"evidence", "test"}};
            env["TEST_NATIVE_INSPECT_POWER_PROFILES"] = Json{{"schema", 1}, {"profiles",
                {{"stock", {{"default_mode", "observe"}}}, {"capped", {{"default_mode", "observe"}, {"rules", [] {
                    Json rules = Json::array();
                    for (const char* role : {"engine", "helper*"})
                        for (const char* arch : {"gfx1030", "gfx1100", "gfx1201"})
                            rules.push_back({{"role", role}, {"arch", arch}, {"evidence", "test"},
                                             {"settings", {{"power_cap_w", 200}}}});
                    return rules;
                }()}}}}}, {"devices", devices}}.dump();
        }
        in.power.apply = true;
        in.power.evidence.probe = [](const std::string& bdf) {
            bc::serving::v2::S10DeviceProbe probe;
            probe.bdf = bdf;
            probe.driver = "amdgpu";
            probe.controls["power_cap_w"] = {1000000, 400000000, true, true};
            return probe;
        };
        ss::Session powered = lab;
        powered.run_dir = t.root / "lab-serve-power";
        const size_t admitted_before = admissions.size();
        write(authored, yaml);
        powered.plan = [&](const fs::path& dir, const ss::Hooks& given) {
            ss::Hooks hooks = given;
            return ss::plan_engine_only(in, dir, hooks);
        };
        // Were the plan ever accepted, the owner would serve until stopped: lab_stop fails the check instead of hanging.
        const int powered_code = lab_stop(powered).first;
        in.power = power_before;
        in.native_admission = admission_before;
        const auto powered_record = ss::read_record(powered.run_dir).value_or(Json::object());
        if (powered_code == 0 || admissions.size() != admitted_before ||
            powered_record.at("errors").dump().find("a lab run takes a plan that applies nothing") == std::string::npos)
            throw std::runtime_error("a lab serve accepted a power-applying plan: " + powered_record.dump());
    }

    // Force a fresh measured plan and request an operator stop when the measuring engine starts. This is an event, not
    // a timing guess: the owner must stop/reap the measuring engine and helpers before acknowledging stop.
    in.stored_manifest.clear();
    in.lab_experiment.reset();
    in.work_root = t.root / "writer-stop-cache";
    write(authored, yaml);
    ss::Session stop_owner = owner;
    stop_owner.run_dir = t.root / "writer-stop";
    stop_owner.quality.reset();
    bool saw_measuring_engine = false;
    stop_owner.plan = [&](const fs::path& dir, const ss::Hooks& hooks) {
        ss::Hooks observing = hooks;
        observing.started = [&](ss::ChildKind kind, const std::string& role, pid_t pid, const fs::path& log) {
            hooks.started.require("session.hooks.started", kind, role, pid, log);
            if (role == "native v3 measuring engine") {
                saw_measuring_engine = true;
                ::raise(SIGTERM); // installed owner handler: legal operator stop during the measurement
            }
        };
        return ss::plan_engine_only(in, dir, observing);
    };
    const int interrupted = ss::serve(stop_owner);
    const auto interrupted_record = ss::read_record(stop_owner.run_dir).value_or(Json::object());
    const auto interrupted_events = interrupted_record.value("events", Json::array()).dump();
    if (!saw_measuring_engine || interrupted != 0 || interrupted_record.value("state", "") != "stopped" ||
        !interrupted_record.value("errors", Json::array()).empty() ||
        !ss::alive_recorded(interrupted_record).empty() ||
        interrupted_events.find("stop_requested") == std::string::npos ||
        interrupted_events.find("power_restored") == std::string::npos ||
        interrupted_events.find("segment_retired") == std::string::npos)
        throw std::runtime_error("native measuring-engine stop failed to clean up: " + interrupted_record.dump());
}


// RSC05: the resolver's card selection is by architecture in group order, engine and helpers never share a card, a
// missing card is refused naming its architecture, and the child visibility follows the selected order.
void card_selection(Fixture& t) {
    namespace ss = bc::serving::session;
    const auto bdfs_of = [](const Json& cards) { return cards.get<std::vector<std::string>>(); };
    const auto arch_of = [&](const std::string& bdf) {
        for (const auto& g : t.facts.at("gpus"))
            if (g.at("bdf") == bdf) return g.at("arch").get<std::string>();
        return std::string();
    };
    auto opts = t.standard("qwen27b-tp3-long-q8");
    bc::serving::fixture::use(opts, "qwen27b-tp3-long-q8");
    const auto forward = tresolve(opts, t.facts);
    const auto engine = bdfs_of(forward.values.at("layout").at("engine_cards"));
    assert(engine.size() == 3 && arch_of(engine[0]) == "gfx1100" && arch_of(engine[1]) == "gfx1100" &&
           arch_of(engine[2]) == "gfx1201" && engine[0] != engine[1]);
    // The rank groups reversed: the card of the other architecture is rank 0, the two boards of one architecture keep
    // their inventory order.
    auto reversed = opts;
    std::reverse(reversed.inspected->x.ranks.begin(), reversed.inspected->x.ranks.end());
    const auto back = bdfs_of(tresolve(reversed, t.facts).values.at("layout").at("engine_cards"));
    assert(back.size() == 3 && back[0] == engine[2] && back[1] == engine[0] && back[2] == engine[1]);
    const auto visible = ss::engine_visibility("/runtime", back, t.facts);
    std::string rocr;
    for (size_t i = 0; i < back.size(); ++i)
        for (const auto& g : t.facts.at("gpus"))
            if (g.at("bdf") == back[i]) rocr += (i ? "," : "") + std::to_string(g.at("hip_ordinal").get<int64_t>());
    assert(visible.at("ROCR_VISIBLE_DEVICES") == rocr && visible.at("HIP_VISIBLE_DEVICES") == "0,1,2");
    assert(visible.at("ROCR_VISIBLE_DEVICES") != ss::engine_visibility("/runtime", engine, t.facts).at("ROCR_VISIBLE_DEVICES"));
    // A card that is not in the inventory (it vanished after selection) is refused, naming it.
    Json without = t.facts;
    Json kept = Json::array();
    for (const auto& g : t.facts.at("gpus"))
        if (g.at("bdf") != engine[2]) kept.push_back(g);
    without["gpus"] = kept;
    try {
        (void)ss::engine_visibility("/runtime", engine, without);
        assert(false && "a vanished card was accepted");
    } catch (const bc::serving::session::PlanFailed& e) {
        assert(std::string(e.what()).find(engine[2]) != std::string::npos);
    }
    // An inventory without the gfx1201 card refuses the layout, naming the architecture and the counts.
    try {
        (void)tresolve(opts, without);
        assert(false && "a layout with a missing card resolved");
    } catch (const std::runtime_error& e) {
        assert(std::string(e.what()).find("layout: missing gfx1201 card(s): need 1, found 0") != std::string::npos);
    }
    // Engine and helpers are disjoint.
    auto helpers = t.standard();
    const auto with_helpers = tresolve(helpers, t.facts);
    const auto hel = with_helpers.values.at("layout");
    for (const auto& h : hel.value("helper_cards", Json::array()))
        for (const auto& e : hel.at("engine_cards")) assert(h != e);
}


// RSC22: the work root's file is created when missing, and an edit of a user's file only ever adds lines.
void power_profile_file_handling() {
    namespace fs = std::filesystem;
    namespace ss = bc::serving::session;
    char pattern[] = "/tmp/bc-power-file-XXXXXX";
    assert(::mkdtemp(pattern));
    const fs::path root = pattern, file = root / "work" / "power-profiles.yaml";
    const auto read = [](const fs::path& path) {
        std::ifstream in(path);
        return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    };
    // No work root: the new file's text, nothing written. Read-only (explain): the same, nothing created.
    const std::string fresh = ss::load_power_profiles({}, true);
    assert(fresh.find("  default: {extends: stock}\n") != std::string::npos);
    assert(ss::load_power_profiles(file, false) == fresh && !fs::exists(file));
    // A serving start creates it, once.
    assert(ss::load_power_profiles(file, true) == fresh && read(file) == fresh);
    assert(ss::load_power_profiles(file, true) == fresh && read(file) == fresh);
    // A comment-only file keeps its comments.
    { std::ofstream(file) << "# mine\n"; }
    assert(ss::load_power_profiles(file, true) == "# mine\n" + fresh && read(file) == "# mine\n" + fresh);

    // Content without `default`: two lines are added under profiles:, every other byte stays.
    const std::string own = "# keep me\nschema: 1\nprofiles:\n    quiet: {default_mode: observe}  # and me\n";
    const Json converted = {{"schema", 1}, {"profiles", {{"quiet", {{"default_mode", "observe"}}}}}};
    Json with_default = converted;
    with_default["profiles"]["default"] = {{"extends", "stock"}};
    with_default["profiles"]["stock"] = {{"default_mode", "observe"}};
    { std::ofstream(file) << own; }
    assert(ss::with_default_power_profile(file, false, own, converted,
                                          [&](const std::string&) -> Json { assert(false); return {}; }) == with_default);
    assert(read(file) == own);
    assert(ss::with_default_power_profile(file, true, own, converted,
                                          [&](const std::string&) { return with_default; }) == with_default);
    assert(read(file) == "# keep me\nschema: 1\nprofiles:\n    default: {extends: stock}\n"
                         "    stock: {default_mode: observe}\n    quiet: {default_mode: observe}  # and me\n");

    // An edit the engine would read differently, a flow mapping, or a file changed meanwhile: the file is left alone
    // and `default` writes nothing.
    Json safe = with_default;
    safe["profiles"]["default"] = Json::object();
    { std::ofstream(file) << own; }
    assert(ss::with_default_power_profile(file, true, own, converted,
                                          [&](const std::string&) { return converted; }) == safe && read(file) == own);
    const std::string flow = "schema: 1\nprofiles: {quiet: {default_mode: observe}}\n";
    { std::ofstream(file) << flow; }
    assert(ss::with_default_power_profile(file, true, flow, converted,
                                          [&](const std::string&) { return with_default; }) == safe && read(file) == flow);
    { std::ofstream(file) << own << "# edited meanwhile\n"; }
    assert(ss::with_default_power_profile(file, true, own, converted,
                                          [&](const std::string&) { return with_default; }) == safe);
    assert(read(file) == own + "# edited meanwhile\n");
    // A file that already has `default` is returned as read.
    assert(ss::with_default_power_profile(file, true, own, with_default,
                                          [&](const std::string&) -> Json { assert(false); return {}; }) == with_default);
    std::error_code ignored;
    fs::remove_all(root, ignored);
}

// PWR08 S2: x-bigcherry.power.profile selects a profile of the one profile file; the file's JSON is decoded strictly.
void power_profile_selection() {
    namespace v2 = bc::serving::v2;
    Json section = {{"schema", 1}, {"description", "d"}, {"ranks", Json::array({{{"arch", "gfx1100"}, {"count", 1}}})}};
    assert(bc::serving::decode_x_bigcherry(section).power_profile() == "default");
    section["power"] = {{"profile", "efficient"}};
    assert(bc::serving::decode_x_bigcherry(section).power_profile() == "efficient");
    section["power"] = {{"profile", "efficient"}, {"mode", "apply"}};
    try { (void)bc::serving::decode_x_bigcherry(section); assert(false && "an unknown power key was accepted"); }
    catch (const std::invalid_argument& e) { assert(std::string(e.what()).find("x-bigcherry.power.mode") != std::string::npos); }

    const Json good = {{"schema", 1},
                       {"profiles", {{"stock", {{"default_mode", "observe"}}},
                                     {"cap", {{"default_mode", "observe"},
                                              {"rules", Json::array({{{"role", "engine"}, {"arch", "gfx1201"},
                                                                      {"evidence", "docs/x.md"},
                                                                      {"settings", {{"power_cap_w", 200}}}}})}}}}}};
    const auto loaded = v2::decode_power_profiles(good);
    assert(loaded && loaded.value().size() == 2 && loaded.value().at("cap").rules.size() == 1 &&
           loaded.value().at("cap").rules[0].settings.power_cap_w == 200);
    const auto refused = [&](Json doc, const char* field) {
        const auto r = v2::decode_power_profiles(doc);
        assert(!r && r.error().path.find(field) != std::string::npos);
    };
    Json unknown = good; unknown["profiles"]["cap"]["surprise"] = 1;
    refused(unknown, "surprise");
    assert(!loaded.value().at("cap").apply_by_default);
    Json applies = good; applies["profiles"]["cap"]["default_mode"] = "apply";
    assert(v2::decode_power_profiles(applies).value().at("cap").apply_by_default);
    Json other_mode = good; other_mode["profiles"]["cap"]["default_mode"] = "always";
    refused(other_mode, "default_mode");
    Json bad_role = good; bad_role["profiles"]["cap"]["rules"][0]["role"] = "gpu0";
    refused(bad_role, "role");
    Json host_evidence = good; host_evidence["profiles"]["cap"]["rules"][0]["evidence"] = "/abs/run.txt";
    refused(host_evidence, "evidence");
    Json float_setting = good; float_setting["profiles"]["cap"]["rules"][0]["settings"]["power_cap_w"] = 200.5;
    refused(float_setting, "power_cap_w");
    // no name is special: a file without stock, or a stock with settings, is a file like any other
    Json no_stock = good; no_stock["profiles"].erase("stock");
    assert(v2::decode_power_profiles(no_stock));
    // extends: the child overrides setting by setting, null removes, a new rule is added, chains resolve base first
    const Json chain = Json::parse(R"({"schema": 1, "profiles": {
        "base": {"default_mode": "apply", "rules": [
            {"role": "engine", "arch": "gfx1201", "evidence": "docs/x.md",
             "settings": {"sclk_offset_mhz": -300, "power_cap_w": 210}},
            {"role": "helper*", "arch": "gfx1100", "evidence": "docs/x.md", "settings": {"vddgfx_offset_mv": -125}}]},
        "mid": {"extends": "base", "rules": [
            {"role": "engine", "arch": "gfx1201", "settings": {"power_cap_w": 200}},
            {"role": "engine", "arch": "gfx1100", "evidence": "docs/y.md", "settings": {"sclk_max_mhz": 2700}}]},
        "leaf": {"extends": "mid", "default_mode": "observe", "rules": [
            {"role": "engine", "arch": "gfx1201", "settings": {"power_cap_w": null}},
            {"role": "helper*", "arch": "gfx1100", "settings": {"vddgfx_offset_mv": null}}]},
        "default": {"extends": "mid"}}})");
    const auto resolved = v2::decode_power_profiles(chain);
    assert(resolved);
    const auto& mid = resolved.value().at("mid");
    const auto& leaf = resolved.value().at("leaf");
    assert(mid.apply_by_default && !leaf.apply_by_default && resolved.value().at("default").apply_by_default);
    assert(mid.rules.size() == 3 && mid.rules[0].settings.power_cap_w == 200 &&
           mid.rules[0].settings.sclk_offset_mhz == -300 && mid.rules[0].evidence == "docs/x.md" &&
           mid.rules[2].settings.sclk_max_mhz == 2700);
    assert(leaf.rules.size() == 2 && !leaf.rules[0].settings.power_cap_w && leaf.rules[0].settings.sclk_offset_mhz == -300 &&
           leaf.rules[1].arch == "gfx1100" && leaf.rules[1].role == "engine");   // the emptied helper rule is gone
    assert((leaf.chain == std::vector<std::string>{"leaf", "mid", "base"}));
    assert(bc::serving::session::describe_power_profile(resolved.value().at("default")).rfind("default -> mid -> base (apply); ", 0) == 0);
    const auto inherit_refused = [&](const char* profiles, const char* why) {
        const auto r = v2::decode_power_profiles(Json{{"schema", 1}, {"profiles", Json::parse(profiles)}});
        assert(!r && r.error().message.find(why) != std::string::npos);
    };
    inherit_refused(R"({"a": {"extends": "b"}})", "no profile is named b");
    inherit_refused(R"({"a": {"extends": "b"}, "b": {"extends": "a"}})", "extends loop: a -> b -> a");
    inherit_refused(R"({"a": {"extends": "a"}})", "extends loop");
    inherit_refused(R"({"b": {}, "a": {"extends": "b", "rules": [{"role": "engine", "arch": "gfx1201",
                     "settings": {"power_cap_w": 1}}]}})", "needs evidence");
    inherit_refused(R"({"a": {"rules": [{"role": "engine", "arch": "gfx1201", "evidence": "d",
                     "settings": {"power_cap_w": null}}]}})", "null removes nothing");
    inherit_refused(R"({"b": {"rules": [{"role": "engine", "arch": "gfx1100", "evidence": "d",
                     "settings": {"sclk_max_mhz": 2700}}]}, "a": {"extends": "b", "rules": [{"role": "engine",
                     "arch": "gfx1100", "settings": {"sclk_offset_mhz": -1}}]}})", "set the inherited one to null");
    // the selection names a profile of the file; anything else, stock included, is refused naming what there is
    namespace ss = bc::serving::session;
    assert(ss::selected_power_rules(loaded.value(), "cap").rules.size() == 1);
    const auto without_stock = v2::decode_power_profiles(no_stock);
    for (const auto& [from, name] : {std::pair<const v2::PowerProfiles*, const char*>{&loaded.value(), "nope"},
                                     {&without_stock.value(), "stock"}}) {
        try { (void)ss::selected_power_rules(*from, name); assert(false && "an unknown profile was accepted"); }
        catch (const ss::PlanFailed& e) { assert(std::string(e.what()).find("it has: cap") != std::string::npos ||
                                                 std::string(e.what()).find("it has: cap, stock") != std::string::npos); }
    }

    // the profile file's devices section: per-BDF settings only, closed keys, a lower-case BDF, evidence required
    const Json site = {{"schema", 1}, {"profiles", Json::object()},
                       {"devices", {{"0000:03:00.0", {{"settings", {{"sclk_max_mhz", 2900}, {"vddgfx_offset_mv", -75}}},
                                                        {"evidence", "run-1"}}}}}};
    const auto site_loaded = v2::decode_power_devices(site);
    assert(site_loaded && site_loaded.value().at("0000:03:00.0").sclk_max_mhz == 2900 &&
           site_loaded.value().at("0000:03:00.0").vddgfx_offset_mv == -75);
    assert(v2::decode_power_devices(Json{{"schema", 1}, {"profiles", Json::object()}}).value().empty());
    const auto site_refused = [&](Json doc, const char* field) {
        const auto r = v2::decode_power_devices(doc);
        assert(!r && r.error().path.find(field) != std::string::npos);
    };
    Json upper_bdf = site; upper_bdf["devices"]["0000:0A:00.0"] = site["devices"]["0000:03:00.0"];
    site_refused(upper_bdf, "0000:0A:00.0");
    Json site_extra = site; site_extra["devices"]["0000:03:00.0"]["model"] = "x";
    site_refused(site_extra, "model");
    Json site_offset = site; site_offset["devices"]["0000:03:00.0"]["settings"]["sclk_offset_mhz"] = 50;
    site_refused(site_offset, "sclk_offset_mhz");
    Json site_no_evidence = site; site_no_evidence["devices"]["0000:03:00.0"].erase("evidence");
    site_refused(site_no_evidence, "0000:03:00.0");
    // a calibration record is found by the model's name and each card's arch in role order; the rest is provenance only
    Json spec = {{"facts", {{"gpus", Json::array({{{"bdf", "0000:03:00.0"}, {"arch", "gfx1100"}, {"vram", {{"total_mib", 24560}}}}})}}},
                 {"processes", {{"engine", {{"device", {{"gpus", Json::array({"0000:03:00.0"})}}}}},
                                {"helpers", Json::array()}, {"helper_common", Json::object()}}},
                 {"plan", {{"power", {{"mode", "observe"}, {"devices", Json::array()}}}}},
                 {"intent", {{"layout", "l"}, {"model", "/models/m.rad"}, {"service", {{"objective", "balanced"}}},
                             {"power", {{"profile", "cap"}}}}},
                 {"handoff", {{"telemetry", {{"period_s", 1}}},
                              {"transport", {{"max_rows", 1}, {"small_rows", 1}, {"skip_owned", true}}},
                              {"kernels", {{"moe_down_tile", 1}}}}}};
    const auto id_of = [](const Json& s) { return bc::serving::policy_identity(s); };
    const auto under = [](const Json& s) { return bc::serving::policy_measurement_conditions(s); };
    const Json id = id_of(spec);
    assert((id == Json{{"engine_cards", Json::array({{{"arch", "gfx1100"}}})}, {"helper_cards", Json::array()}, {"model", "m"}}));
    assert(under(spec).at("power_profile") == "cap");
    spec["plan"]["power"] = {{"mode", "apply"}, {"devices", Json::array({{{"role", "engine"}, {"bdf", "0000:03:00.0"},
                                                                         {"settings", {{"power_cap_w", 200}}}}})}};
    const std::string cap200 = under(spec).at("power_profile");
    spec["plan"]["power"]["devices"][0]["settings"]["power_cap_w"] = 190;
    const std::string cap190 = under(spec).at("power_profile");
    assert(cap200.rfind("cap@", 0) == 0 && cap200 != cap190 && cap200 != "cap");
    spec["intent"]["layout"] = "other";
    spec["intent"]["service"]["objective"] = "latency";
    spec["handoff"]["telemetry"]["period_s"] = 5;
    spec["handoff"]["transport"]["max_rows"] = 2;
    assert(id_of(spec) == id && under(spec).at("layout") == "other");
    Json moved = spec;
    moved["facts"]["gpus"][0]["bdf"] = "0000:0a:00.0";
    moved["facts"]["gpus"][0]["vram"]["total_mib"] = 16368;
    moved["processes"]["engine"]["device"]["gpus"] = Json::array({"0000:0a:00.0"});
    moved["intent"]["model"] = "/elsewhere/m.rad";
    assert(id_of(moved) == id);   // address, VRAM and the model's directory are not part of it
    for (const auto& [pointer, value] : std::vector<std::pair<std::string, Json>>{
             {"/intent/model", "/models/other-model.rad"}, {"/facts/gpus/0/arch", "gfx1201"}}) {
        Json changed = spec;
        changed[Json::json_pointer(pointer)] = value;
        assert(id_of(changed) != id);
    }
    Json two = spec;
    two["facts"]["gpus"].push_back({{"bdf", "0000:09:00.0"}, {"arch", "gfx1201"}, {"vram", {{"total_mib", 32624}}}});
    two["processes"]["engine"]["device"]["gpus"] = Json::array({"0000:03:00.0", "0000:09:00.0"});
    const Json ordered = id_of(two);
    two["processes"]["engine"]["device"]["gpus"] = Json::array({"0000:09:00.0", "0000:03:00.0"});
    assert(id_of(two) != ordered && ordered != id);
    // --qualify-power is gone: an unknown option, refused before any config is read
    const auto qualify_alone = run_bc_serve({"serve", "any", "--run-dir", "/tmp/qualify-alone", "--qualify-power"});
    assert(qualify_alone.exit_code != 0 && qualify_alone.output.find("unknown option") != std::string::npos);
}

// `serve NAME`: --configs, else BIGCHERRY_CONFIGS, and nothing else.
void config_source_precedence() {
    namespace fs = std::filesystem;
    const fs::path root = fs::current_path() / "bc-config-precedence";
    fs::remove_all(root);
    for (const char* dir : {"given", "environment"}) fs::create_directories(root / dir);
    for (const char* file : {"given/shipped.yaml", "environment/shipped.yaml"})
        std::ofstream(root / file) << "x\n";
    const char* saved = std::getenv("BIGCHERRY_CONFIGS");
    const std::string before = saved ? saved : "";
    ::unsetenv("BIGCHERRY_CONFIGS");
    const bool none = bc::serving::config_yaml_for("shipped", {}).empty();
    const bool given = bc::serving::config_yaml_for("shipped", {root / "given"}) == root / "given/shipped.yaml";
    ::setenv("BIGCHERRY_CONFIGS", (root / "environment").c_str(), 1);
    const bool environment = bc::serving::config_yaml_for("shipped", {}) == root / "environment/shipped.yaml";
    const bool argument_first =
        bc::serving::config_yaml_for("shipped", {root / "given"}) == root / "given/shipped.yaml";
    const bool unknown = bc::serving::config_yaml_for("other", {root / "given"}).empty();
    if (saved) ::setenv("BIGCHERRY_CONFIGS", before.c_str(), 1);
    else ::unsetenv("BIGCHERRY_CONFIGS");
    fs::remove_all(root);
    if (!(none && given && environment && argument_first && unknown))
        throw std::runtime_error("config source precedence: --configs, else BIGCHERRY_CONFIGS");
}

// x-bigcherry.min-release against the release the runtime home belongs to.
void min_release_check() {
    const std::filesystem::path home = "/opt/bc/releases/bc-radiance-2121.2.0/radiance_home";
    const auto refusal = [&](const std::string& need) {
        try {
            (void)bc::serving::check_min_release("demo", need, home);
        } catch (const std::runtime_error& error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const bool ok = bc::serving::check_min_release("demo", std::nullopt, home).empty() && refusal("2121.2.0").empty() &&
                    refusal("2121.1.9").empty() && refusal("999.9.9").empty() &&
                    refusal("2122.0.0") == "layout demo needs release 2122.0.0 or newer; this is 2121.2.0" &&
                    !refusal("2121.10.0").empty() &&
                    !bc::serving::check_min_release("demo", "2122.0.0", "/work/build/radiance_home").empty();
    if (!ok) throw std::runtime_error("min-release: an older release refuses, others do not");
}

static void test_managed_kernels() {
    using bc::serving::managed_kernels;
    auto check = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
    };
    using List = std::vector<std::string>;
    const List old{"libr3d-bc", "libr4d", "libref"};
    const List both{"libexchange_gfx11", "libexchange", "libr3d-bc", "libr4d", "libref"};
    check(managed_kernels(1, old) == old, "single rank acquired exchange providers");
    check(managed_kernels(2, old) == both, "two ranks need exchange providers first");
    check(managed_kernels(3, old) == both, "three ranks need exchange providers first");
    check(managed_kernels(3, both) == both, "duplicate providers");
    for (const auto& explicit_list : {List{"libexchange", "libr4d"}, List{"libexchange_gfx11", "libr3d-bc"},
                                     List{"libr4d", "libexchange", "libexchange_gfx11"}})
        check(managed_kernels(3, explicit_list) == explicit_list, "explicit list escaped validation");
}

static void test_start_rates() {
    using bc::serving::start_rates;
    const auto check = [](const std::string& got, const std::string& want) {
        if (got != want) throw std::runtime_error("start rates: got '" + got + "', want '" + want + "'");
    };
    const std::string engine =
        "I placement: n-gram table copied into pinned memory the cards read, 47.68 GiB in 20.0 s\n"
        "I placement: n-gram table copied into pinned memory the cards read, 2 B in 0.0 s\n"
        "I load: one pass over the container, 20.02 GiB read in 8.0 s (2.7 GB/s) for 1 rank(s); 8.0 s of that was the disk\n";
    const std::string helper = "noise\nr3_moe_worker: bootstrap_stage_timing {\"helper\":0,\"totals\":"
                               "{\"read\":[22000000000,9,5000000000,1],\"layer_load\":[0,49,25000000000,1]}}\nready\n";
    check(start_rates(engine, {helper, helper}, 86.6, 26.6),
          "start 86.6 s; measuring 26.6 s; helpers 22.0 GB in 25.0 s (0.88 GB/s), 22.0 GB in 25.0 s (0.88 GB/s); "
          "helpers together 44.0 GB in 25.0 s (1.76 GB/s); "
          "table 51.2 GB in 20.0 s (2.56 GB/s); weights 21.5 GB in 8.0 s (2.69 GB/s); rest 7.0 s");
    std::string faster = helper;
    faster.replace(faster.find("25000000000"), 11, "10000000000");
    check(start_rates("", {faster, helper}, 30.0),
          "start 30.0 s; helpers 22.0 GB in 10.0 s (2.20 GB/s), 22.0 GB in 25.0 s (0.88 GB/s); "
          "helpers together 44.0 GB in 25.0 s (1.76 GB/s); rest 5.0 s");
    check(start_rates("", {}, 30.0, 26.6, 1.7, 1.2),
          "start 30.0 s; runtime identity 1.7 s; measuring 26.6 s; helper startup 1.2 s; rest 0.5 s");
    check(start_rates("", {}, 30.0, 26.6, 0.002, 1.0), "start 30.0 s; measuring 26.6 s; rest 3.4 s");
    check(start_rates("", {helper, "no timing line"}, 30.0),
          "start 30.0 s; helpers 22.0 GB in 25.0 s (0.88 GB/s); rest 5.0 s");
    check(start_rates(engine, {}, 30.0, 1.5),
          "start 30.0 s; measuring 1.5 s; table 51.2 GB in 20.0 s (2.56 GB/s); weights 21.5 GB in 8.0 s (2.69 GB/s); rest 0.5 s");
    check(start_rates(engine, {}, 20.0),
          "start 20.0 s; table 51.2 GB in 20.0 s (2.56 GB/s); weights 21.5 GB in 8.0 s (2.69 GB/s)");
    check(start_rates("I placement: n-gram table in pinned memory the cards read, 1.00 GiB in shared file /x in y, "
                      "reused (probes match) in 0.5 s\n", {"bootstrap_stage_timing {broken"}, 9.0),
          "start 9.0 s; table reused (0.5 s); rest 8.5 s");
    check(start_rates("I server: listening\n", {"no timing line"}, 9.0), "");
}

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bc-serve-exe" && i + 1 < argc) {
            serve_test_executable = argv[++i];
        } else {
            std::cerr << "usage: bc_serving_test [--bc-serve-exe PATH]\n";
            return 2;
        }
    }
    try {
        test_managed_kernels();
        test_start_rates();
        sha256_vectors();
        config_source_precedence();
        min_release_check();
        Fixture t;
        detection(t);
        detection_limits(t);
        unknown_keys(t);
        card_selection(t);
        power_profile_selection();
        power_profile_file_handling();
        type_range_required(t);
        layout_only();
        provenance_hash_and_parity(t);
        calibration_store(t);
        host_reserve(t);
        host_ledger_plan();
        host_ledger_overflow();
        host_kv_auto_rule();
        measured_plan_cache(t);
        layout_only_cli();
        serve_has_no_lab_options();
        calibrate_takes_only_its_store();
        quality_lab_experiment_file(t);
        build_tree_runtime_home(t);
        session_engine_plan(t);
        helper_vram_owner_graph(t);
        std::cout << "PASS: fake KFD/PCI/proc detection; strict keys; types/ranges; required; precedence/caps; "
                     "provenance/hash; calibration store; calibrated host reserve; host ledger; measured plan cache; "
                     "native v3 sealed snapshot session, config read and pre-cache gate\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}

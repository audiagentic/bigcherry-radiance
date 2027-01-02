#include "manifest_writer.h"
#include "test_config_fixture.h"
#include "test_manifest_fixture.h"
#include "test_rad_fixture.h"
#include "plan_cache.h"
#include "rank_demand.h"
#include "sha256.h"
#include "v2/manifest.h"
#include "v2/p1_producer.h"

#include <cstdlib>
#include <cerrno>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>

#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>

namespace {
namespace fs = std::filesystem;
namespace sv = bc::serving;
namespace wire = bc::serving::v2;
using sv::Json;

struct TempDirectory {
    fs::path path;

    TempDirectory() {
        std::string name = (fs::temp_directory_path() / "bc-v3-writer-XXXXXX").string();
        if (!::mkdtemp(name.data()))
            throw std::runtime_error("cannot create writer fixture directory");
        path = fs::canonical(name);
    }

    ~TempDirectory() {
        std::error_code error;
        fs::remove_all(path, error);
    }
};

void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void check_snapshot_required(const sv::ManifestInputs& inputs) {
    try {
        (void)sv::build_manifest(inputs);
    } catch (const std::runtime_error& error) {
        check(std::string_view(error.what()).find("requires an admitted native fleet YAML snapshot") !=
                  std::string_view::npos,
              error.what());
        return;
    }
    throw std::runtime_error("the v3 writer accepted an absent native snapshot");
}

void check_snapshot(const sv::BuiltManifest& manifest, wire::PlanUse use,
                    const sv::NativeConfigSnapshot& snapshot, const std::string& yaml, const fs::path& root) {
    const auto read = wire::read_manifest(manifest.text, "v3 writer fixture", use);
    if (!read)
        throw std::runtime_error(wire::render_human("v3 writer test", read.error()));
    const auto& native = read.value().spec.native_config;
    const auto native_view = wire::native_config_view(read.value());
    check(read.value().api_version == "bigcherry/v3" && read.value().metadata.contract_version == 3,
          "the real writer emitted another contract edition");
    check(native_view && native_view->yaml_utf8 == yaml &&
              native_view->identity.sha256 == snapshot.sha256() &&
              native_view->identity.resolution_root == root.string(),
          "role-neutral native snapshot view is unavailable for this manifest state");
    check(native.yaml_utf8 == yaml && native.sha256 == snapshot.sha256() &&
              native.resolution_root == root.string(),
          "the real writer changed the admitted native YAML bytes, digest or root");
    const auto& record = manifest.document.at("provenance").at("/spec/native_config");
    check(record.at("origin") == "detected" && record.at("class") == "fact" &&
              record.at("confidence") == "exact" && record.at("source") == "admitted native fleet YAML",
          "the real writer lost native snapshot provenance");
}

void run_engine_consumer(const fs::path& consumer, const fs::path& root,
                         const sv::BuiltManifest& measuring, const sv::BuiltManifest& serving) {
    const fs::path measuring_path = root / "measuring.v3.json";
    const fs::path serving_path = root / "serving.v3.json";
    for (const auto& [path, bytes] : {std::pair{measuring_path, measuring.text},
                                      std::pair{serving_path, serving.text}}) {
        std::ofstream out(path, std::ios::binary);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << bytes;
        out.close();
    }
    const pid_t child = ::fork();
    if (child < 0) throw std::runtime_error("cannot start v3 engine consumer");
    if (child == 0) {
        if (::chdir(root.c_str()) != 0) _exit(126);
        ::execl(consumer.c_str(), consumer.c_str(), measuring_path.c_str(), serving_path.c_str(), nullptr);
        _exit(127);
    }
    int status = 0;
    pid_t waited;
    do {
        waited = ::waitpid(child, &status, 0);
    } while (waited < 0 && errno == EINTR);
    check(waited == child, "could not reap v3 engine consumer");
    check(WIFEXITED(status) && WEXITSTATUS(status) == 0, "v3 engine consumer rejected writer output");
}
} // namespace

void check_unconsumed_histogram() {
    auto spec = [](bool calibration) {
        Json placement = Json::object();
        if (calibration) placement["live_calibration"] = Json::object();
        return Json{{"handoff", {{"placement", placement},
                                 {"telemetry", {{"histogram_file", "/run/heat.live"}, {"period_s", 1}}}}}};
    };
    const Json derived = {{"handoff.histogram", {{"origin", "derived"}}}};
    const Json explicit_path = {{"handoff.histogram", {{"origin", "profile"}}}};
    Json s = spec(false), prov = Json::object();
    check(sv::drop_unconsumed_histogram(s, prov, derived, false), "a derived histogram nobody consumes was kept");
    check(s.at("handoff").at("telemetry").at("histogram_file").is_null() && s.at("handoff").at("telemetry").at("period_s") == 0 &&
              prov.at("/spec/handoff/telemetry").at("origin") == "derived",
          "the dropped histogram left a file, a period or no provenance");
    s = spec(false); prov = Json::object();
    check(!sv::drop_unconsumed_histogram(s, prov, derived, true) && !s.at("handoff").at("telemetry").at("histogram_file").is_null(),
          "a live policy's histogram was dropped");
    s = spec(true);
    check(!sv::drop_unconsumed_histogram(s, prov, derived, false) && !s.at("handoff").at("telemetry").at("histogram_file").is_null(),
          "an auto-calibration's histogram was dropped");
    s = spec(false);
    check(!sv::drop_unconsumed_histogram(s, prov, explicit_path, false) && !s.at("handoff").at("telemetry").at("histogram_file").is_null(),
          "an explicit histogram was dropped");
    s = spec(false);
    check(!sv::drop_unconsumed_histogram(s, prov, Json::object(), false), "a histogram with no recorded origin was dropped");
    s["handoff"]["telemetry"]["histogram_file"] = nullptr;
    check(!sv::drop_unconsumed_histogram(s, prov, derived, false), "an absent histogram was reported dropped");
}

int main(int argc, char** argv) {
    {
        constexpr uint64_t expert_bytes = 2534400;
        const std::vector<sv::HelperExpertRoom> room{
            {23499ull << 20, 9694 * expert_bytes, 9694},
            {23499ull << 20, 9694 * expert_bytes, 9694},
            {3826ull << 20, 0, 0},
        };
        check(sv::reduce_engine_reservation(5690, 2038, room) == 5633,
              "empty tail makes room for 56 head experts and one tail expert");
        check(!sv::reduce_engine_reservation(2038, 2038, room),
              "engine reservation never releases the protected layers");
        check(sv::reduce_engine_reservation(2070, 2038, room) == 2038,
              "an oversized reduction stops at the protected layers");
    }

    check_unconsumed_histogram();
    try {
        check(argc == 1 || argc == 2, "expected an optional engine consumer executable");
        TempDirectory temporary;
        const fs::path model = temporary.path / "tiny.rad";
        const fs::path runtime_home = temporary.path / "runtime-home";
        fs::create_directories(runtime_home);
        bc::test::write_rad(model, 0, 0, 128, 128, {});
        const Json facts = Json::parse(R"json({
            "source": "v3 writer fixture",
            "host": {
                "mem_total_mib": 131072,
                "mem_available_mib": 92160,
                "mem_free_mib": 92160,
                "swap_total_mib": 8192,
                "shm_available_mib": 4096,
                "memory_cgroups": [],
                "amdgpu_pin": {"loaded": true, "lifted": false, "cap_mib": 127488},
                "memlock": {"limit_mib": 8, "cap_ipc_lock": false},
                "cpu_count": 32
            },
            "gpus": [{
                "bdf": "0000:09:00.0",
                "arch": "gfx1201",
                "hip_ordinal": 0,
                "vram_total_mib": 32624,
                "vram_available_mib": 32496
            }]
        })json");
        sv::Options options;
        options.model_root = temporary.path;
        options.decisions = {{"memory.host_pool_mib", 9216},
                        {"engine.model", model.string()},
                        {"engine.radiance_home", runtime_home.string()}};
        sv::fixture::use(options, "flashnext-r9700");
        sv::ManifestInputs inputs;
        inputs.resolved = sv::resolve(options, facts);
        inputs.profile = "production";
        inputs.instance_id = "11111111-1111-4111-8111-111111111111";
        inputs.producer_sha256 = std::string(64, 'a');
        inputs.s10.power_profile = inputs.s10.power_rules.name = "stock";
        inputs.s10.now_unix_s = 1800000000;
        inputs.s10.calibration_records = Json::array();
        check_snapshot_required(inputs);

        const Json& values = inputs.resolved.values;
        const Json& engine_values = values.at("engine");
        const int64_t tp = engine_values.at("tp").get<int64_t>();
        const int64_t pool_total = inputs.resolved.typed.memory.host_pool_mib * tp;
        std::string cards = "cards: [";
        for (int64_t rank = 0; rank < tp; ++rank) {
            if (rank) cards += ", ";
            cards += std::to_string(rank);
        }
        cards += "]";
        const std::string yaml =
            "# café\r\nserver: {host: 127.0.0.1, port: " +
            std::to_string(engine_values.at("port").get<int64_t>()) +
            ", radiance-home: " + Json(runtime_home.string()).dump() +
            ", kernels: " + Json(engine_values.at("kernels").get<std::string>()).dump() +
            "}\r\n" + cards + "\r\nmodels:\r\n  tiny:\r\n    model: " + Json(model.string()).dump() +
            "\r\n    tp: " + std::to_string(tp) +
            "\r\n    max-num-seqs: " + std::to_string(inputs.resolved.typed.service.max_sessions) +
            "\r\n    max-model-len: " + std::to_string(inputs.resolved.typed.service.max_context) +
            "\r\n    host-pool-mib: " + std::to_string(pool_total) +
            "\r\n    preempt-wait-ms: 17\r\n";
        const fs::path authored = temporary.path / "fleet.yaml";
        {
            std::ofstream out(authored, std::ios::binary);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << yaml;
            out.close();
        }
        inputs.native_config = sv::NativeConfigSnapshot::read(authored, temporary.path);
        fs::remove(authored);
        {   // Every settable x-bigcherry.helper knob reaches the manifest's helper section.
            Json set = values;
            set["helper"]["combine"] = true;
            set["helper"]["combine_min_rows"] = 7;
            set["helper"]["combine_threads"] = 3;
            set["helper"]["power_save"] = false;
            set["helper"]["run"] = "engine";
            const Json common = sv::helper_common_settings(set);
            check(common.at("combine") == Json({{"enabled", true}, {"min_rows", 7}, {"threads", 3}}) &&
                      common.at("runtime").at("power_save") == false && common.at("runtime").at("run") == "engine",
                  "x-bigcherry.helper knobs reach helper_common");
        }
        const auto measuring = sv::build_manifest(inputs);
        check_snapshot(measuring, wire::PlanUse::measuring, *inputs.native_config, yaml, temporary.path);
        {   // The owner plan alone (what the P1 producer reads) is byte-for-byte the one in the full manifest, and so are the helper settings.
            const auto plan = sv::plan_owner_map(inputs);
            check(plan.owner_map == measuring.document.at("spec").at("plan").at("owner_map"),
                  "plan_owner_map equals the built manifest's owner map (production profile, which derives the live policy after it)");
            check(plan.owner_map.dump() == measuring.document.at("spec").at("plan").at("owner_map").dump(), "and its serialization");
            const auto back = wire::read_manifest(measuring.text, "owner plan comparison", wire::PlanUse::measuring);
            check(back.ok(), "the built manifest reads back");
            check(plan.helper_settings.size() == measuring.document.at("spec").at("processes").at("helpers").size(),
                  "one effective setting per helper");
            for (std::size_t i = 0; i < plan.helper_settings.size(); ++i) {
                const auto want = wire::effective_helper_settings(back.value(), i);
                check(plan.helper_settings[i].lanes.small_lanes == want.lanes.small_lanes &&
                          plan.helper_settings[i].runtime.power_save == want.runtime.power_save,
                      "helper settings equal the built manifest's effective settings");
            }
        }
        bc::test::set_measured_manifest_fixture(inputs, measuring, facts);
        // Run the real P1 producer with the same admitted snapshot that the
        // v3 writer will persist. The authored path is already gone here.
        const fs::path binary = temporary.path / "radiance-test-binary";
        {
            std::ofstream out(binary, std::ios::binary);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "matched engine fixture\n";
        }
        const fs::path gtt = temporary.path / "sys/bus/pci/devices/0000:09:00.0/mem_info_gtt_used";
        fs::create_directories(gtt.parent_path());
        {
            std::ofstream out(gtt);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "0\n";
        }
        Json native_plan = inputs.measured->plan.plan_json;
        native_plan["kv_one_session"]["bytes"] = inputs.resolved.typed.service.max_context;
        native_plan["host_pool_mib"] = inputs.resolved.typed.memory.host_pool_mib;
        native_plan["vram"]["cards"][0]["free"] = 10;
        // The derived pool is the measured host embedding plus the 1 MiB
        // margin, matching this fixture's configured 9216 MiB pool.
        native_plan["host"] = Json::array({{{"name", "embedding"},
                                            {"bytes", 9215LL * 1048576},
                                            {"residence", "pinned"},
                                            {"from", "rad0011 v3 writer fixture"},
                                            {"remedy", ""}}});
        const Json rank_demand = {
            {"schema_version", 1}, {"kind", "radiance_p1_rank_demand"},
            {"gpu", Json::array({{{"bdf", "0000:09:00.0"}, {"required_bytes", 10},
                                  {"fixed_bytes", 1}, {"claimable_bytes", 10},
                                  {"evidence", "rad0011 v3 writer fixture rank split"}}})},
            {"resident_other_bytes", 0}};
        // RUM05 B: the native YAML's omitted ngram-placement ("auto")
        // becomes an explicit measured tier. The exact rank receipt, not
        // another resolver default, must own RAM/DISK/VRAM selection.
        {
            const std::vector<std::string> bdfs = {"0000:09:00.0"};
            Json measured_ram = rank_demand;
            measured_ram["ngram_placement"] = "ram";
            auto ram = sv::decode_engine_rank_demand(measured_ram, bdfs, "ram fixture");
            check(sv::admitted_ngram_placement(ram, true, "auto") == "ram",
                  "native auto did not seal the measured pinned-RAM placement");
            Json measured_disk = rank_demand;
            measured_disk["ngram_placement"] = "disk";
            auto disk = sv::decode_engine_rank_demand(measured_disk, bdfs, "disk fixture");
            check(sv::admitted_ngram_placement(disk, false, "auto") == "disk",
                  "native auto did not seal the measured disk fallback");
            check(sv::admitted_ngram_placement(disk, false, "disk") == "disk",
                  "explicit disk override was rewritten");
            bool refused_missing = false, refused_mismatch = false, refused_invalid = false;
            try {
                const auto old = sv::decode_engine_rank_demand(rank_demand, bdfs, "old receipt");
                (void)sv::admitted_ngram_placement(old, false, "auto");
            } catch (const std::runtime_error& e) {
                refused_missing = std::string(e.what()).find("remeasure") != std::string::npos;
            }
            try {
                (void)sv::admitted_ngram_placement(ram, false, "auto");
            } catch (const std::runtime_error& e) {
                refused_mismatch = std::string(e.what()).find("pinned-table") != std::string::npos;
            }
            measured_disk["ngram_placement"] = "auto";
            try {
                (void)sv::decode_engine_rank_demand(measured_disk, bdfs, "invalid receipt");
            } catch (const std::runtime_error& e) {
                refused_invalid = std::string(e.what()).find("ngram_placement") != std::string::npos;
            }
            // RUM36: the expert-plane facts size the engine reservation: the smallest whole-unit count over the ranks.
            {
                const std::vector<std::string> two = {"0000:09:00.0", "0000:0a:00.0"};
                Json rich = {{"schema_version", 1}, {"kind", "radiance_p1_rank_demand"},
                             {"gpu", Json::array({{{"bdf", two[0]}, {"required_bytes", 10}, {"fixed_bytes", 1},
                                                   {"claimable_bytes", 1000}, {"expert_plane_bytes", 700},
                                                   {"expert_unit_bytes", 100}, {"evidence", "rad0011 plane fixture"}},
                                                  {{"bdf", two[1]}, {"required_bytes", 10}, {"fixed_bytes", 1},
                                                   {"claimable_bytes", 1000}, {"expert_plane_bytes", 650},
                                                   {"expert_unit_bytes", 100}, {"evidence", "rad0011 plane fixture"}}})},
                             {"resident_other_bytes", 0}};
                check(sv::engine_resident_units(sv::decode_engine_rank_demand(rich, two, "plane fixture")) == 6,
                      "the engine reservation is not the smallest whole-unit count over the ranks");
                {   // a dense model's receipt carries unit 0 (no routed expert): it decodes and reserves nothing
                    Json dense = rich;
                    for (auto& row : dense["gpu"]) { row["expert_plane_bytes"] = 0; row["expert_unit_bytes"] = 0; }
                    check(sv::engine_resident_units(sv::decode_engine_rank_demand(dense, two, "dense fixture")) == 0,
                          "a dense receipt (unit 0) was refused or reserved experts");
                    Json mixed = rich; mixed["gpu"][1]["expert_unit_bytes"] = 0;
                    check(sv::engine_resident_units(sv::decode_engine_rank_demand(mixed, two, "mixed fixture")) == 0,
                          "a rank with no routed unit must hold none, so the reservation is 0");
                }
                {   // RUM36 slice 2: the derivation names why a start measures once or twice, from the receipt alone
                    const auto rich_derivation = sv::derive_engine_first(sv::decode_engine_rank_demand(rich, two, "plane fixture"));
                    check(rich_derivation.reason == sv::EngineFirstReason::derived && rich_derivation.units == 6,
                          "a receipt with room did not derive the smallest whole-unit count");
                    Json dense = rich;
                    for (auto& row : dense["gpu"]) { row["expert_plane_bytes"] = 0; row["expert_unit_bytes"] = 0; }
                    check(sv::derive_engine_first(sv::decode_engine_rank_demand(dense, two, "dense fixture")).reason ==
                              sv::EngineFirstReason::no_room,
                          "a dense receipt did not derive no_room");
                    Json small = rich;
                    for (auto& row : small["gpu"]) row["expert_plane_bytes"] = 99;
                    check(sv::derive_engine_first(sv::decode_engine_rank_demand(small, two, "small fixture")).reason ==
                              sv::EngineFirstReason::no_room,
                          "a plane below one unit did not derive no_room");
                    check(sv::derive_engine_first(sv::decode_engine_rank_demand(rank_demand, bdfs, "plain")).reason ==
                              sv::EngineFirstReason::facts_missing,
                          "a receipt without plane facts did not derive facts_missing");
                    // The measured case: room for 24973 experts, 10240 routed, a capped helper holding 2502 of them.
                    const sv::EngineFirstDerivation roomy{sv::EngineFirstReason::derived, 24973};
                    const auto capped = sv::bound_engine_first(roomy, 10240, 2502);
                    check(capped.reason == sv::EngineFirstReason::derived && capped.units == 7738,
                          "ranks that hold every expert did not leave the helpers what they held");
                    check(sv::bound_engine_first(roomy, 24973, 2502).units == 22471 &&
                              sv::bound_engine_first(roomy, 24974, 2502).units == 24973,
                          "the bound applies exactly when the reservation would take every routed expert");
                    const auto all = sv::bound_engine_first(roomy, 10240, 10240);
                    check(all.reason == sv::EngineFirstReason::helpers_hold_all && all.units == 0,
                          "helpers holding every expert must leave the first measure as the plan");
                    check(sv::bound_engine_first({sv::EngineFirstReason::no_room, 0}, 10240, 2502).reason ==
                              sv::EngineFirstReason::no_room,
                          "a reason without a reservation is kept");
                    check(std::string(sv::engine_first_reason_name(sv::EngineFirstReason::no_room)) == "no_room",
                          "the reason's name changed");
                }
                bool refused_plain = false, refused_half = false, refused_over = false;
                try { (void)sv::engine_resident_units(sv::decode_engine_rank_demand(rank_demand, bdfs, "plain")); }
                catch (const std::runtime_error& e) { refused_plain = std::string(e.what()).find("remeasure") != std::string::npos; }
                Json half = rich; half["gpu"][0].erase("expert_unit_bytes");
                try { (void)sv::decode_engine_rank_demand(half, two, "half"); }
                catch (const std::runtime_error&) { refused_half = true; }
                Json over = rich; over["gpu"][1]["expert_plane_bytes"] = 1001;
                try { (void)sv::decode_engine_rank_demand(over, two, "over"); }
                catch (const std::runtime_error&) { refused_over = true; }
                check(refused_plain && refused_half && refused_over,
                      "a record without, with half of, or beyond its expert-plane facts sized a reservation");
                {   // NCK27: the host pool is for experts no card keeps; each rank says what its own final pool holds
                    Json held = rich;
                    for (auto& row : held["gpu"]) { row["engine_expert_bytes"] = 600; row["engine_expert_resident_bytes"] = 600; }
                    check(sv::every_rank_holds_its_experts(sv::decode_engine_rank_demand(held, two, "held")),
                          "ranks that hold all their experts were not seen to");
                    check(!sv::every_rank_holds_its_experts(sv::decode_engine_rank_demand(rich, two, "older receipt")),
                          "a receipt without the facts was read as full residency");
                    Json short_rank = held; short_rank["gpu"][1]["engine_expert_resident_bytes"] = 0;
                    check(!sv::every_rank_holds_its_experts(sv::decode_engine_rank_demand(short_rank, two, "short rank")),
                          "one short rank still left no host pool");
                    Json some = held;
                    some["gpu"][1].erase("engine_expert_bytes"); some["gpu"][1].erase("engine_expert_resident_bytes");
                    Json alone = held; alone["gpu"][0].erase("engine_expert_bytes");
                    Json more = held; more["gpu"][0]["engine_expert_resident_bytes"] = 601;
                    int refused = 0;
                    for (const Json& bad : {some, alone, more}) {
                        try { (void)sv::decode_engine_rank_demand(bad, two, "bad"); }
                        catch (const std::runtime_error&) { ++refused; }
                    }
                    check(refused == 3, "facts on some ranks, half a pair, or more resident than the rank's experts were admitted");
                }
            }
            check(refused_missing && refused_mismatch && refused_invalid,
                  "an absent, contradictory or unresolved n-gram receipt was admitted");
        }
        const std::string model_identity = sv::container_identity(model);
        const std::string engine_identity = sv::engine_identity(binary, runtime_home);
        const Json native_key = sv::plan_key_inputs(inputs.resolved.values, facts, model_identity, "", *inputs.native_config);
        { // A native key binds the YAML digest, which covers every tuning option the YAML states: tuning values add
          // nothing to it, and a changed YAML (hence a changed tuning value) changes the digest and so the key.
            Json tuned = inputs.resolved.values;
            tuned["tuning"] = {{"tp_ownership", "kv=1,1,2;ffn=5632,5632,6144;lk=5,5,6;lv=15,15,18"}};
            const Json tuned_key = sv::plan_key_inputs(tuned, facts, model_identity, "",
                                                       *inputs.native_config);
            // Native YAML digest alone owns the authored choice. The P1
            // engine result may change from auto to ram/disk without making
            // the sealed owner attempt look like another static configuration.
            Json chosen = inputs.resolved.values;
            chosen["engine"]["ngram_placement"] = "auto";
            const auto auto_key = sv::plan_key_inputs(chosen, facts, model_identity, "",
                                                      *inputs.native_config);
            chosen["engine"]["ngram_placement"] = "ram";
            const auto ram_key = sv::plan_key_inputs(chosen, facts, model_identity, "",
                                                     *inputs.native_config);
            chosen["engine"]["ngram_placement"] = "disk";
            const auto disk_key = sv::plan_key_inputs(chosen, facts, model_identity, "",
                                                      *inputs.native_config);
            check(auto_key == native_key && ram_key == native_key && disk_key == native_key,
                  "derived native n-gram tier must not change the admitted YAML plan key");
            check(!native_key.contains("tuning") && tuned_key == native_key,
                  "a native plan key must bind tuning through the YAML digest, not a second copy");
            // A defaulted option the schema gains later reads the same as its absence, so it changes no key.
            Json before = inputs.resolved.values;
            before["engine"].erase("rope_scaling");
            Json after = inputs.resolved.values;
            after["engine"]["rope_scaling"] = "none";   // its schema default
            check(sv::plan_key_inputs(before, facts, model_identity, "", *inputs.native_config) ==
                      sv::plan_key_inputs(after, facts, model_identity, "", *inputs.native_config),
                  "an engine option at its schema default must not change the plan key");
            check(native_key.at("native_config").at("sha256") == inputs.native_config->sha256(),
                  "the native plan key does not carry the YAML digest");
            // Two YAMLs that differ only in one tuning value: different digest, so different keys.
            const auto key_for = [&](const std::string& text, const char* name) {
                const fs::path path = temporary.path / name;
                { std::ofstream out(path, std::ios::binary); out << text; }
                const auto snapshot = sv::NativeConfigSnapshot::read(path, temporary.path);
                fs::remove(path);
                return sv::plan_key_inputs(inputs.resolved.values, facts, model_identity, "", snapshot);
            };
            const std::string with_pin = yaml + "    expert-split: \"128,128\"\r\n";
            check(key_for(with_pin, "pin-c.yaml") == key_for(with_pin, "pin-d.yaml"),
                  "the same YAML bytes gave different native plan keys");
            const std::string split_a = yaml + "    expert-split: \"128,128\"\r\n";
            const std::string split_b = yaml + "    expert-split: \"96,160\"\r\n";
            check(key_for(yaml, "split-off.yaml") != key_for(split_a, "split-a.yaml") &&
                  key_for(split_a, "split-c.yaml") != key_for(split_b, "split-b.yaml"),
                  "expert-split enablement / ownership did not alter the native plan key");
        }
        {   // RSC26: a plan measured with a host tier reserved its VRAM staging, one without did not; neither serves
            // the other. The tier's size is not in the key: it is derived from the plan.
            const auto key_with = [&](uint64_t tier_vram_mib) {
                Json changed = inputs.resolved.values;
                changed["engine"]["prefix_cache_mib"] = tier_vram_mib;
                return sv::plan_key_inputs(changed, facts, model_identity, "", *inputs.native_config);
            };
            check(key_with(0) != key_with(4096) && key_with(4096) == key_with(8192),
                  "the plan key does not separate a measurement with a host tier from one without");
        }
        const fs::path cache_dir = temporary.path / "plan-cache";
        const sv::OwnerMeasurementEvidence owner{"v3-writer-attempt", sv::sha256_hex(measuring.text)};
        const auto stored = sv::plan_cache_store_owned(cache_dir, native_key, native_plan, rank_demand,
                                                       inputs.resolved.values,
                                                       sv::HostResident{1536, 1024}, owner);
        const auto cached = sv::plan_cache_lookup(cache_dir, native_key);
        check(cached && cached->key == stored.key && cached->owner &&
                  cached->owner->attempt_id == owner.attempt_id &&
                  cached->owner->measuring_manifest_sha256 == owner.measuring_manifest_sha256,
              "the measured native plan did not round-trip through its owner cache receipt");
        inputs.measured->plan = *cached;
        inputs.measured->key_inputs = native_key;
        inputs.engine_binary = binary;
        inputs.plan_engine_args = "";
        const Json native_sources = {
            {"engine_plan", cached->plan_json}, {"rank_demand", cached->rank_demand},
            {"engine_binary", binary.string()}, {"helper_binary", ""},
            {"retention_target_tokens", 0}, {"kv_backing_floor_ppm", 0}, {"pin_available_bytes", int64_t{1} << 40},
            {"margin", {{"key", "host_ledger_margin.mib"}, {"source", "cache"},
                        {"evidence", "v3 writer fixture measured room"}, {"mib", 1}}},
            {"run_id", "bc_serving_v3_writer_test"}};
        inputs.s10.p1_record = wire::produce_p1(inputs, facts, temporary.path, native_sources);
        check(inputs.s10.p1_record.at("kind") == "bc_serve_v2_measured_inputs",
              "real P1 producer did not emit the expected measured input record");
        const Json measured_key = inputs.measured->key_inputs;
        inputs.measured->key_inputs["native_config"]["sha256"] = std::string(64, 'f');
        try {
            (void)sv::build_manifest(inputs);
        } catch (const std::runtime_error& error) {
            check(std::string_view(error.what()).find("key differs from the resolved native YAML") !=
                      std::string_view::npos,
                  error.what());
            inputs.measured->key_inputs = measured_key;
        }
        check(inputs.measured->key_inputs == measured_key,
              "the real writer accepted a measured plan from a different native YAML snapshot");
        inputs.measured->key_inputs["native_config"]["resolution_root"] = temporary.path.parent_path().string();
        try {
            (void)sv::build_manifest(inputs);
        } catch (const std::runtime_error& error) {
            check(std::string_view(error.what()).find("key differs from the resolved native YAML") !=
                      std::string_view::npos,
                  error.what());
            inputs.measured->key_inputs = measured_key;
        }
        check(inputs.measured->key_inputs == measured_key,
              "the real writer accepted a measured plan from a different execution root");
        const auto refuses_rekeyed_input = [&](Json changed, const char* why) {
            inputs.measured->key_inputs = std::move(changed);
            inputs.measured->plan.key = sv::plan_key(inputs.measured->key_inputs);
            try {
                (void)sv::build_manifest(inputs);
            } catch (const std::runtime_error& error) {
                check(std::string_view(error.what()).find("key differs from the resolved native YAML") !=
                          std::string_view::npos,
                      error.what());
                inputs.measured->key_inputs = measured_key;
                inputs.measured->plan.key = cached->key;
                return;
            }
            throw std::runtime_error(why);
        };
        Json wrong_model = measured_key;
        wrong_model["model"] = std::string(64, 'c');
        refuses_rekeyed_input(wrong_model, "writer accepted a plan with a re-keyed model identity");
        Json wrong_args = measured_key;
        wrong_args["engine_args"] = "--kv-resident 1234";
        refuses_rekeyed_input(wrong_args, "writer accepted a plan with re-keyed engine arguments");
        Json wrong_devices = measured_key;
        wrong_devices["native_config"]["rank_devices"][0]["bdf"] = "0000:ff:00.0";
        refuses_rekeyed_input(wrong_devices, "writer accepted a plan keyed to another ordered GPU identity");
        // Exercise writer-owned conversions with otherwise valid measured inputs.
        const auto refuses_host_overflow = [&](sv::ManifestInputs changed, const char* name) {
            changed.measured->key_inputs = sv::plan_key_inputs(
                changed.resolved.values, changed.resolved.facts, model_identity,
                changed.plan_engine_args, *changed.native_config);
            changed.measured->plan.key = sv::plan_key(changed.measured->key_inputs);
            bool refused = false;
            try { (void)sv::build_manifest(changed); }
            catch (const std::runtime_error& error) {
                const std::string why(error.what());
                refused = why.find(name) != std::string::npos && why.find("overflow") != std::string::npos;
            }
            check(refused, (std::string("writer did not name host accounting overflow: ") + name).c_str());
        };
        auto overflowing = inputs;
        overflowing.measured->plan.resident.helpers_mib = uint64_t{1} << 44;
        refuses_host_overflow(overflowing, "helpers resident");
        overflowing = inputs;
        overflowing.measured->plan.resident.engine_mib = uint64_t{1} << 44;
        refuses_host_overflow(overflowing, "engine_start resident");
        overflowing = inputs;
        overflowing.resolved.values["memory"]["host_pool_mib"] = uint64_t{1} << 44;
        refuses_host_overflow(overflowing, "host_pool");
        overflowing = inputs;
        overflowing.resolved.values["engine"]["tp"] = uint64_t{1} << 43;
        overflowing.resolved.values["memory"]["host_pool_mib"] = uint64_t{1} << 22;
        refuses_host_overflow(overflowing, "host_pool MiB x engine.tp");
        overflowing = inputs;
        overflowing.calibration_cache = temporary.path / "overflow-margin.toml";
        {
            std::ofstream out(overflowing.calibration_cache);
            out << "schema_version = 1\n[[entry]]\nkey = \"calibration.host_ledger_margin.mib\"\n"
                   "match = {}\nvalue = 17592186044416\nseeded = \"2026-12-03\"\nevidence = \"overflow fixture\"\n";
        }
        refuses_host_overflow(overflowing, "host_ledger_margin");
        const auto serving = sv::build_manifest(inputs);
        check_snapshot(serving, wire::PlanUse::serving, *inputs.native_config, yaml, temporary.path);
        // The measured engine tier is a derived leaf in the final strict
        // v3 wire contract (not a second native/YAML policy value).
        inputs.resolved.provenance["engine.ngram_placement"] =
            Json{{"origin", "derived"}, {"source", "rad0011 measured rank n-gram tier"},
                 {"lifecycle", "startup-only"}};
        inputs.resolved.manifest["provenance"] = inputs.resolved.provenance;
        const auto measured_tier = sv::build_manifest(inputs);
        check_snapshot(measured_tier, wire::PlanUse::serving, *inputs.native_config, yaml, temporary.path);
        check(measured_tier.document.at("provenance")
                  .at("/spec/processes/engine/execution/ngram_placement")
                  .at("origin") == "derived" &&
                  measured_tier.document.at("spec").at("processes").at("engine")
                      .at("execution").at("ngram_placement") == "disk",
              "strict v3 writer lost the explicit measured tier/provenance");
        check(serving.document.at("spec").at("plan").at("engine_memory").at("expected") == cached->plan_json &&
                  serving.document.at("spec").at("plan").at("engine_memory").at("model_identity") == model_identity &&
                  serving.document.at("spec").at("plan").at("engine_memory").at("engine_identity") == engine_identity,
              "the final serving manifest did not carry the owner-cached plan and real build identities");
        if (argc == 2) run_engine_consumer(argv[1], temporary.path, measuring, serving);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}

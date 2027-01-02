#include "manifest_writer.h"
#include "expert_split.h"
#include "admission.h"
#include "v2/p1_live_room.h"
#include "data_files.h"
#include "moe_remote_shm.h"

#include "calibration.h"
#include "experts.h"
#include "jcs.h"
#include "ledger.h"
#include "live_policy.h"
#include "lab_trace_experiment.h"
#include "owner_map.h"
#include "plan_cache.h"
#include "rank_demand.h"
#include "serving_codec.h"
#include "sha256.h"
#include "v2/manifest.h"
#include "v2/p1_producer.h"
#include "v2/s8_rules.h"

#include <fcntl.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <ctime>
#include <cstring>

#include <fstream>
#include <set>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

namespace bc::serving {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) fail("cannot read " + p.string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

Json record(const char* origin, const char* source, const char* cls, const char* confidence,
            Json inputs = Json::array()) {
    return {{"origin", origin}, {"source", source}, {"class", cls}, {"lifecycle", "startup_only"},
            {"confidence", confidence}, {"inputs", std::move(inputs)}};
}

std::vector<std::string> split(const std::string& text, char sep) {
    std::vector<std::string> out;
    std::string cur;
    for (char c : text) {
        if (c == sep) { out.push_back(cur); cur.clear(); }
        else cur += c;
    }
    if (!cur.empty()) out.push_back(cur);
    return out;
}

/* spec.processes.helper_common from the release's data/helper_profile.yaml: one row a leaf, "group/field". */
Json helper_common(const Json& values) {
    Json out = Json::object();
    const Json& doc = data_file("helper_profile.yaml");
    if (!doc.is_object() || !doc.contains("row") || !doc.at("row").is_array() || doc.at("row").empty())
        fail("helper_profile.yaml: no rows");
    for (const Json& row : doc.at("row")) {
        if (!row.is_object() || !row.contains("leaf") || !row.at("leaf").is_string() || !row.contains("value"))
            fail("helper_profile.yaml: a row needs leaf and value");
        const std::string leaf = row.at("leaf").get<std::string>();
        const std::vector<std::string> path = split(leaf, '/');
        if (path.size() != 2) fail("helper_profile.yaml: leaf " + leaf + " is not group/field");
        const Json& value = row.at("value");
        Json v;
        if (value.is_boolean() || value.is_number_integer() || value.is_string()) v = value;
        else if (value.is_array() && (value.empty() || leaf == "lanes/small_lanes")) v = value;
        else fail("helper_profile.yaml: leaf " + leaf + " has a value of no supported kind");
        // A row naming a resolver key takes the resolved value (layout or session owner), not the table's default.
        if (row.contains("from")) {
            if (!row.at("from").is_string()) fail("helper_profile.yaml: leaf " + leaf + ": from must be a string");
            const std::string from = row.at("from").get<std::string>();
            const std::vector<std::string> key = split(from, '.');
            if (key.size() != 2 || !values.contains(key[0]) || !values.at(key[0]).contains(key[1]))
                fail("helper_profile.yaml: leaf " + leaf + " names resolver key " + from + " which is not resolved");
            v = values.at(key[0]).at(key[1]);
        }
        // A stated handoff.small_lanes (RSC56) replaces the table's list; unstated, the table's applies.
        const bool stated = leaf == "lanes/small_lanes" && values.contains("handoff") && values.at("handoff").contains("small_lanes");
        if (stated) v = values.at("handoff").at("small_lanes");
        const std::string source = stated ? "handoff.small_lanes" : "helper_profile.yaml: leaf " + leaf;
        // This list is also consumed by the footprint planner before the manifest is
        // decoded. Validate it before any uint32_t conversion or class truncation.
        if (leaf == "lanes/small_lanes") {
            using namespace r3::moe_shm;
            if (!v.is_array() || v.size() > kSmallClasses)
                fail(source + " must be an array of at most " +
                     std::to_string(kSmallClasses) + " row thresholds");
            uint64_t previous = 0;
            for (const auto& item : v) {
                if (!item.is_number_integer())
                    fail(source + " requires integer row thresholds");
                const uint64_t rows = item.get<uint64_t>();
                if (rows <= previous || rows > kMaxRows ||
                    rows > values.at("handoff").at("max_rows").get<uint64_t>())
                    fail(source +
                         " requires positive, strictly ascending row thresholds within handoff.max_rows");
                previous = rows;
            }
        }
        out[path[0]][path[1]] = std::move(v);
    }
    out["runtime"]["run"] = values.at("helper").at("run");   // not in the table: no helper process setting has this meaning
    return out;
}

Json facts_of(const Json& f) {
    const Json& h = f.at("host");
    Json cgroups = Json::array();
    for (const Json& c : h.at("memory_cgroups"))
        cgroups.push_back({{"path", c.at("dir")}, {"room_mib", c.at("room_mib")}});
    Json gpus = Json::array();
    for (const Json& g : f.at("gpus"))
        gpus.push_back({{"bdf", g.at("bdf")}, {"arch", g.at("arch")}, {"hip_ordinal", g.at("hip_ordinal")},
                        {"vram", {{"total_mib", g.at("vram_total_mib")}, {"available_mib", g.at("vram_available_mib")}}}});
    const Json& pin = h.at("amdgpu_pin");
    return {{"source", f.at("source")},
            {"host",
             {{"memory",
               {{"total_mib", h.at("mem_total_mib")}, {"available_mib", h.at("mem_available_mib")},
                {"swap_total_mib", h.at("swap_total_mib")}, {"shm_available_mib", h.at("shm_available_mib")},
                {"cgroup_limits", cgroups},
                {"pin_cap_mib", pin.at("lifted").get<bool>() || !pin.at("loaded").get<bool>() ? Json(nullptr) : pin.at("cap_mib")},
                {"memlock_limit_mib", h.at("memlock").at("limit_mib")}}},
              {"cpu", {{"count", h.at("cpu_count")}}}}},
            {"gpus", gpus}};
}

Residence residence_of(v2::Residence r) {
    switch (r) {
        case v2::Residence::kPinned: return Residence::pinned;
        case v2::Residence::kMlocked: return Residence::mlocked;
        case v2::Residence::kPageable: return Residence::pageable;
    }
    return Residence::pageable;
}

Json calibration_entries(const Resolved& r, const fs::path& cache, bool report = false) {
    const Calibration cal = calibration_of(r, cache);
    // The cache only refits the release's seeds: a start never refuses on it, it says what it left out.
    if (report)
        for (const std::string& problem : cal.problems())
            std::fprintf(stderr, "calibration cache: %s (not used; the release seeds and the cache's other entries apply)\n", problem.c_str());
    const CalibrationMatch at{"", r.values.at("layout").at("name").get<std::string>(),
                              r.values.at("service").at("objective").get<std::string>()};
    Json out = Json::array();
    for (std::string_view key : v2::kCalibrationKeyNames) {
        const auto c = cal.find("calibration." + std::string(key), at);
        if (!c) continue;   // a parameter the objective does not use (e.g. no KV backing floor for throughput)
        out.push_back({{"key", key}, {"value", c->value}, {"source", c->source}, {"seeded", c->seeded}, {"evidence", c->evidence}});
    }
    return out;
}

const Json* calibrated(const Json& calibration, const char* key) {
    for (const Json& e : calibration)
        if (e.at("key") == key) return &e.at("value");
    return nullptr;
}

/* The selected kv_backing_floor.fraction_ppm for this layout and objective; 0 where none applies (an engine-only layout). */
int64_t kv_backing_floor_ppm_of(const Resolved& r, const fs::path& cache) {
    const Json calibration = calibration_entries(r, cache);
    const Json* ppm = calibrated(calibration, "kv_backing_floor.fraction_ppm");
    return ppm && ppm->is_number_integer() ? ppm->get<int64_t>() : 0;
}

/* The card cache the RAM cache and the snapshot room are sized by: what the final per-rank split caches, when the receipt
 * says (NCK27); else the common split's count, as older measurements have. The plan's own count stays: the plan check
 * compares it. */
int64_t card_cache_tokens(const CachedPlan& measured) {
    const Json& receipt = measured.rank_demand;
    const int64_t final_split = receipt.is_object() ? receipt.value("cache_tokens", int64_t{0}) : 0;
    return final_split > 0 ? final_split : measured.plan.host_kv_tier.pool_tokens;
}

/* What the RSC03 host ledger plans from: the measured consumers and checkpoint store, the host pool the launcher runs
 * with, and the calibrated margin and checkpoint share. The tier's own fields are the caller's. */
LedgerInputs ledger_inputs_of(const Resolved& r, const CachedPlan& measured, const Json& calibration) {
    const Json& mem = r.values.at("memory");
    LedgerInputs li;
    li.host_facts = r.facts.at("host");
    li.reserve_mib = mem.at("host_reserve_mib");
    for (const v2::PlanHostConsumer& c : measured.plan.host)
        li.consumers.push_back({c.name, static_cast<uint64_t>(c.bytes), residence_of(c.residence), c.from, c.remedy});
    // What the engine allocates and its neighbours hold besides the plan's own consumers (RSC08 S3: before this the ledger
    // planned slots the host could not hold, and the engine stopped at start): the host pool the launcher runs with (pinned;
    // the plan echoes it and the check demands it equal), and the host memory the helpers and the engine itself held in the
    // measuring start that produced the plan (pageable, measured: stored with the cache entry; MemAvailable above is read now).
    constexpr uint64_t kMiB = 1048576;
    // Helpers inside the engine process are part of the engine's own measured memory.
    const bool has_helpers = !r.manifest.at("process_helpers").empty() && r.values.at("helper").at("run") != "engine";
    if ((has_helpers && measured.resident.helpers_mib == 0) || measured.resident.engine_mib == 0)
        fail("the measured plan has no resident host memory of the helpers and the engine: measure it again");
    // The manifest pool is per rank; Radiance 2.1's CLI takes its aggregate, while the launch adapter preserves this value after parsing.
    // Account for the physical pool once per engine rank before power/helper startup.
    const uint64_t ranks = r.values.at("engine").at("tp").get<uint64_t>();
    li.consumers.push_back({"host_pool", host_bytes_mul(host_bytes_mul(ranks, mem.at("host_pool_mib").get<uint64_t>(), "host_pool MiB x engine.tp"), kMiB, "host_pool MiB to bytes"), Residence::pinned,
                            "resources.host.pool_mib x engine.tp (the launcher's pool; the engine pins it once per rank at start)",
                            "lower memory.host_pool_mib"});
    li.consumers.push_back({"helpers", host_bytes_mul(measured.resident.helpers_mib, kMiB, "helpers resident MiB to bytes"), Residence::pageable,
                            "measured in the measuring start: the helpers' resident anonymous and shared memory", ""});
    li.consumers.push_back({"engine_start", host_bytes_mul(measured.resident.engine_mib, kMiB, "engine_start resident MiB to bytes"), Residence::pageable,
                            "measured in the measuring start: what the engine's start-up took from MemAvailable before plan() ran", ""});
    // Memory left unplanned for what the host loses between this write and the engine's own check (calibrated; counted as a
    // pageable consumer so it comes out of every limit the ledger checks).
    if (const Json* margin = calibrated(calibration, "host_ledger_margin.mib")) {
        li.pin_margin_bytes = host_bytes_mul(margin->get<uint64_t>(), kMiB, "host_ledger_margin MiB to bytes");
        li.consumers.push_back({"drift_margin", host_bytes_mul(margin->get<uint64_t>(), kMiB, "host_ledger_margin MiB to bytes"), Residence::pageable,
                                "calibration.host_ledger_margin.mib: what the host loses between the manifest write and the engine's check", ""});
    }
    li.checkpoints = {static_cast<uint64_t>(measured.plan.checkpoints.slot_bytes), static_cast<uint64_t>(measured.plan.checkpoints.floor_slots),
                      static_cast<uint64_t>(measured.plan.checkpoints.want_slots), measured.plan.checkpoints.from, "want", "plan"};
    if (const Json* share = calibrated(calibration, "checkpoint_share")) {
        li.checkpoints.share = share->get<std::string>();
        li.checkpoints.share_from = "calibration.checkpoint_share";
    }
    if (const Json* target = calibrated(calibration, "checkpoint_target_slots"))
        li.checkpoints.target_slots = target->get<uint64_t>();
    li.retention_keep = r.values.at("service").at("retention") == "keep";
    const v2::PlanHostKvTier& paged = measured.plan.host_kv_tier;
    const int64_t cached = card_cache_tokens(measured);
    if (paged.block_tokens > 0 && paged.slot_bytes > 0 && cached > 0)
        li.checkpoints.cache_vram_bytes = host_bytes_mul(static_cast<uint64_t>((cached + paged.block_tokens - 1) / paged.block_tokens),
                                                         static_cast<uint64_t>(paged.slot_bytes), "VRAM KV blocks x host bytes");
    return li;
}

/* Cap the pin limit at the live pinnable room, so what is planned is what can be pinned now. */
void cap_pin(LedgerInputs& li, std::optional<int64_t> live_pin_bytes) {
    Json& pin = li.host_facts.at("amdgpu_pin");
    if (live_pin_bytes && pin.at("loaded").get<bool>() && !pin.at("lifted").get<bool>())
        pin["cap_mib"] = std::min<uint64_t>(pin.at("cap_mib").get<uint64_t>(), static_cast<uint64_t>(*live_pin_bytes) / 1048576);
}

/* The ledger for a tier of the chosen size (resources.host.kv_mib): its checkpoint slots go to the manifest, the measurement
 * and the engine. */
Ledger store_ledger(const Resolved& r, const CachedPlan& measured, const Json& calibration, std::optional<int64_t> live_pin_bytes) {
    LedgerInputs li = ledger_inputs_of(r, measured, calibration);
    li.min_tier_bytes = static_cast<uint64_t>(measured.plan.host_kv_tier.slot_bytes);
    li.tier_target_bytes = host_bytes_mul(r.values.at("memory").at("host_kv_mib").get<uint64_t>(), uint64_t{1} << 20,
                                          "host KV target MiB to bytes");
    cap_pin(li, live_pin_bytes);
    return host_ledger(li);
}

/* The host KV tier's retention target in tokens: what `tier_mib` holds, including finished conversations. */
int64_t retention_tokens(const CachedPlan& measured, int64_t tier_mib, int64_t context) {
    const int64_t per_token = v2::host_kv_bytes_per_token(measured.plan, context);
    if (per_token <= 0) throw std::runtime_error("the measured plan has no KV bytes per token");
    if (tier_mib < 0) fail("host retention target MiB must be nonnegative");
    const uint64_t tokens = host_bytes_mul(static_cast<uint64_t>(tier_mib), 1048576,
                                          "host retention target MiB to bytes") / static_cast<uint64_t>(per_token);
    if (tokens > static_cast<uint64_t>(kWireUintMax)) fail("host retention target tokens overflow exact wire integer");
    return static_cast<int64_t>(tokens);
}

HostKvDemand host_kv_demand(const Resolved& r, const CachedPlan& measured, uint64_t slots) {
    const v2::PlanHostKvTier& tier = measured.plan.host_kv_tier;
    return {static_cast<uint64_t>(tier.slot_bytes), static_cast<uint64_t>(tier.block_tokens),
            measured.plan.checkpoints.slot_bytes ? slots : 0,
            r.values.at("service").at("max_context").get<uint64_t>(), static_cast<uint64_t>(card_cache_tokens(measured))};
}

/* memory.host_kv_mib expression: the tier's size (ledger.h, size_host_kv). The room is what the ledger leaves with the
 * checkpoint store at its want. Its amdgpu pin cap is what is free of it now, by the measure P1 and S8 admit against
 * (measure_live_room: the cap, as the engine's amdgpu_pin_cap states it, less every card's GTT use), so auto never asks
 * for a size they then refuse. The tier itself is not GTT: it counts against that cap as pinned host memory
 * (measured 2026-12-01: 98 GiB pinned showed as CPU-domain memory in drm fdinfo with GTT use 0, so ttm.pages_limit does
 * not bound it). */
HostKvSize measured_host_kv(const Resolved& r, const CachedPlan& measured, const Json& calibration,
                        std::optional<int64_t> live_pin_bytes) {
    LedgerInputs li = ledger_inputs_of(r, measured, calibration);
    if (!li.retention_keep) return {0, "off: service.retention = discard keeps no finished session"};
    const bool resumable = li.checkpoints.share == "resumable";
    if (!resumable) {
        li.checkpoints.share = "want";
        li.checkpoints.share_from = "memory.host_kv_mib expression";
    }
    const v2::PlanHostKvTier& tier = measured.plan.host_kv_tier;
    cap_pin(li, live_pin_bytes);
    li.min_tier_bytes = static_cast<uint64_t>(tier.slot_bytes);
    const auto demand = [&](uint64_t slots) { return host_kv_demand(r, measured, slots); };
    if (resumable) {
        // What the setting asks for before any room: the ledger sizes it together with the store.
        const HostKvSize wish = size_host_kv(demand(li.checkpoints.want_slots), static_cast<uint64_t>(kWireUintMax) / 1048576,
                                             r.host_kv_request, std::string(v2::kOwnerDefault_host_kv_auto));
        li.tier_target_bytes = host_bytes_mul(wish.mib, uint64_t{1} << 20, "host KV target MiB to bytes");
        li.split_tier = parse_host_kv_setting(r.host_kv_request).mode != HostKvSetting::Mode::fixed;
    }
    const Ledger ledger = host_ledger(li);
    HostKvSize size = size_host_kv(demand(ledger.checkpoint_slots), ledger.host_kv_mib, r.host_kv_request,
                                   std::string(v2::kOwnerDefault_host_kv_auto));
    // The limiting term, by name: it goes to the start-up line and the manifest's provenance.
    size.why += "; host room: " + ledger.explain.at("host_kv_why").get<std::string>() +
                "; system reserve " + std::to_string(li.reserve_mib) + " MiB (memory.host_system_reserve and calibration)";
    if (size.mib) {
        // As S8 will derive it from the retention target, so the manifest carries this very number.
        const int64_t context = r.values.at("service").at("max_context");
        const uint64_t bytes = host_bytes_mul(
            static_cast<uint64_t>(v2::host_kv_bytes_per_token(measured.plan, context)),
            static_cast<uint64_t>(retention_tokens(measured, static_cast<int64_t>(size.mib), context)),
            "host retention tokens x bytes_per_token");
        size.mib = bytes / 1048576 + (bytes % 1048576 != 0);
    }
    return size;
}

/* spec.resources.host: the values the launcher runs with, and the checkpoint slots the RSC03 host ledger plans for
 * them (measured consumers and checkpoint store from the plan, the calibrated share and host KV tier target). */
Json resources_of(const ManifestInputs& in, const Json& calibration) {
    const Json& mem = in.resolved.values.at("memory");
    Json host = {{"pool_mib", mem.at("host_pool_mib")}, {"kv_mib", mem.at("host_kv_mib")}, {"reserve_mib", mem.at("host_reserve_mib")}};
    // The engine checks the host copy of what it restores; with no tier there is nothing to check.
    if (mem.at("host_kv_mib").get<uint64_t>() > 0) host["kv_tier_verify"] = mem.at("kv_tier_verify");
    if (!in.measured) return host;   // no plan, no consumers to ledger: the checkpoint slots follow from the measured plan
    const Ledger ledger = store_ledger(in.resolved, in.measured->plan, calibration, in.live_pin_bytes);
    host["checkpoint_slots"] = ledger.checkpoint_slots;
    return host;
}

Json handoff_of(const Json& v, const Json& live_policy, uint64_t engine_resident_units) {
    const Json& h = v.at("handoff");
    const auto histogram = h.at("histogram").get<std::string>();
    const bool telemetry_on = !histogram.empty() && histogram != "off";
    Json out = {{"transport",
             {{"shm", h.at("shm")}, {"max_rows", h.at("max_rows")}, {"small_rows", h.at("small_rows")},
              {"skip_owned", h.at("skip_owned")}}},
            {"placement", {{"strategy", h.at("placement")}, {"heat_file", h.at("heat")}, {"heat_form", h.at("heat_form")}}},
            {"telemetry",
             {{"histogram_file", telemetry_on ? Json(histogram) : Json(nullptr)},
              {"period_s", telemetry_on ? h.at("histogram_period_s") : Json(0)}}},
            {"kernels", {{"moe_down_tile", h.at("moe_down_tile").get<bool>() ? 1 : 0}}}};
    if (engine_resident_units) out["placement"]["engine_resident_units"] = engine_resident_units;
    if (!live_policy.is_null()) out["placement"]["live_policy"] = live_policy;
    return out;
}

// The draft plan's devices: the engine TP cards and the selected helper cards, each with no settings. S10 resolves them.
Json draft_power_devices(const Resolved& r) {
    Json out = Json::array();
    for (const Json& bdf : r.values.at("layout").at("engine_cards"))
        out.push_back({{"role", "engine"}, {"bdf", bdf}, {"settings", Json::object()}});
    const Json& ph = r.manifest.at("process_helpers");
    for (size_t i = 0; i < ph.size(); ++i)
        out.push_back({{"role", "helper" + std::to_string(i)}, {"bdf", ph[i].at("bdf")}, {"settings", Json::object()}});
    return out;
}

Json engine_of(const Json& v) {
    const Json& e = v.at("engine");
    Json device = {{"gpus", v.at("layout").at("engine_cards")}};
    if (v.at("layout").contains("rank_devices")) device["rank_devices"] = v.at("layout").at("rank_devices");   // amendment 18
    if (e.contains("gpu_headroom_mib")) device["headroom_mib"] = e.at("gpu_headroom_mib");
    Json execution = {{"placement", e.at("placement")}, {"ngram_placement", e.at("ngram_placement")},
                      {"kv_cache_dtype", e.at("kv_cache_dtype")}, {"num_speculative_tokens", e.at("num_speculative_tokens")},
                      {"rope_scaling", e.at("rope_scaling")}, {"prefix_resume", e.at("prefix_resume")}};
    if (e.contains("tp_wire")) execution["tp_wire"] = e.at("tp_wire");
    if (e.contains("no_prefix_cache")) execution["no_prefix_cache"] = e.at("no_prefix_cache");
    Json out_engine = {{"device", device},
            {"runtime", {{"radiance_home", e.at("radiance_home")}, {"kernels", split(e.at("kernels"), ',')}}},
            {"server", {{"port", e.at("port")}}},
            {"scheduler", {{"tp", e.at("tp")}, {"max_num_batched_tokens", e.at("max_num_batched_tokens")},
                           {"checkpoint_interval", e.at("checkpoint_interval")}}},
            {"execution", execution}};
    // Amendment 13: the engine options with a field of their own, each section present only with the members that are set.
    for (const auto& o : engine_option_fields()) {
        if (!v.contains(o.section) || !v.at(o.section).contains(o.name)) continue;
        Json value = v.at(o.section).at(o.name);
        if (o.is_switch) value = "on";
        out_engine[o.section][o.name] = value;
    }
    return out_engine;
}

Json helpers_of(const Resolved& r) {
    Json out = Json::array();
    const Json& ph = r.manifest.at("process_helpers");
    for (size_t i = 0; i < ph.size(); ++i) {
        const Json& h = ph[i];
        out.push_back({{"role", "helper" + std::to_string(i)}, {"gpu", h.at("bdf")}, {"vram_budget_mib", h.at("budget_mib")},
                       {"plugins", h.at("plugins")}, {"formats", h.at("formats")},
                       {"tier", h.at("placement")}, {"share", h.at("share")}});
    }
    return out;
}

Json static_provenance(bool measured, bool engine_only) {
    Json p = Json::object();
    p[""] = record("schema_default", "serving contract v1", "policy", "exact");
    p["/spec/intent/model"] = record("detected", "native layout:engine.model", "policy", "exact");
    p["/spec/intent/layout"] = record("profile", "layout selection (layout definitions)", "policy", "exact");
    p["/spec/intent/service"] = record("profile", "session mode", "policy", "exact");
    p["/spec/intent/power"] = record("profile", "x-bigcherry.power.profile", "policy", "exact");
    p["/spec/facts"] = record("detected", "bc-serve detect: kfd+sysfs+proc+statvfs+cgroup", "fact", "exact");
    p["/spec/calibration"] = record("calibrated", "calibration seeds and cache selected by layout and objective", "tuned", "measured",
                                    Json::array({"/spec/intent/layout", "/spec/intent/service/objective"}));
    Json resource_inputs = Json::array({"/spec/facts/host", "/spec/calibration"});
    if (measured) resource_inputs.push_back("/spec/plan/engine_memory/expected");
    p["/spec/resources"] = record("derived", measured ? "RSC03 host ledger over the measured plan" : "resolver memory settings (no measured plan yet)",
                                  "derived", "estimate", resource_inputs);
    if (!engine_only) {
    p["/spec/handoff/transport/shm"] = record("derived", "launcher shared-memory name", "derived", "exact");
    p["/spec/handoff/transport"] = record("profile", "flashnext launcher transport literals (interim hand-picked tunables; RSC08: derive or calibrate)", "derived", "estimate");
    p["/spec/handoff/placement"] = record("derived", "layout and heat policy", "derived", "exact", Json::array({"/spec/intent/layout"}));
    p["/spec/handoff/telemetry"] = record("detected", "native layout:handoff", "policy", "exact");
    p["/spec/handoff/kernels"] = record("profile", "flashnext launcher kernel literals (interim hand-picked tunables; RSC08: derive or calibrate)", "derived", "estimate");
    }
    p["/spec/processes/engine/device"] = record("derived", "layout engine card", "derived", "exact", Json::array({"/spec/facts/gpus", "/spec/intent/layout"}));
    p["/spec/processes/engine/runtime"] = record("detected", "native layout:engine runtime; architecture catalogue", "policy", "exact");
    p["/spec/processes/engine/server"] = record("detected", "native layout:engine port", "policy", "exact");
    p["/spec/processes/engine/scheduler"] = record("profile", "bc-serve resolver defaults and serving intent (interim)", "derived", "estimate", Json::array({"/spec/intent/service"}));
    p["/spec/processes/engine/execution"] = record("profile", "serving profile", "policy", "exact");
    if (!engine_only)
        p["/spec/processes/helper_common"] = record("profile", "data/helper_profile.yaml (the release's helper settings)", "policy", "exact");
    p["/spec/processes/helpers"] = record("derived", "archs.yaml, layout and budget derivation", "derived", "estimate",
                                          Json::array({"/spec/facts/gpus", "/spec/intent/layout", "/spec/calibration"}));
    p["/spec/plan"] = record("derived", "bc::experts owner selection and the rad0011 measured plan", "derived", "estimate",
                             Json::array({"/spec/intent", "/spec/facts", "/spec/calibration"}));
    return p;
}

/* resolver key -> the manifest leaf it becomes. Only these leaves can carry a resolved origin of their own. */
const std::map<std::string, std::string>& leaf_of_key() {
    static std::map<std::string, std::string> m = {
        {"engine.model", "/spec/intent/model"}, {"layout.name", "/spec/intent/layout"},
        {"service.objective", "/spec/intent/service/objective"}, {"service.max_sessions", "/spec/intent/service/max_sessions"},
        {"service.max_context", "/spec/intent/service/max_context_tokens"}, {"service.retention", "/spec/intent/service/retention"},
        {"service.quality", "/spec/intent/service/quality"},
        {"engine.radiance_home", "/spec/processes/engine/runtime/radiance_home"}, {"engine.kernels", "/spec/processes/engine/runtime/kernels"},
        {"engine.port", "/spec/processes/engine/server/port"}, {"engine.tp", "/spec/processes/engine/scheduler/tp"},
        {"engine.max_num_batched_tokens", "/spec/processes/engine/scheduler/max_num_batched_tokens"},
        {"engine.checkpoint_interval", "/spec/processes/engine/scheduler/checkpoint_interval"},
        {"engine.placement", "/spec/processes/engine/execution/placement"}, {"engine.ngram_placement", "/spec/processes/engine/execution/ngram_placement"},
        {"engine.kv_cache_dtype", "/spec/processes/engine/execution/kv_cache_dtype"},
        {"engine.num_speculative_tokens", "/spec/processes/engine/execution/num_speculative_tokens"},
        {"engine.rope_scaling", "/spec/processes/engine/execution/rope_scaling"}, {"engine.prefix_resume", "/spec/processes/engine/execution/prefix_resume"},
        {"engine.tp_wire", "/spec/processes/engine/execution/tp_wire"},
        {"engine.no_prefix_cache", "/spec/processes/engine/execution/no_prefix_cache"},
        {"engine.gpu_headroom_mib", "/spec/processes/engine/device/headroom_mib"},
        {"memory.host_pool_mib", "/spec/resources/host/pool_mib"}, {"memory.host_kv_mib", "/spec/resources/host/kv_mib"},
        {"memory.host_reserve_mib", "/spec/resources/host/reserve_mib"},
        {"handoff.shm", "/spec/handoff/transport/shm"}, {"handoff.max_rows", "/spec/handoff/transport/max_rows"},
        {"handoff.small_rows", "/spec/handoff/transport/small_rows"},
        {"handoff.skip_owned", "/spec/handoff/transport/skip_owned"}, {"handoff.moe_down_tile", "/spec/handoff/kernels/moe_down_tile"},
        {"handoff.histogram", "/spec/handoff/telemetry/histogram_file"}, {"handoff.histogram_period_s", "/spec/handoff/telemetry/period_s"},
        {"handoff.placement", "/spec/handoff/placement/strategy"}, {"handoff.heat", "/spec/handoff/placement/heat_file"},
        {"handoff.small_lanes", "/spec/processes/helper_common/lanes/small_lanes"},
        {"helper.combine", "/spec/processes/helper_common/combine/enabled"},
        {"helper.combine_min_rows", "/spec/processes/helper_common/combine/min_rows"},
        {"helper.combine_threads", "/spec/processes/helper_common/combine/threads"},
        {"helper.power_save", "/spec/processes/helper_common/runtime/power_save"},
        {"handoff.prequeue", "/spec/processes/helper_common/runtime/prequeue"},
        {"helper.run", "/spec/processes/helper_common/runtime/run"},
    };
    static const bool extended = [] {
        for (const auto& o : engine_option_fields()) m.emplace(o.key, o.path);
        return true;
    }();
    (void)extended;
    return m;
}

/* The record at the nearest ancestor of `pointer` in `p` (the class and confidence its leaves already have). */
const Json* covering(const Json& p, std::string pointer) {
    while (true) {
        if (p.contains(pointer)) return &p.at(pointer);
        if (pointer.empty()) return nullptr;
        pointer.erase(pointer.find_last_of('/'));
    }
}

/* Records for the manifest: the static records say how each section is produced; a leaf with an explicit layout or session value gets its own record from Resolved::provenance, so an override is never filed under the
 * section's default origin. Class stays the class the leaf has at its position (the covering record's). */
Json provenance_of(const ManifestInputs& in, const Json& derived_policy_provenance, bool engine_only) {
    const Resolved& r = in.resolved;
    Json p = static_provenance(in.measured.has_value(), engine_only);
    if (!in.live_policy.is_null())
        p["/spec/handoff/placement/live_policy"] =
            record("cli", in.live_policy_from.c_str(), "policy", "exact", Json::array({"/spec/intent/layout"}));
    for (auto it = derived_policy_provenance.begin(); it != derived_policy_provenance.end(); ++it)
        p[it.key()] = it.value();
    if (!in.experiment.is_null())
        p["/spec/experiment"] = record("experiment", in.experiment_from.c_str(), "diagnostic", "exact",
                                       Json::array({engine_only ? "/spec/intent/layout" : "/spec/processes/helper_common"}));
    for (const auto& [key, pointer] : leaf_of_key()) {
        if (!r.provenance.contains(key)) continue;
        if (engine_only && (pointer.rfind("/spec/handoff", 0) == 0 || pointer.rfind("/spec/processes/helper_common", 0) == 0)) continue;
        const Json& rp = r.provenance.at(key);
        const std::string origin = rp.at("origin").get<std::string>();
        if (origin != "cli" && origin != "profile" && origin != "native") continue;
        const Json* base = covering(p, pointer);
        if (!base) continue;
        p[pointer] = record(origin == "native" ? "detected" : origin.c_str(),
                            rp.at("source").get<std::string>().c_str(),
                            base->at("class").get<std::string>().c_str(), "exact",
                            origin == "native" ? Json::array({"/spec/native_config"}) : Json::array());
    }
    return p;
}

v2::Manifest checked_decode(const Json& doc, const char* step) {
    v2::Manifest m;
    if (const v2::Status e = v2::decode(doc, "", &m))
        fail(std::string(step) + ": " + (e->path.empty() ? std::string() : e->path + ": ") + e->message);
    return m;
}

std::string sha_hex_of_zero() { return std::string(64, '0'); }
}  // namespace

Json host_ledger_margin(const Resolved& r, const fs::path& calibration_cache) {
    for (const Json& e : calibration_entries(r, calibration_cache))
        if (e.at("key") == "host_ledger_margin.mib")
            return {{"key", "host_ledger_margin.mib"}, {"source", e.at("source")}, {"evidence", e.at("evidence")},
                    {"mib", e.at("value")}};
    fail("the calibration has no host_ledger_margin.mib for this layout and objective");
}

nlohmann::json helper_common_settings(const nlohmann::json& values) { return helper_common(values); }

int64_t expert_bytes_outside(const bc::experts::Container& model, const std::set<std::pair<uint32_t, uint32_t>>& held) {
    int64_t bytes = 0;
    for (uint32_t l = 0; l < model.layers; ++l)
        for (uint32_t e = 0; e < model.experts; ++e) {
            const bool gate = model.weight(l, e, 0) != nullptr;
            const bool down = model.weight(l, e, 1) != nullptr;
            if (!gate && !down) continue;
            if (gate != down) throw std::runtime_error("expert missing a weight slot");
            const int64_t count = bc::experts::canonical_expert_bytes(model, l, e);
            if (count <= 0) throw std::runtime_error("expert missing complete plane sizes");
            if (held.count({l, e})) continue;
            if (count > std::numeric_limits<int64_t>::max() - bytes) throw std::runtime_error("unowned expert bytes overflow");
            bytes += count;
        }
    return bytes;
}

std::string new_instance_id() {
    std::string id = slurp("/proc/sys/kernel/random/uuid");
    while (!id.empty() && (id.back() == '\n' || id.back() == ' ')) id.pop_back();
    if (id.size() != 36) fail("the kernel gave no UUID");
    return id;
}

std::string file_sha256(const fs::path& file) { return sha256_hex(slurp(file)); }

/* The route histogram is on only when something consumes it. A session derives heat.live when no layer, profile or CLI
 * states a histogram (serving.cpp), before anyone knows whether the live policy or the auto-calibration will exist; both
 * are decided from the measured plan. With neither, the derived histogram has no reader, and keeping it only adds
 * counting work to every layer. An explicit path, or "off", is never touched. A layout that turns auto-calibration on
 * after a start gets its histogram at the next start (the manifest is written again then). */
bool drop_unconsumed_histogram(Json& spec, Json& derived_provenance, const Json& resolved_provenance, bool live_policy) {
    if (live_policy || spec.at("handoff").at("placement").contains("live_calibration")) return false;
    if (!resolved_provenance.contains("handoff.histogram") ||
        resolved_provenance.at("handoff.histogram").value("origin", "") != "derived" ||
        spec.at("handoff").at("telemetry").at("histogram_file").is_null())
        return false;
    spec["handoff"]["telemetry"] = {{"histogram_file", nullptr}, {"period_s", 0}};
    derived_provenance["/spec/handoff/telemetry"] =
        record("derived", "histogram dropped: nothing consumes it (no live policy, no auto-calibration)", "policy", "exact",
               Json::array({"/spec/handoff/placement"}));
    return true;
}

// One implementation for the full manifest and for the owner map alone. `owner_map_out` non-null stops right after the shared planner
// has written its answer into the document (the planner reads only the declared placement and helper settings, so nothing derived
// after it, the live policy, the histogram, S10 and the read-back, can change it) and returns that block.
static BuiltManifest build_document(const ManifestInputs& in, OwnerPlan* owner_map_out, bool describe_placement = false) {
    if (!in.native_config)
        fail("the serving manifest requires an admitted native fleet YAML snapshot");
    if (in.measured) {
        const auto& key = in.measured->key_inputs;
        if (!key.is_object() || !in.measured->plan.owner || in.engine_binary.empty())
            fail("the native measured plan is missing its exact key or owner measurement receipt");
        const std::string model_id = container_identity(in.resolved.values.at("engine").at("model").get<std::string>());
        const fs::path home = in.resolved.values.at("engine").at("radiance_home").get<std::string>();
        Json key_values = in.resolved.values;
        if (in.key_max_model_len) key_values["engine"]["max_model_len"] = *in.key_max_model_len;
        const Json expected = plan_key_inputs(key_values, in.resolved.facts,
                                              model_id, in.plan_engine_args, *in.native_config);
        if (key != expected)
            fail("the measured plan key differs from the resolved native YAML, root or ordered device identity");
        if (in.measured->plan.key != plan_key(key))
            fail("the cached native measured plan key does not match its key inputs");
    }

    const Json& values = in.resolved.values;
    const Json calibration = calibration_entries(in.resolved, in.calibration_cache, true);
    const std::string model = values.at("engine").at("model");
    if (!in.live_policy.is_null() && in.profile != "lab")
        fail("--live-policy is an explicit lab-only override; production derives from calibration");
    const bool engine_only = in.resolved.manifest.at("process_helpers").empty();   // contract amendment 12
    // The expert container is read only to place experts on helpers. An engine-only configuration places none, so a dense
    // model (no routed experts, which Container::open refuses) is a valid engine-only model.
    bc::experts::Container container;
    const bool split_stated = values.contains("tuning") && values.at("tuning").contains("expert_split");
    if ((!engine_only || split_stated) && !container.open(model.c_str())) fail("cannot open the model container " + model);
    if (split_stated) {   // an explicit whole-expert split is checked against the container here, not after the engine loads
        const std::string list = values.at("tuning").at("expert_split");
        const std::string why = bc::serving::expert_split_refusal(list, values.at("engine").at("tp"), container.experts);
        if (!why.empty()) fail("expert-split: " + why);
    }
    if (engine_only && (!in.live_policy.is_null() || (!in.experiment.is_null() && in.experiment.contains("shape"))))
        fail("an engine-only configuration has no helpers: no live placement policy or helper shape applies");
    Json live_policy = in.live_policy;
    Json derived_provenance = Json::object();


    Json spec = {{"intent",
                  {{"model", model}, {"layout", values.at("layout").at("name")},
                   {"power", {{"profile", in.s10.power_profile}, {"role_overrides", Json::object()}}},
                   {"service",
                    {{"profile", in.profile}, {"objective", values.at("service").at("objective")},
                     {"max_sessions", values.at("service").at("max_sessions")},
                     {"max_context_tokens", values.at("service").at("max_context")},
                     {"retention", values.at("service").at("retention")}, {"quality", values.at("service").at("quality")}}}}},
                 {"facts", facts_of(in.resolved.facts)},
                 {"calibration", calibration},
                 {"resources", {{"host", resources_of(in, calibration)}}},
                 {"processes", {{"engine", engine_of(values)}, {"helpers", helpers_of(in.resolved)}}},
                 {"plan", {{"state", in.measured ? "measured" : "unmeasured"},
                           // S10 replaces this draft plan with the resolved one before the document is written.
                           {"power", {{"mode", "observe"}, {"profile", in.s10.power_profile},
                                      {"profile_digest", "sha256:" + sha_hex_of_zero()}, {"devices", draft_power_devices(in.resolved)},
                                      {"cpu", {{"settings", Json::object()}}}}},
                           {"owner_map", {{"owner_map_sha256", sha_hex_of_zero()}, {"helpers", Json::array()}}}}}};
    if (in.measured) {
        if (!in.s10.p1_record.is_object() || !in.s10.p1_record.contains("resource_inputs"))
            fail("a measured manifest needs the native P1 measurement record (--p1-record)");
        spec["plan"]["resource_inputs"] = in.s10.p1_record.at("resource_inputs");
    }
    if (!engine_only) {
        spec["handoff"] = handoff_of(values, live_policy, in.engine_resident_units);
        // S10 decides the live policy at startup (live_policy_state); the draft carries a placeholder decision.
        spec["handoff"]["placement"]["live_policy_state"] = {
            {"requested", "off"}, {"configured", false}, {"reason_code", "draft"}, {"reason_detail", "draft"},
            {"calibration_key", ""}, {"record_identity", ""}, {"effect_gate", false}, {"histogram_period_s", 0},
            {"cadence_ns", 0}, {"max_heat_age_ns", 0}};
        spec["processes"]["helper_common"] = helper_common(values);
    }
    if (in.measured)
        spec["plan"]["engine_memory"] = {{"cache_version", 1}, {"cache_key", sha_hex_of_zero()},
                                         {"model_identity", in.measured->key_inputs.at("model")},
                                         // a record: which build measured
                                         {"engine_identity", engine_identity(in.engine_binary,
                                              in.resolved.values.at("engine").at("radiance_home").get<std::string>())},
                                         {"expected", in.measured->plan.plan_json}};
    // A trace-only lab experiment changes no calibrated quantities: derive
    // from the identical narrow production key and strict record checks.
    // All other lab experiments remain excluded from implicit activation.
    if (!owner_map_out && live_policy.is_null() && !engine_only &&
        (in.profile == "production" ||
         (in.profile == "lab" && lab_lane_trace_only(in.experiment)))) {
        std::string skipped_reason;
        const auto derived = derive_manifest_live_policy(in, container, spec, &skipped_reason);
        // Live expert moves are off unless the config turns them on (handoff.live_moves): with them the helper does not
        // prequeue, which about doubled the Flash-Next decode step. `calibrate` still applies an existing record.
        const bool apply = live_moves_on(in.resolved) || in.auto_calibrate;
        if (derived && apply) {
            live_policy = derived->policy;
            spec["handoff"]["placement"]["live_policy"] = live_policy;
            derived_provenance = derived->provenance;
            if (!derived->note.empty()) std::fprintf(stderr, "%s\n", derived->note.c_str());
        } else if (!apply) {
            if (derived)
                std::fprintf(stderr, "live moves are off: the matching live-placement record in %s is kept and not applied "
                             "(x-bigcherry.handoff.live_moves: on applies it)\n", in.calibration_cache.string().c_str());
            if (in.measured)   // as a skipped derivation is recorded: the unmeasured draft carries no reason
                derived_provenance["/spec/handoff/placement"] =
                    record("derived", "live policy disabled: handoff.live_moves is off",
                           "derived", "measured", Json::array({"/spec/calibration"}));
        } else if (!skipped_reason.empty()) {
            std::fprintf(stderr, "live policy calibration skipped: %s; serving without live_policy\n", skipped_reason.c_str());
            derived_provenance["/spec/handoff/placement"] =
                record("derived", ("live policy disabled: " + skipped_reason).c_str(),
                       "derived", "measured", Json::array({"/spec/calibration"}));
        }
        if (!derived && in.auto_calibrate) {
            std::string why;
            if (const auto block = derive_manifest_live_calibration(in, spec, &why)) {
                spec["handoff"]["placement"]["live_calibration"] = *block;
                derived_provenance["/spec/handoff/placement/live_calibration"] =
                    record("derived", "declared calibration objectives (calibration.yaml) and the heat period; nothing measured",
                           "derived", "exact", Json::array({"/spec/calibration", "/spec/handoff/telemetry/period_s"}));
            } else if (!why.empty()) {
                std::fprintf(stderr, "live policy auto-calibration not started: %s\n", why.c_str());
            }
        }
    }

    // RSC56: what "auto" gave, or why it kept one lane.
    if (!owner_map_out && !engine_only && in.resolved.provenance.contains("handoff.small_lanes")) {
        const std::string by = in.resolved.provenance.at("handoff.small_lanes").value("source", std::string());
        if (by.rfind("auto:", 0) == 0) std::fprintf(stderr, "bc-serve: small_lanes %s\n", by.c_str());
    }

    if (!owner_map_out && !engine_only && in.measured)
        drop_unconsumed_histogram(spec, derived_provenance, in.resolved.provenance,
                                  !live_policy.is_null() || learned_placement_on(in.resolved));

    if (!in.experiment.is_null()) {
        if (in.profile != "lab") fail("an experiment needs the lab profile");
        spec["experiment"] = in.experiment;
    }
    Json provenance = provenance_of(in, derived_provenance, engine_only);
    if (in.native_config && in.measured && in.resolved.provenance.contains("engine.ngram_placement") &&
        in.resolved.provenance.at("engine.ngram_placement").value("origin", "") == "derived")
        provenance["/spec/processes/engine/execution/ngram_placement"] =
            record("derived", "native --plan-memory resolved n-gram tier (rad0011 rank receipt)",
                   "policy", "measured", Json::array({"/spec/plan/engine_memory/expected",
                                                     "/spec/native_config"}));
    if (in.native_config) {
        spec["native_config"] = in.native_config->manifest_field();
        provenance["/spec/native_config"] = record("detected", "admitted native fleet YAML", "fact", "exact");
    }
    Json doc = {{"apiVersion", v2::kApiVersion}, {"kind", v2::kKind},
                {"metadata",
                 {{"instance_id", in.instance_id}, {"producer", {{"name", "bc-serve"}, {"build_sha256", in.producer_sha256}}},
                  {"contract_version", v2::kContractVersion}, {"content_digest", "sha256:" + sha_hex_of_zero()}}},
                {"spec", std::move(spec)}, {"provenance", std::move(provenance)}};

    uint64_t routed_experts = 0, helper_experts = 0, required_local_experts = 0;
    std::optional<int64_t> unowned_bytes;
    // The owner map is the planner's answer for the placement this very document declares: decode a draft with an empty
    // map, ask the shared planner (the policies come from the draft), write its sets and digests into the document.
    if (engine_only) {
        doc["spec"]["plan"]["owner_map"] = {{"owner_map_sha256", sha256_hex("")}, {"helpers", Json::array()}};
    } else {
        const std::size_t helper_count = doc.at("spec").at("processes").at("helpers").size();
        Json draft = doc;
        Json empty = Json::array();
        for (std::size_t i = 0; i < helper_count; ++i)
            empty.push_back({{"owned_sha256", sha_hex_of_zero()}, {"count", 0}, {"bytes", 0}, {"experts", Json::array()}});
        draft["spec"]["plan"]["owner_map"]["helpers"] = empty;
        const v2::Manifest m = checked_decode(draft, "draft manifest");
        // A derived budget (RAD49) was sized for the helper_common lanes and power save (worker_footprint.h). An experiment
        // that patches either for a helper would make that helper's lanes differ from the footprint its budget leaves room for,
        // so it needs the layout's explicit budgets.
        if (in.resolved.provenance.contains("memory.helper_budgets_mib") &&
            in.resolved.provenance.at("memory.helper_budgets_mib").at("origin") == "derived" && m.spec.processes.helper_common)
            for (std::size_t i = 0; i < helper_count; ++i) {
                const auto eff = v2::effective_helper_settings(m, i);
                const auto& common = *m.spec.processes.helper_common;
                if (eff.lanes.small_lanes != common.lanes.small_lanes || eff.runtime.power_save != common.runtime.power_save)
                    fail("helper " + std::to_string(i) + ": an experiment changes its small lanes or power save, but its budget "
                         "is derived from the helper_common lanes; give the layout's helpers budget-mib for such an experiment");
            }
        bc::experts::OwnerMap planned;
        std::string why;
        if (!bc::experts::plan_owners(container, owner_policies(m), helper_archs(m), helper_budgets(m), &planned, &why))
            throw OwnerPlanRefused("the declared placement cannot be planned for this model: " + why);
        routed_experts = planned.routed;
        required_local_experts = planned.required_local;
        helper_experts = planned.routed - planned.unowned.size();
        std::set<std::pair<uint32_t, uint32_t>> held;
        for (const auto& helper : planned.helpers)
            for (auto [l, e] : helper.expert) held.insert({static_cast<uint32_t>(l), static_cast<uint32_t>(e)});
        // Only the first pool is predicted from it (RSC51): a model it cannot be counted for predicts nothing.
        try { unowned_bytes = expert_bytes_outside(container, held); } catch (const std::runtime_error&) {}
        Json helpers = Json::array();
        std::string all;
        for (std::size_t i = 0; i < planned.helpers.size(); ++i) {
            Json experts = Json::array();
            std::vector<std::array<int64_t, 2>> pairs;
            for (auto [l, e] : planned.helpers[i].expert) {
                experts.push_back(Json::array({l, e}));
                pairs.push_back({static_cast<int64_t>(l), static_cast<int64_t>(e)});
            }
            const std::string segment = v2::owner_segment(i, pairs);
            all += segment;
            helpers.push_back({{"owned_sha256", sha256_hex(segment)}, {"count", experts.size()},
                               {"bytes", planned.helpers[i].bytes}, {"experts", experts}});
        }
        doc["spec"]["plan"]["owner_map"] = {{"owner_map_sha256", sha256_hex(all)}, {"helpers", helpers}};
    }
    if (owner_map_out) {
        // The same strict decode and planner agreement the full path ends with, on the document as far as it goes.
        const v2::Manifest planned_for = checked_decode(doc, "owner-planned manifest");
        if (const v2::Status e = verify_owner_map(planned_for, container)) fail(v2::render_human("bc-serve", *e));
        owner_map_out->owner_map = doc.at("spec").at("plan").at("owner_map");
        if (describe_placement) owner_map_out->placement = expert_placement(doc.at("spec"));
        for (std::size_t i = 0; i < doc.at("spec").at("processes").at("helpers").size(); ++i)
            owner_map_out->helper_settings.push_back(v2::effective_helper_settings(planned_for, i));
        return {};
    }
    // The plan cache key follows from the document (spec section 5.1), so it is computed last but one; the digest last.
    if (in.measured)
        doc["spec"]["plan"]["engine_memory"]["cache_key"] = v2::plan_cache_key(checked_decode(doc, "manifest with its owner map"));
    // S10: the power plan, the S8 resource ledger and handoff (measured manifests), the live-policy startup decision.
    const v2::Manifest draft = checked_decode(doc, "manifest draft");
    auto s10_in = v2::s10_inputs(draft, in.resolved, in.s10);
    if (!s10_in) fail(v2::render_human("bc-serve", s10_in.error()));
    auto resolved = v2::resolve_s10(draft, s10_in.value());
    if (!resolved) fail(v2::render_human("bc-serve", resolved.error()));
    // The plan cache key follows from the document (spec section 5.1): S10 changed the budgets and the host ledger it covers.
    if (resolved.value().spec.plan.engine_memory)
        resolved.value().spec.plan.engine_memory->cache_key = v2::plan_cache_key(resolved.value());
    auto written = v2::write_s10(resolved.value());
    if (!written) fail(v2::render_human("bc-serve", written.error()));
    BuiltManifest out;
    out.document = Json::parse(written.value());
    out.text = out.document.dump(2) + "\n";
    out.routed_experts = routed_experts;
    out.helper_experts = helper_experts;
    out.required_local_experts = required_local_experts;
    out.unowned_expert_bytes = unowned_bytes;
    out.digest = out.document.at("metadata").at("content_digest").get<std::string>();
    // The gate: what a consumer will do with these bytes.
    v2::Result<v2::Manifest> back = v2::read_manifest(out.text, "the manifest bc-serve built",
                                                      in.measured ? v2::PlanUse::serving : v2::PlanUse::measuring);
    if (!back.ok()) fail(v2::render_human("bc-serve", back.error()));
    if (const v2::Status e = verify_owner_map(back.value(), container)) fail(v2::render_human("bc-serve", *e));
    return out;
}

BuiltManifest build_manifest(const ManifestInputs& in) { return build_document(in, nullptr); }

OwnerPlan plan_owner_map(const ManifestInputs& in, bool describe_placement) {
    OwnerPlan plan;
    (void)build_document(in, &plan, describe_placement);
    return plan;
}

NativeWriterOutcome write_native_manifest(const NativeWriterRequest& request) {
    NativeWriterOutcome outcome;
    v2::WriterInputs s10;
    s10.power_profile = request.power_profile;
    s10.power_rules = request.power_rules;
    s10.power_apply = request.power_apply;
    s10.power_evidence = request.power_evidence;
    s10.now_unix_s = static_cast<int64_t>(std::time(nullptr));
    s10.calibration_records = request.calibration_records;
    Options opts = request.options;
    opts.inspected = request.inspected;
    const auto facts = detect(opts.sys_root);
    NativeEngineSettings settings = request.settings;
    Resolved r = resolve(opts, facts, &settings);
    const auto& v = r.values;
    const fs::path home = v.at("engine").at("radiance_home").get<std::string>();
    ManifestInputs in;
    in.resolved = r;
    if (!request.snapshot) throw std::runtime_error("native manifest writer: no admitted YAML snapshot");
    in.native_config = *request.snapshot;
    in.engine_binary = request.engine_binary;
    in.engine_resident_units = request.engine_resident_units;
    in.plan_engine_args = request.plan_extra;
    const std::string model = v.at("engine").at("model").get<std::string>();
    in.instance_id = new_instance_id();
    in.producer_sha256 = request.producer_sha256;
    in.calibration_cache = opts.calibration_cache;
    in.calibration_refusal = opts.calibration_refusal;
    in.profile = request.lab_profile ? "lab" : "production";
    if (request.unmeasured) {
        if (!request.expected_plan_key.empty()) {
            const Json effective_key = plan_key_inputs(v, facts, container_identity(model),
                                                       request.plan_extra,
                                                       *request.snapshot);
            if (plan_key(effective_key) != request.expected_plan_key)
                throw std::runtime_error("the effective measuring-manifest inputs differ from the session's frozen plan key");
        }
        // Fixed targets also need measured room before allocation. The measuring start
        // only needs tier staging enabled, regardless of the eventual requested amount.
        if (v.at("memory").at("host_kv_mib").get<uint64_t>() > 0) {
            Options probe = opts;
            probe.decisions.emplace_back("memory.host_kv_mib", kHostKvProbeMib);
            in.resolved = resolve(probe, facts, &settings);
            in.resolved.provenance["memory.host_kv_mib"]["source"] =
                "measuring-start staging probe; final fixed/expression target is capped after measurement";
        }
        in.s10 = s10;
        in.live_policy = request.live_policy;
        in.live_policy_from = request.live_policy_from;
        in.experiment = request.experiment;
        in.experiment_from = request.experiment_from;
        outcome.built = build_manifest(in);
        outcome.notes = "live policy: unmeasured; calibration not available \n";
        // For the first pool only (RSC51): a calibration without the margin predicts nothing and fails nothing here.
        try {
            outcome.host_margin_mib = host_ledger_margin(in.resolved, opts.calibration_cache).at("mib").get<int64_t>();
        } catch (const std::exception&) {}
        return outcome;
    }
    const auto key_inputs = plan_key_inputs(v, facts, container_identity(model),
                                                       request.plan_extra,
                                            *request.snapshot);
    // A v3 owner pins the same native key at draft, measurement and measured-cache read. Check it before touching or
    // publishing any cache entry so a changed resolver input cannot reuse the attempt.
    if (!request.expected_plan_key.empty() && plan_key(key_inputs) != request.expected_plan_key)
        throw std::runtime_error("the effective measured-manifest inputs differ from the session's frozen plan key");
    auto plan = plan_cache_lookup(request.plan_cache, key_inputs);
    if (!plan) {
        outcome.kind = NativeWriterOutcome::Kind::cache_miss;
        outcome.plan_key = plan_key(key_inputs);
        return outcome;
    }
    if (!settings.max_context) {
        // No max-model-len in the YAML: the measured engine's length, before anything is sized by it. The plan key was
        // taken from the authored state above, so it does not carry this value (RSC42).
        const auto selected = v.at("layout").at("engine_cards").get<std::vector<std::string>>();
        const auto ranks = decode_engine_rank_demand(plan->rank_demand, selected, "context length receipt");
        if (!ranks.context_tokens)
            throw std::runtime_error("max-model-len is not stated and the engine's measuring start reported no context "
                                     "length: state max-model-len");
        settings.max_context = *ranks.context_tokens;
        in.key_max_model_len = v.at("engine").at("max_model_len").get<uint32_t>();
        r = resolve(opts, facts, &settings);
        r.provenance["service.max_context"] = Json{{"origin", "derived"},
                                                   {"source", "rad0011 measured context length"},
                                                   {"lifecycle", "startup-only"}};
        r.manifest["provenance"] = r.provenance;
        r.hash = sha256_hex(r.manifest.dump());
        in.resolved = r;
    }
    // One live reading of the pinnable room for this write: the pool, the tier, the store and the check all use it.
    std::optional<int64_t> live_pin_read;
    const auto live_pin = [&]() -> std::optional<int64_t> {
        if (!live_pin_read) {
            const auto live = v2::measure_live_room(r.facts, opts.sys_root,
                r.values.at("layout").at("engine_cards").get<std::vector<std::string>>());
            if (!live.ok()) fail(v2::render_human("live pinned room", live.error()));
            live_pin_read = live.value().pin_available_bytes;
        }
        return live_pin_read;
    };
    const auto pool_room = [](const LedgerInputs& requested, int64_t pin_bytes) {
        // Reserve fixed consumers and the checkpoint floor before the pool.
        // The current KV tier was fitted to a provisional pool. Remeasurement
        // sizes KV and optional checkpoint slots after the pool settles.
        auto ledger = requested;
        for (auto& c : ledger.consumers)
            if (c.name == "host_pool") c.bytes = 0;
        ledger.checkpoints.share = "floor";
        ledger.retention_keep = false;
        auto& pin = ledger.host_facts.at("amdgpu_pin");
        if (pin.at("loaded").get<bool>() && !pin.at("lifted").get<bool>())
            pin["cap_mib"] = std::min<uint64_t>(pin.at("cap_mib").get<uint64_t>(),
                static_cast<uint64_t>(pin_bytes) / 1048576);
        return host_ledger(ledger).pinned_room_bytes;
    };
    if (request.host_pool_limit_mib) {
        // A later measurement can hold more startup memory. Keep the cap if
        // it fits, even if more room appeared. Check before KV sizing, which
        // would otherwise refuse the overfull pool before it could shrink.
        const auto ledger = ledger_inputs_of(r, *plan, calibration_entries(r, opts.calibration_cache));
        const auto available = pool_room(ledger, *live_pin());
        const int64_t ranks = r.values.at("engine").at("tp").get<int64_t>();
        if (ranks <= 0) throw std::runtime_error("the host pool needs a positive rank count");
        const int64_t fits = static_cast<int64_t>(available / 1048576 / ranks);
        if (fits < plan->plan.host_pool_mib) {
            const auto need = v2::minimum_host_pool_mib(plan->plan, *request.host_pool_limit_mib);
            if (!need) throw std::runtime_error("invalid measured expert bytes for host pool");
            const auto shortage = "host pool per rank (MiB) measured=" + std::to_string(plan->plan.host_pool_mib)
                + " required=" + std::to_string(*need) + " available=" + std::to_string(fits)
                + " shortfall=" + std::to_string(plan->plan.host_pool_mib - fits);
            if (fits < *need || !request.allow_pool_retry) throw HostPoolShortage(shortage);
            outcome.kind = NativeWriterOutcome::Kind::host_pool_change;
            outcome.host_pool_limit_mib = outcome.derived_pool_mib = fits;
            outcome.notes = shortage + ", measuring with the lower ceiling\n";
            return outcome;
        }
    }
    std::string host_kv_choice;
    if (r.host_kv_unstated) {
        const uint64_t fixed = r.host_kv_request.get<uint64_t>();   // the schema default
        r.host_kv_request = unstated_host_kv(host_kv_demand(r, *plan, 0), fixed, std::string(v2::kOwnerDefault_host_kv_auto));
        const bool automatic = r.host_kv_request.is_string();
        // From here auto is what a config that states auto has, the measuring start's probe tier included.
        if (automatic) r.values["memory"]["host_kv_mib"] = kHostKvProbeMib;
        host_kv_choice = "bc-serve: host KV tier not stated: " +
                         (automatic ? "1.5x the card cache is more than " + std::to_string(fixed) + " MiB, so auto\n"
                                    : std::to_string(fixed) + " MiB, which 1.5x the card cache does not exceed\n");
        outcome.notes += host_kv_choice;
    }
    if (r.values.at("memory").at("host_kv_mib").get<uint64_t>() > 0) {
        // Every positive setting is sized/capped here before P1. One numeric allocation reaches
        // retention, manifest and engine admission; explicit zero remains off.
        const HostKvSize size =
            measured_host_kv(r, *plan, calibration_entries(r, opts.calibration_cache), live_pin());
        const std::string line = "host KV tier (" + r.host_kv_request.dump() + "): " + std::to_string(size.mib) + " MiB, " + size.why;
        if (!size.mib) {
            // The cached plan reserved the tier's VRAM staging; an engine without a tier does not, so it is measured
            // again without one.
            outcome.kind = NativeWriterOutcome::Kind::host_kv_off;
            outcome.notes = host_kv_choice + "bc-serve: " + line + "; measuring without a host tier\n";
            return outcome;
        }
        opts.decisions.emplace_back("memory.host_kv_mib", size.mib);
        r = resolve(opts, facts, &settings);
        r.provenance["memory.host_kv_mib"] =
            Json{{"origin", "derived"}, {"source", line}, {"lifecycle", "startup-only"}};
        r.manifest["provenance"] = r.provenance;
        r.hash = sha256_hex(r.manifest.dump());
        in.resolved = r;
        outcome.host_kv_sized = true;
        outcome.notes += line + "\n";
    }
    if (request.settings.ngram_placement == "auto") {
        const auto selected = v.at("layout").at("engine_cards").get<std::vector<std::string>>();
        const auto ranks = decode_engine_rank_demand(plan->rank_demand, selected, "native n-gram placement receipt");
        const bool measured_ram = std::any_of(plan->plan.host.begin(), plan->plan.host.end(),
                                              [](const auto& consumer) { return consumer.name == "ngram_table"; });
        const std::string chosen = admitted_ngram_placement(ranks, measured_ram, request.settings.ngram_placement);
        r.values["engine"]["ngram_placement"] = chosen;
        r.typed.engine.ngram_placement = chosen;
        r.provenance["engine.ngram_placement"] =
            Json{{"origin", "derived"}, {"source", "rad0011 measured rank n-gram tier"}, {"lifecycle", "startup-only"}};
        r.manifest["values"] = r.values;
        r.manifest["provenance"] = r.provenance;
        r.hash = sha256_hex(r.manifest.dump());
        // The manifest inputs were frozen before the measured cache was consulted. Propagate the new resolved value to
        // that exact input rather than sealing the stale auto intent.
        in.resolved = r;
    }
    if (!request.expected_owner_attempt.empty() &&
        (!plan->owner || plan->owner->attempt_id != request.expected_owner_attempt))
        throw std::runtime_error("the measured plan cache entry is not owned by the expected measuring attempt");
    {
        // P1: measure now, at every manifest written: the cached plan and per-rank demand, the owner map, and the
        // host's live room. The retention target is the host KV tier the launcher runs with, over the tier's measured
        // bytes per token, including retained finished conversations.
        const int64_t retention =
            retention_tokens(*plan, v.at("memory").at("host_kv_mib").get<int64_t>(),
                             v.at("service").at("max_context").get<int64_t>());
        const bool helpers = !r.manifest.at("process_helpers").empty();
        Json sources = {
            {"engine_plan", plan->plan_json},
            {"rank_demand", plan->rank_demand},
            {"engine_binary", request.engine_binary.string()},
            {"helper_binary", helpers ? (home / "helpers" / "r3_moe_worker").string() : std::string()},
            {"retention_target_tokens", retention},
            {"margin", host_ledger_margin(r, opts.calibration_cache)},
            {"kv_backing_floor_ppm", kv_backing_floor_ppm_of(r, opts.calibration_cache)},
            {"run_id", "bc-serve " + request.manifest_name}};
        const Json store_calibration = calibration_entries(r, opts.calibration_cache);
        if (const Json* share = calibrated(store_calibration, "checkpoint_share");
            share && *share == "resumable" && request.settings.options.count("--prefix-cache-save"))
            fail("prefix-cache-save is not available with calibration.checkpoint_share = resumable: the save can outlast the stop grace");
        in.live_pin_bytes = live_pin();
        sources["pin_available_bytes"] = *in.live_pin_bytes;
        s10.p1_record = v2::produce_p1(in, facts, opts.sys_root, sources);
        // A missing fact is the ordinary calculation, so the sealed plan replays unchanged.
        if (request.ordinary_host_pool) s10.p1_record.at("resource_inputs").erase("unowned_expert_resident_bytes");
        // The plan echoes the host pool it was measured with; S8 derives the pool from what was measured. When they
        // differ, the plan is for another pool and the launcher measures once more with the derived one (that
        // configuration has its own cache key, so this happens once per configuration).
        v2::MeasuredResourceInputs measured_inputs;
        if (const auto e = v2::decode(s10.p1_record.at("resource_inputs"), "p1.resource_inputs", &measured_inputs))
            throw std::runtime_error(e->message);
        const int64_t ranks = static_cast<int64_t>(plan->plan.vram.cards.size());
        const auto want = v2::derived_host_pool_mib(measured_inputs, ranks);
        if (!want) throw std::runtime_error("the preferred host pool overflows");
        auto limit = request.host_pool_limit_mib;
        if (!limit && *want > 0) {
            const auto requested = ledger_inputs_of(r, *plan, calibration_entries(r, opts.calibration_cache));
            const auto available = pool_room(requested, measured_inputs.pin_available_bytes);
            const auto room = v2::host_pool_room_mib(measured_inputs, ranks, plan->plan,
                r.typed.memory.host_reserve_mib, plan->resident.helpers_mib, *want, available);
            if (!room) {
                // Retain the limiting resource and checkpoint breakdown when
                // the configured pool also fails the standard host ledger.
                try {
                    (void)host_ledger(requested);
                } catch (const std::runtime_error& reason) {
                    throw HostPoolShortage(room.error().message + ". " + reason.what());
                }
                throw HostPoolShortage(room.error().message);
            }
            if (room.value() < *want) limit = room.value();
        }
        if (limit && *limit < *want) {
            outcome.host_pool_limit_mib = limit;
            measured_inputs.host_pool_limit_mib = limit;
            s10.p1_record["resource_inputs"]["host_pool_limit_mib"] = *limit;
            outcome.notes += "host pool: " + std::to_string(*limit) + " MiB per rank of " +
                             std::to_string(*want) + " MiB preferred, limited by available host memory\n";
        }
        const auto derived = v2::derived_host_pool_mib(measured_inputs, ranks);
        if (!derived) throw std::runtime_error("the derived host pool overflows");
        if (*derived != plan->plan.host_pool_mib) {
            outcome.kind = NativeWriterOutcome::Kind::host_pool_change;
            outcome.derived_pool_mib = *derived;
            outcome.notes += "bc-serve: the plan was measured with a " + std::to_string(plan->plan.host_pool_mib) +
                            " MiB host pool; the measured inputs need " + std::to_string(*derived) + " MiB\n";
            return outcome;
        }
        // NCK27: the one budget the plan holds for all ranks can be below the floor while each rank's own final pool
        // holds all of its experts. With no host pool that proof, and only that, stands in for the floor.
        if (plan->plan.vram.experts < plan->plan.vram.expert_floor &&
            !(plan->plan.host_pool_mib == 0 && v2::every_expert_resident(measured_inputs)))
            throw std::runtime_error("cannot seal measurement: " + std::to_string(plan->plan.vram.experts) +
                                     " expert bytes below configured floor " + std::to_string(plan->plan.vram.expert_floor));
    }
    in.measured = MeasuredPlan{*plan, key_inputs};
    in.s10 = s10;
    in.auto_calibrate = request.auto_calibrate;
    in.live_policy = request.live_policy;
    in.live_policy_from = request.live_policy_from;
    in.experiment = request.experiment;
    in.experiment_from = request.experiment_from;
    outcome.built = build_manifest(in);
    const auto& prov = outcome.built.document.at("provenance");
    const auto& spec = outcome.built.document.at("spec");
    const bool has_handoff = spec.contains("handoff");   // an engine-only manifest has no hand-off section
    const auto placement = has_handoff ? spec.at("handoff").at("placement") : Json::object();
    if (has_handoff && !placement.contains("live_policy")) {
        outcome.notes += "WARNING live policy OFF: calibration identity " +
                         policy_identity_text(policy_identity(spec)) + "; " +
                         placement.at("live_policy_state").at("reason_code").get<std::string>() + ": " +
                         placement.at("live_policy_state").at("reason_detail").get<std::string>() + '\n';
    } else if (has_handoff) {
        for (auto it = prov.begin(); it != prov.end(); ++it) {
            const std::string pointer = "/spec/handoff/placement/live_policy/";
            if (it.key().rfind(pointer, 0) != 0) continue;
            const std::string field = it.key().substr(pointer.size());
            outcome.notes += "live policy: " + field + "=" + placement.at("live_policy").at(field).dump() + " [" +
                             it.value().at("origin").get<std::string>() + "] " +
                             it.value().at("source").get<std::string>() + '\n';
        }
    }
    if (request.want_s8_replay_evidence)
        // The EXACT P1 producer record and P2 evidence consumed by S8 for this measured manifest. This sibling is
        // independently digest-bound; no manifest field or allocation is rewritten to permit replay.
        outcome.s8_replay_source = Json{{"version", 1},
                                        {"manifest_digest", outcome.built.digest},
                                        {"produced_at_unix_s", s10.now_unix_s},
                                        {"p1_record", s10.p1_record},
                                        {"calibration_records", s10.calibration_records}};
    return outcome;
}

void write_manifest_file(const fs::path& path, const std::string& text) {
    // A manifest is immutable and its digest names it: never replace an existing one, even when two writers race.
    // Write a unique temporary file in the same directory, make it durable, then link it into place without replacing
    // (renameat2 RENAME_NOREPLACE fails with EEXIST if the target appeared since we started).
    const fs::path dir = path.has_parent_path() ? path.parent_path() : fs::path(".");
    std::string tmpl = (dir / (path.filename().string() + ".tmp.XXXXXX")).string();
    const int fd = ::mkstemp(tmpl.data());
    if (fd < 0) fail("cannot create a temporary file beside " + path.string() + ": " + std::strerror(errno));
    auto cleanup = [&] { ::unlink(tmpl.c_str()); };
    const char* p = text.data();
    size_t left = text.size();
    while (left > 0) {
        const ssize_t n = ::write(fd, p, left);
        if (n < 0) {
            if (errno == EINTR) continue;
            const int e = errno; ::close(fd); cleanup();
            fail("cannot write " + tmpl + ": " + std::strerror(e));
        }
        p += n; left -= static_cast<size_t>(n);
    }
    if (::fchmod(fd, 0444) != 0 || ::fsync(fd) != 0) {
        const int e = errno; ::close(fd); cleanup();
        fail("cannot make " + tmpl + " durable: " + std::strerror(e));
    }
    ::close(fd);
    if (::syscall(SYS_renameat2, AT_FDCWD, tmpl.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE) != 0) {
        const int e = errno; cleanup();
        if (e == EEXIST) fail("refusing to replace " + path.string() + ": a manifest is immutable");
        fail("cannot place " + path.string() + ": " + std::strerror(e));
    }
    const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) { ::fsync(dfd); ::close(dfd); }
}


}  // namespace bc::serving

#include "serving.h"
#include "host_kv_setting.h"
#include "native_tuning_fields.h"
#include "calibration.h"
#include "tail_budget.h"
#include "helper_memory.h"
#include "config_loader.h"
#include "moe_remote_shm.h"
#include "manifest_writer.h"
#include "experts.h"
#include "worker_footprint.h"
#include "sha256.h"
#include "serving_types.h"
#include "third_party/toml.hpp"
#include "data_files.h"

#include <cstdlib>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/statvfs.h>
#include <sched.h>
#include <thread>
#include <utility>

namespace bc::serving {
namespace {
namespace fs = std::filesystem;

struct Field {
    std::string key, kind, origin, category, lifecycle;
    Json fallback;
    uint64_t lo = 0, hi = std::numeric_limits<uint32_t>::max();
    std::vector<std::string> choices;
    bool derived = false;
    // Absent unless set: no default, no "missing required key", not in the schema's required list (RSC11 A1).
    bool optional = false;
};

// Defaults are values from the 2026-11-02 launcher or WorkerConfig, not guesses
// about hardware. RSC03 will replace interim memory and step-size baselines
// with resource/geometry derivations. The explicit source of every constant is
// exported as x-origin in the JSON Schema.
const std::vector<Field>& schema_fields() {
    static const std::vector<Field> all = [] {
        std::vector<Field> f;
        auto add = [&](const char* k, const char* kind, Json v, const char* source,
                       const char* category = "policy", const char* life = "startup-only",
                       uint64_t lo = 0, uint64_t hi = UINT32_MAX,
                       std::vector<std::string> choices = {}, bool derived = false) {
            f.push_back({k, kind, source, category, life, std::move(v), lo, hi,
                         std::move(choices), derived});
        };
        auto add_optional = [&](const char* k, const char* kind, const char* source, uint64_t lo, uint64_t hi,
                                std::vector<std::string> choices = {}) {
            f.push_back({k, kind, source, "policy", "startup-only", Json(), lo, hi, std::move(choices), false, true});
        };
        add("schema_version", "integer", 1, "RSC01: first versioned serving contract",
            "policy", "startup-only", 1, 1);
        add("service.objective", "string", "balanced",
            "RSC01: neutral policy for existing mixed prefill/decode launcher", "policy",
            "startup-only", 0, 0, {"throughput", "latency", "balanced"});
        add("service.max_sessions", "integer", 8,
            "launcher SEQS=8; model and session policy", "policy", "startup-only", 1);
        add("service.max_context", "integer", 262144,
            "launcher MAX_LEN=262144; trained model context", "policy", "startup-only", 1);
        add("service.retention", "string", "keep",
            "launcher: finished-session prefix cache retention", "policy", "live",
            0, 0, {"keep", "discard"});
        add("service.quality", "string", "baseline",
            "launcher: baseline fp8 KV policy", "policy", "startup-only",
            0, 0, {"baseline", "strict"});
        add("layout.name", "string", nullptr,
            "the named config (its YAML, read by the caller); required, no default");
        add("layout.engine_cards", "string_array", nullptr,
            "RSC05: selected PCI BDFs from KFD GPU nodes, in rank order", "discovered");
        // present only when the layout's engine holds more than one card type (radiance --rank-devices; amendment 18)
        f.push_back({"layout.rank_devices", "string_array",
                     "the engine cards in rank order for a world of more than one card type (radiance --rank-devices)",
                     "discovered", "startup-only", Json(), 0, std::numeric_limits<uint32_t>::max(), {}, true, true});
        add("layout.helper_cards", "string_array", nullptr,
            "RSC05: selected PCI BDFs from KFD GPU nodes; empty for an engine-only layout", "discovered", "step-boundary");
        add("memory.host_pool_mib", "integer", 9216,
            "launcher HOST_POOL_MIB=9216 measured interim; derive RSC03", "derived",
            "startup-only", 0, UINT32_MAX);
        add("memory.host_kv_mib", "host_kv_setting", 12288,
            "fixed MiB, auto (contract owner default), or decimal multiplier x kv/session", "derived");
        add("memory.host_system_reserve", "host_system_reserve", std::stod(std::string(v2::kOwnerDefault_host_system_reserve)),
            "contract owner setting: proposed fraction of MemTotal left free for the system");
        add("memory.kv_tier_verify", "string", "off",
            "RSC26: the engine's check of what the host KV tier gives back (--kv-tier-verify); used when the tier is on",
            "policy", "startup-only", 0, 0, {"off", "sample", "all"});
        add("memory.host_reserve_mib", "integer", nullptr,
            "calibrated: max(calibration.host_reserve.floor_mib, ceil(calibration.host_reserve.total_fraction_ppm x "
            "MemTotal / 10^6)); a site hard_floors entry may only raise it", "derived", "startup-only",
            0, UINT32_MAX, {}, true);
        add("memory.helper_budgets_mib", "integer_array", nullptr,
            "layout per-helper budgets; derive RSC03", "derived", "step-boundary",
            0, UINT32_MAX);
        add("handoff.shm", "string", "/r3-moe-helper",
            "launcher COMMON R3_MOE_WORKER_SHM; per-instance identity RSC02");
        add("handoff.max_rows", "integer", 4096,
            "launcher COMMON R3_MOE_WORKER_MAX_ROWS=4096", "derived",
            "startup-only", 1);
        add("handoff.small_rows", "integer", 8,
            "launcher COMMON R3_MOE_WORKER_SMALL_ROWS=8", "tuned",
            "startup-only", 1);
        add_optional("handoff.small_lanes", "integer_array",
                     "RSC56: the helper's pre-queued small lanes, up to four ascending row counts; a stated list replaces "
                     "helper_profile.yaml's and the single small_rows lane. Not with small_rows", 1, UINT32_MAX);
        add("handoff.moe_down_tile", "boolean", true,
            "launcher COMMON R3_MOE_WORKER_MOE_DOWN_TILE=1");
        add("handoff.skip_owned", "boolean", true,
            "launcher COMMON R3_MOE_WORKER_SKIP_OWNED=1");
        add("handoff.prequeue", "string", "auto",
            "RUM47: the helper's native prequeue, auto where it qualifies or off; spec.processes.helper_common.runtime.prequeue",
            "policy", "startup-only", 0, 0, {"auto", "off"});
        add("handoff.live_moves", "string", "off",
            "RUM57: on applies a saved live-placement record at start (experts follow traffic); off until it is no slower",
            "policy", "startup-only", 0, 0, {"off", "on"});
        add("handoff.learned_placement", "string", "off",
            "rank the helpers' experts by route counts kept from earlier sessions; the heat file orders only what was never seen",
            "policy", "startup-only", 0, 0, {"off", "on"});
        add_optional("handoff.heat", "string", "required with helpers: config bundle seed or site override", 0, 0);
        add_optional("handoff.heat_form", "string", "required with helpers, declared with the heat file: hot-first (max minus route count; the shipped seeds) or counts (raw route counts)", 0, 0,
                     {"hot-first", "counts"});
        add_optional("handoff.histogram", "string", "required with helpers outside a session: run-dir/heat.live or off", 0, 0);
        add("handoff.histogram_period_s", "integer", 60,
            "launcher RECORD_PERIOD=60; RHP02", "policy", "live", 0);
        add("handoff.placement", "string", nullptr,
            "layout helper placement; tail or roundrobin", "derived",
            "step-boundary", 0, 0, {"tail", "roundrobin"}, true);
        add("helper.count", "integer", nullptr,
            "WorkerConfig helper_count; RSC05 selected helper count", "discovered",
            "startup-only", 0, 4);
        add("helper.index", "integer", 0,
            "WorkerConfig helper_index=0; RSC06 derives process ordinal", "derived",
            "startup-only", 0, 3);
        add("helper.engine_ranks", "integer", nullptr,
            "layout engine count: the engine's TP ranks the helpers serve (WorkerConfig default 0 = unset)", "derived",
            "startup-only", 1, 4);
        add("helper.power_save", "boolean", true, "WorkerConfig power_save=true");
        add("helper.combine", "boolean", false,
            "WorkerConfig combine=false, the layout may enable combine");
        add("helper.combine_min_rows", "integer", 256,
            "WorkerConfig combine_min_rows=256", "tuned", "startup-only", 1);
        add_optional("helper.combine_threads", "integer",
                     "derived unless set: min(calibration.combine_threads.max, discovered CPUs); an explicit value "
                     "above the CPU count is refused", 1, 1024);
        add("engine.model", "string", nullptr,
            "required: no portable model-file default", "policy");
        add("engine.radiance_home", "string", nullptr,
            "required: release installation location", "discovered");
        add("engine.port", "integer", 36080, "launcher PORT=36080", "policy",
            "startup-only", 1, 65535);
        add("engine.kernels", "string", nullptr,
            "launcher engine plugin + mailbox library + libref; layout engine card", "discovered",
            "startup-only", 0, 0, {}, true);
        add("engine.placement", "string", "expert_tiered",
            "launcher --placement expert_tiered", "policy", "startup-only",
            0, 0, {"expert_tiered"});
        add("engine.ngram_placement", "string", "ram",
            "launcher NGRAM=ram", "policy", "startup-only", 0, 0,
            {"ram", "disk", "vram"});
        add("engine.host_pool_mib", "integer", nullptr,
            "derived from memory.host_pool_mib (launcher --host-pool-mib)", "derived",
            "startup-only", 0, UINT32_MAX, {}, true);
        add("engine.prefix_cache_mib", "integer", nullptr,
            "derived from memory.host_kv_mib (launcher --prefix-cache-mib)", "derived",
            "startup-only", 0, UINT32_MAX, {}, true);
        add("engine.host_headroom_mib", "integer", nullptr,
            "derived from memory.host_reserve_mib: the engine keeps the plan's one reserve free when it "
            "sizes its checkpoint store and pins tables", "derived", "startup-only", 0, UINT32_MAX, {}, true);
        add("engine.tp", "integer", nullptr, "layout engine count: one tensor-parallel rank per engine card",
            "derived", "startup-only", 1, 64, {}, true);
        add("engine.max_num_seqs", "integer", nullptr,
            "derived from service.max_sessions (launcher --max-num-seqs)", "derived",
            "startup-only", 1, UINT32_MAX, {}, true);
        add("engine.max_num_batched_tokens", "integer", 2048,
            "launcher CHUNK=2048; derive geometry RSC03", "derived",
            "startup-only", 1);
        add("engine.checkpoint_interval", "integer", 4096,
            "launcher --checkpoint-interval 4096", "derived", "startup-only", 1);
        add("engine.kv_cache_dtype", "string", "bf16_i8",
            "bf16 keys, int8 values: the standard KV cache (owner, 2026-11-29)", "policy", "startup-only", 0, 0,
            {"bf16", "fp8", "bf16_i8", "i8"});
        add("engine.num_speculative_tokens", "integer", 3,
            "launcher --num-speculative-tokens 3; model MTP depth",
            "derived", "startup-only", 0, 64);
        add("engine.max_model_len", "integer", nullptr,
            "derived from service.max_context (launcher --max-model-len)", "derived",
            "startup-only", 1, UINT32_MAX, {}, true);
        add("engine.rope_scaling", "string", "none",
            "launcher ROPE=none; model trained context", "policy",
            "startup-only", 0, 0, {"none", "yarn:2", "yarn:4"});
        add("engine.prefix_resume", "string", "nearest",
            "launcher PREFIX_RESUME=nearest", "policy", "startup-only", 0, 0,
            {"nearest", "exact"});
        // Production engine options with no default: the manifest carries them only when an operator sets them, and an
        // absent one leaves radiance to its own default (amendment 11 fields; the contract registry binds each to its flag).
        add_optional("engine.kv_cache_method", "string",
                     "radiance --kv-cache-method, the host KV tier's cache method (RSC30): recorded when the native YAML states it",
                     0, 0);
        add_optional("engine.tp_wire", "string", "radiance --tp-wire (cross-rank all-reduce payload)", 0, 0, {"exact", "wht6"});
        add_optional("engine.no_prefix_cache", "string", "radiance --no-prefix-cache: the value \"on\" disables prefix caching", 0, 0, {"on"});
        add_optional("engine.gpu_headroom_mib", "integer", "radiance --gpu-headroom-mib (VRAM left unclaimed on every engine card)", 0, UINT32_MAX);
        // The engine options the registry binds beyond those (amendment 13). The engine checks ranges and value text itself.
        for (const auto& o : engine_option_fields()) {
            if (!o.env.empty()) f.push_back({o.key, o.kind, "environment variable " + o.env + ", set from the manifest", "policy", "startup-only", Json(), 0, UINT32_MAX, {}, false, true});
            else if (o.is_switch) f.push_back({o.key, "string", "radiance flag (present means given)", "policy", "startup-only", Json(), 0, 0, {"on"}, false, true});
            else if (o.kind == "ref") f.push_back({o.key, "integer", "radiance flag", "policy", "startup-only", Json(), 0, UINT32_MAX, {}, false, true});
            else f.push_back({o.key, "string", "radiance flag (value text as the flag takes it)", "policy", "startup-only", Json(), 0, 0, {}, false, true});
        }
        return f;
    }();
    return all;
}

const Field* field_for(const std::string& key) {
    for (const auto& f : schema_fields())
        if (f.key == key) return &f;
    return nullptr;
}

std::string closest(const std::string& key) {
    size_t best = std::numeric_limits<size_t>::max();
    std::string winner;
    for (const auto& f : schema_fields()) {
        const auto& s = f.key;
        std::vector<size_t> prev(s.size() + 1), curr(s.size() + 1);
        for (size_t j = 0; j <= s.size(); ++j) prev[j] = j;
        for (size_t i = 1; i <= key.size(); ++i) {
            curr[0] = i;
            for (size_t j = 1; j <= s.size(); ++j)
                curr[j] = std::min({prev[j] + 1, curr[j - 1] + 1,
                                    prev[j - 1] + (key[i - 1] != s[j - 1])});
            prev.swap(curr);
        }
        if (prev.back() < best) { best = prev.back(); winner = s; }
    }
    return winner;
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    if (!in.good() && !in.eof()) throw std::runtime_error("read error: " + path.string());
    return text.str();
}

uint64_t parse_uint_text(std::string s, const std::string& what) {
    std::istringstream in(s);
    std::string first;
    in >> first;
    uint64_t number = 0;
    const auto [end, err] = std::from_chars(first.data(), first.data() + first.size(), number);
    if (err != std::errc{} || end != first.data() + first.size())
        throw std::runtime_error(what + ": invalid unsigned integer");
    return number;
}

uint64_t read_uint(const fs::path& path) {
    return parse_uint_text(read_text(path), path.string());
}

Json toml_to_json(const toml::node& node) {
    if (auto t = node.as_table()) {
        Json j = Json::object();
        for (const auto& [k, v] : *t) j[std::string(k.str())] = toml_to_json(v);
        return j;
    }
    if (auto a = node.as_array()) {
        Json j = Json::array();
        for (const auto& item : *a) j.push_back(toml_to_json(item));
        return j;
    }
    // A TOML boolean reads as an integer through value<int64_t>(), so the boolean is asked first.
    if (auto b = node.as_boolean()) return b->get();
    if (auto s = node.value<std::string>()) return *s;
    if (auto n = node.value<int64_t>()) return *n;
    if (auto d = node.value<double>()) return *d;
    throw std::runtime_error("unsupported TOML value type (date/time is not a serving field)");
}

Json read_toml(const fs::path& file) {
    if (file.empty()) return Json::object();
    try { return toml_to_json(toml::parse_file(file.string())); }
    catch (const toml::parse_error& e) {
        throw std::runtime_error(file.string() + ": TOML parse error: " + e.what());
    }
}

void flatten(const Json& node, const std::string& prefix,
             std::vector<std::pair<std::string, Json>>& out) {
    if (node.is_object()) {
        if (node.empty() && !prefix.empty()) out.emplace_back(prefix, node);
        for (auto it = node.begin(); it != node.end(); ++it)
            flatten(it.value(), prefix.empty() ? it.key() : prefix + "." + it.key(), out);
    } else {
        out.emplace_back(prefix, node);
    }
}

void validate_value(const Field& field, const Json& v, const std::string& source) {
    const std::string where = source + ": " + field.key;
    if (field.kind == "host_kv_setting") {
        (void)parse_host_kv_setting(v);
    } else if (field.kind == "host_system_reserve") {
        (void)host_system_reserve_mib(v, 0);
    } else if (field.kind == "boolean") {
        if (!v.is_boolean()) throw std::runtime_error(where + ": expected boolean");
    } else if (field.kind == "string") {
        if (!v.is_string()) throw std::runtime_error(where + ": expected string");
        if (v.get<std::string>().empty())
            throw std::runtime_error(where + ": string must not be empty");
        if (!field.choices.empty() &&
            std::find(field.choices.begin(), field.choices.end(),
                      v.get<std::string>()) == field.choices.end())
            throw std::runtime_error(where + ": invalid enum value " + v.dump());
    } else if (field.kind == "integer" || field.kind == "integer_array") {
        auto check = [&](const Json& x) {
            if (!x.is_number_integer() ||
                (x.is_number_unsigned() && x.get<uint64_t>() > INT64_MAX) ||
                (!x.is_number_unsigned() && x.get<int64_t>() < 0))
                throw std::runtime_error(where + ": expected non-negative integer");
            uint64_t n = x.get<uint64_t>();
            if (n < field.lo || n > field.hi)
                throw std::runtime_error(where + ": range " + std::to_string(field.lo) +
                                         ".." + std::to_string(field.hi));
        };
        if (field.kind == "integer") check(v);
        else {
            if (!v.is_array()) throw std::runtime_error(where + ": expected integer array");
            for (const auto& x : v) check(x);
        }
    } else if (field.kind == "string_array") {
        if (!v.is_array()) throw std::runtime_error(where + ": expected string array");
        for (const auto& x : v)
            if (!x.is_string() || x.get<std::string>().empty())
                throw std::runtime_error(where + ": array entries must be nonempty strings");
    } else {
        throw std::logic_error("unknown schema field kind");
    }
}

void put(Json& values, Json& provenance, const Field& field, const Json& value,
         const std::string& origin, const std::string& source,
         const Json& inputs = Json::array()) {
    validate_value(field, value, source);
    auto point = field.key.find('.');
    if (point == std::string::npos) values[field.key] = value;
    else values[field.key.substr(0, point)][field.key.substr(point + 1)] = value;
    provenance[field.key] = {{"origin", origin}, {"source", source},
                             {"inputs", inputs}, {"lifecycle", field.lifecycle},
                             {"class", field.category}, {"confidence", "exact"}};
}

Json value_at(const Json& values, const std::string& name) {
    const auto dot = name.find('.');
    if (dot == std::string::npos) return values.at(name);
    return values.at(name.substr(0, dot)).at(name.substr(dot + 1));
}

bool exists(const Json& values, const std::string& name) {
    const auto dot = name.find('.');
    if (dot == std::string::npos) return values.contains(name);
    return values.contains(name.substr(0, dot)) &&
           values.at(name.substr(0, dot)).contains(name.substr(dot + 1));
}

void layer(Json& values, Json& provenance, Json input,
           const std::string& origin, const std::string& path) {
    if (!input.is_object()) throw std::runtime_error(path + ": expected TOML table");
    input.erase("hard_caps");
    input.erase("hard_floors");
    std::vector<std::pair<std::string, Json>> entries;
    flatten(input, "", entries);
    for (const auto& [key, v] : entries) {
        const Field* f = field_for(key);
        if (!f) throw std::runtime_error(path + ": unknown key " + key +
                                         " (nearest valid key: " + closest(key) + ")");
        if (f->derived) throw std::runtime_error(path + ": " + key +
                                                  " is derived and cannot be overridden");
        put(values, provenance, *f, v, origin, path, Json::array({path + ":" + key}));
    }
}

std::string quote_str(std::string s) {
    // TOML string literals for --set; values are parsed as TOML, not as CLI flags.
    return Json(s).dump();
}

Json parse_set(const std::string& key, const std::string& raw) {
    const Field* f = field_for(key);
    if (!f) throw std::runtime_error("--set: unknown key " + key +
                                     " (nearest valid key: " + closest(key) + ")");
    // Unquoted strings are convenient for paths and simple enums; arrays
    // and numeric/bool values must still be valid TOML of the correct type.
    const bool string_field = f->kind == "string" || (f->kind == "host_kv_setting" && !raw.empty() && (raw.find("x ") != std::string::npos || !std::isdigit(static_cast<unsigned char>(raw.front()))));
    try {
        auto parsed = toml::parse("v = " + (string_field && !raw.empty() &&
                raw.front() != '"' && raw.front() != '\'' ? quote_str(raw) : raw));
        return toml_to_json(*parsed.get("v"));
    } catch (const toml::parse_error& e) {
        throw std::runtime_error("--set " + key + ": invalid TOML value: " + e.what());
    }
}

// archs.yaml (data/archs.yaml of the release, read at run time): what a card type is. The layouts, which
// cards play which part for which model, are run-time data (layout_sources): never compiled in, so a model or a run is
// defined without a rebuild. Device choice comes only from discovery. The numeric limits are interim RSC03 inputs.

struct ArchInfo {
    std::vector<std::string> plugins;     // kernels/<plugin> in selection order, e.g. libr4d-bc.so then libr4d.so; the last is the card's own
    std::vector<std::string> formats;
    std::vector<std::string> engine_plugins;  // an engine rank's libraries when the config states no list
    std::string exchange;                 // multi-rank engine groups only
    std::string mailbox;                  // kernels/<mailbox>: loaded by an engine of this card when there are helpers
    uint64_t reserve_mib = 0;
    std::vector<std::string> roles;
};
struct HelperGroup {
    std::string arch;
    int64_t count = 0;                    // -1: every unused card of the arch
    uint64_t budget_mib = 0, share = 1;
    bool tail = false;
};
struct LayoutRecipe {
    std::string source;                   // the layout file's name (provenance; the full path is in errors)
    std::string engine_arch;              // the first engine group's architecture
    size_t engine_count = 1;              // every engine rank, over all groups
    /* The engine's card groups in rank order: `engine = { arch, count }`, or a list of them for a world of more than one
     * architecture (each rank runs its own architecture's kernel plugin; radiance --rank-devices). */
    std::vector<std::pair<std::string, size_t>> engine_groups;
    std::optional<std::string> tp_wire;
    std::vector<HelperGroup> groups;
    bool tail = false;
    Json settings = Json::object();       // [layout.NAME.settings]: resolver keys, layered as a profile
};

Json embedded_toml(const char* text, const char* what) {
    try { return toml_to_json(toml::parse(std::string(text))); }
    catch (const toml::parse_error& e) { throw std::runtime_error(std::string(what) + ": TOML parse error: " + e.what()); }
}

ArchInfo arch_info(const std::string& arch) {
    const Json& archs = data_file("archs.yaml");
    if (!archs.contains("arch") || !archs.at("arch").contains(arch))
        throw std::runtime_error("archs.yaml: no card type " + arch);
    const Json& a = archs.at("arch").at(arch);
    ArchInfo info;
    info.plugins = a.at("plugins").get<std::vector<std::string>>();
    info.engine_plugins = a.value("engine-plugins", std::vector<std::string>());
    info.formats = a.at("formats").get<std::vector<std::string>>();
    info.exchange = a.value("exchange", std::string());
    info.mailbox = a.value("mailbox", std::string());
    info.reserve_mib = a.at("reserve-mib").get<uint64_t>();
    info.roles = a.at("roles").get<std::vector<std::string>>();
    return info;
}

} // namespace

/* The named layouts: the one config the caller read from its native YAML (Options::inspected), and the file it came from.
 * There is no catalogue, layout file or built-in table. */
Json load_layouts(const Options& options) {
    if (!options.inspected)
        throw std::runtime_error("layout: no config was read: a config is its native YAML, which the caller inspects "
                                 "first (bc-serve reads NAME.yaml from --configs or BIGCHERRY_CONFIGS)");
    Json out = {{"layout", Json::object()}, {"source", Json::object()}, {"kind", Json::object()}};
    const InspectedConfig& c = *options.inspected;
    out["layout"][c.name] = inspected_as_layout(c, options.model_root);
    out["source"][c.name] = c.yaml_path.string();
    out["kind"][c.name] = "config";
    return out;
}

namespace {

LayoutRecipe recipe_for(const std::string& name, const Options& options) {
    const Json layouts = load_layouts(options);
    if (!layouts.at("layout").contains(name))
        throw std::runtime_error("layout.name: unknown named layout " + name + " (no fallback; sources: " +
                                 layouts.at("source").dump() + ")");
    const Json& l = layouts.at("layout").at(name);
    const std::string where = layouts.at("source").at(name).get<std::string>() + " [layout." + name + "]: ";
    LayoutRecipe r;
    r.source = fs::path(layouts.at("source").at(name).get<std::string>()).filename().string();
    if (layouts.at("kind").at(name) == "config") {
        r.source = "config " + r.source;
        if (l.contains("model_unresolved"))
            throw std::runtime_error(where + "model " + l.at("model_unresolved").get<std::string>() +
                                     " is relative and no model root is given (--model-root)");
    }   // e.g. "config qwen27b.toml"
    const Json& e = l.at("engine");
    const Json groups = e.is_array() ? e : Json::array({e});
    if (groups.empty()) throw std::runtime_error(where + "engine names no card group");
    r.engine_count = 0;
    for (const Json& g : groups) {
        if (!g.is_object() || g.contains("devices"))
            throw std::runtime_error(where + "engine groups are { arch, count }; the serving resolver selects by architecture only");
        for (auto it = g.begin(); it != g.end(); ++it)
            if (it.key() != "arch" && it.key() != "count")
                throw std::runtime_error(where + "engine: unknown key " + it.key() + " (arch, count)");
        const std::string arch = g.at("arch");
        const int64_t count = g.value("count", int64_t{1});
        if (count < 1) throw std::runtime_error(where + "engine count must be at least 1");
        const auto roles = arch_info(arch).roles;
        if (std::find(roles.begin(), roles.end(), "engine") == roles.end())
            throw std::runtime_error(where + "architecture " + arch + " cannot run the engine (archs.yaml roles)");
        for (const auto& [seen, n] : r.engine_groups)
            if (seen == arch) throw std::runtime_error(where + "engine names " + arch + " in two groups; give one count");
        r.engine_groups.emplace_back(arch, size_t(count));
        r.engine_count += size_t(count);
    }
    r.engine_arch = r.engine_groups.front().first;
    if (l.contains("tp-wire")) r.tp_wire = l.at("tp-wire").get<std::string>();
    // [layout.NAME.settings]: the layout's own settings as resolver keys (tuning.tp_ownership, helper.combine, ...), layered
    // under the site and profile with a profile's checks.
    if (l.contains("settings")) {
        if (!l.at("settings").is_object()) throw std::runtime_error(where + "settings is a table of resolver keys");
        r.settings = l.at("settings");
    }
    for (const char* gone : {"env", "tuning"})
        if (l.contains(gone))
            throw std::runtime_error(where + gone + " is not a layout key: give resolver keys in [layout." + name +
                                     ".settings] (helper.combine, tuning.*)");
    if (l.contains("helper"))
        for (const Json& h : l.at("helper")) {
            if (h.contains("devices"))
                throw std::runtime_error(where + "helper.devices pins host device indices; the serving resolver selects by architecture only");
            HelperGroup g;
            g.arch = h.at("arch");
            const auto hroles = arch_info(g.arch).roles;
            if (std::find(hroles.begin(), hroles.end(), "helper") == hroles.end())
                throw std::runtime_error(where + "architecture " + g.arch + " cannot be a helper (archs.yaml roles)");
            if (h.at("count").is_string()) {
                if (h.at("count") != "all") throw std::runtime_error(where + "helper count is a number or \"all\"");
                g.count = -1;
            } else {
                g.count = h.at("count");
                if (g.count < 1) throw std::runtime_error(where + "helper count must be at least 1");
            }
            // absent: the card's own VRAM less its archs.yaml reserve-mib, per selected card (derived, not a literal)
            g.budget_mib = h.value("budget-mib", uint64_t{0});
            g.share = h.value("share", 1);
            g.tail = h.at("placement") == "tail";
            r.groups.push_back(g);
        }
    for (size_t i = 0; i < r.groups.size(); ++i)
        if (r.groups[i].tail && (i + 1 != r.groups.size() || i == 0))
            throw std::runtime_error(where + "only the last helper group may be a tail group, and only after a head group");
    r.tail = !r.groups.empty() && r.groups.back().tail;
    if (r.engine_count > 1 && !r.tp_wire)
        throw std::runtime_error(where + "an engine of " + std::to_string(r.engine_count) + " cards needs tp-wire");
    // v26: typed representation checks, never a fixed helper/rank slot ceiling.
    size_t fixed = 0;
    for (const auto& g : r.groups) fixed += g.count < 0 ? 1 : size_t(g.count);
    r3::moe_shm::v26::Counts counts{};
    if (!r.groups.empty() &&
        (fixed > UINT32_MAX || r.engine_count > UINT32_MAX ||
         r3::moe_shm::v26::counts_for({uint32_t(fixed), uint32_t(r.engine_count)}, &counts)
             != r3::moe_shm::v26::Refusal::None))
        throw std::runtime_error(where + "remote-MoE helper/rank topology cannot be represented by protocol v26 "
                                 "(combine-owner and participant-mask widths, or checked count arithmetic)");
    return r;
}

std::string selection_name(const Json& layer_data, const std::string& original) {
    if (layer_data.contains("layout") && layer_data.at("layout").is_object() &&
        layer_data.at("layout").contains("name")) {
        auto n = layer_data.at("layout").at("name");
        if (!n.is_string()) throw std::runtime_error("layout.name: expected string");
        return n.get<std::string>();
    }
    return original;
}

constexpr size_t kEveryCard = std::numeric_limits<size_t>::max();
Json choose(const Json& facts, const std::string& arch,
            std::set<std::string>& used, size_t count) {
    Json chosen = Json::array();
    if (!facts.contains("gpus") || !facts.at("gpus").is_array())
        throw std::runtime_error("discovered facts missing gpus array");
    for (const auto& gpu : facts.at("gpus")) {
        if (gpu.at("arch") == arch && !used.count(gpu.at("bdf").get<std::string>())) {
            chosen.push_back(gpu);
            used.insert(gpu.at("bdf").get<std::string>());
            if (chosen.size() == count) break;
        }
    }
    if (count == kEveryCard ? chosen.empty() : chosen.size() != count)
        throw std::runtime_error("layout: missing " + arch + " card(s): need " +
                                 (count == kEveryCard ? std::string("at least 1") : std::to_string(count)) + ", found " +
                                 std::to_string(chosen.size()));
    return chosen;
}

std::string pci_bdf(uint64_t domain, uint64_t loc) {
    std::ostringstream s;
    s << std::hex << std::setfill('0') << std::setw(4) << domain << ':'
      << std::setw(2) << ((loc >> 8) & 0xff) << ':'
      << std::setw(2) << ((loc >> 3) & 0x1f) << '.'
      << (loc & 7);
    return s.str();
}

Json properties(const fs::path& path) {
    Json j = Json::object();
    std::istringstream input(read_text(path));
    std::string key, value;
    while (input >> key >> value) {
        uint64_t n = parse_uint_text(value, path.string() + ":" + key);
        j[key] = n;
    }
    return j;
}

uint64_t pval(const Json& j, const std::string& k, const fs::path& file) {
    if (!j.contains(k)) throw std::runtime_error(file.string() + ": missing " + k);
    return j.at(k).get<uint64_t>();
}

Json parse_meminfo(const fs::path& file) {
    Json data = Json::object();
    std::istringstream input(read_text(file));
    std::string key, unit;
    uint64_t val;
    std::string line;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        if (!(row >> key >> val)) continue;
        if (!key.empty() && key.back() == ':') key.pop_back();
        if (key == "MemTotal" || key == "MemAvailable" || key == "MemFree" || key == "SwapTotal") {
            if (!(row >> unit) || unit != "kB")
                throw std::runtime_error(file.string() + ": unexpected unit for " + key);
            data[key] = val / 1024;
            if (key == "MemTotal") data["MemTotal_kB"] = val;
        }
    }
    for (const char* name : {"MemTotal", "MemAvailable", "MemFree", "SwapTotal"})
        if (!data.contains(name)) throw std::runtime_error(file.string() +
                                                            ": missing " + name);
    return data;
}

/* A memory cgroup level's limit less the usage reclaim cannot give back (current less file pages
 * on v2, usage less cache on v1): radiance's rad::cgroup_room (core/engine_hostmem.cpp), read
 * under `root` so detection is testable. Null when the level has no limit. */
Json cgroup_room_mib(const fs::path& dir, bool v2) {
    auto read_ll = [](const fs::path& f, long long* v) {
        std::ifstream in(f);
        std::string t;
        if (!(in >> t)) return false;
        const auto r = std::from_chars(t.data(), t.data() + t.size(), *v);
        return r.ec == std::errc() && r.ptr == t.data() + t.size();
    };
    auto stat_ll = [](const fs::path& f, const char* key, long long* v) {
        std::ifstream in(f);
        std::string k;
        long long x = 0;
        while (in >> k >> x) if (k == key) { *v = x; return true; }
        return false;
    };
    long long lim = 0, used = 0, file = 0;
    if (v2) {
        if (!read_ll(dir / "memory.max", &lim)) return nullptr;   /* "max": no limit */
        if (!read_ll(dir / "memory.current", &used))
            throw std::runtime_error(dir.string() + ": memory.max without memory.current");
        (void)stat_ll(dir / "memory.stat", "file", &file);
    } else {
        if (!read_ll(dir / "memory.limit_in_bytes", &lim) || lim >= (1LL << 62)) return nullptr;
        if (!read_ll(dir / "memory.usage_in_bytes", &used))
            throw std::runtime_error(dir.string() + ": limit without memory.usage_in_bytes");
        if (!stat_ll(dir / "memory.stat", "total_cache", &file))
            (void)stat_ll(dir / "memory.stat", "cache", &file);
    }
    const long long hard = used > file ? used - file : 0;
    return uint64_t(lim > hard ? lim - hard : 0) / 1048576;
}

/* Every limited level of every memory cgroup this process is in, leaf first, as radiance's
 * memory_cgroups/cgroup_levels walk them; each level is a limit of its own. */
Json memory_cgroups(const fs::path& root) {
    Json levels = Json::array();
    std::istringstream input(read_text(root / "proc/self/cgroup"));
    std::string line;
    while (std::getline(input, line)) {
        const size_t a = line.find(':'), b = a == std::string::npos ? a : line.find(':', a + 1);
        if (b == std::string::npos) continue;
        const std::string ctrl = line.substr(a + 1, b - a - 1);
        std::string path = line.substr(b + 1);
        const bool v2 = ctrl.empty();
        bool memory = v2;
        for (size_t i = 0; !memory && i < ctrl.size();) {
            const size_t j = std::min(ctrl.find(',', i), ctrl.size());
            memory = ctrl.compare(i, j - i, "memory") == 0;
            i = j + 1;
        }
        if (!memory) continue;
        const fs::path base = root / (v2 ? "sys/fs/cgroup" : "sys/fs/cgroup/memory");
        for (;;) {
            const fs::path dir = path == "/" ? base : base / path.substr(1);
            if (Json room = cgroup_room_mib(dir, v2); !room.is_null())
                levels.push_back({{"dir", "/" + fs::relative(dir, root).generic_string()},
                                  {"version", v2 ? 2 : 1}, {"room_mib", room}});
            if (path.empty() || path == "/") break;
            const size_t up = path.find_last_of('/');
            path = up == 0 || up == std::string::npos ? "/" : path.substr(0, up);
        }
    }
    return levels;
}

/* RLIMIT_MEMLOCK's soft limit (null: unlimited) and CAP_IPC_LOCK, which lifts it. It bounds only
 * mlock()ed copies: pinned memory a card reads is a driver userptr mapping it does not count. */
Json memlock(const fs::path& root) {
    Json out = {{"limit_mib", nullptr}, {"cap_ipc_lock", false}};
    bool limit_seen = false, caps_seen = false;
    {
        std::istringstream input(read_text(root / "proc/self/limits"));
        std::string line;
        while (std::getline(input, line)) {
            if (line.rfind("Max locked memory", 0) != 0) continue;
            std::istringstream row(line.substr(std::string("Max locked memory").size()));
            std::string soft;
            if (!(row >> soft)) throw std::runtime_error("proc/self/limits: unreadable Max locked memory");
            if (soft != "unlimited") out["limit_mib"] = parse_uint_text(soft, "Max locked memory") / 1048576;
            limit_seen = true;
        }
    }
    {
        std::istringstream input(read_text(root / "proc/self/status"));
        std::string line;
        while (std::getline(input, line)) {
            if (line.rfind("CapEff:", 0) != 0) continue;
            const std::string hex = line.substr(7 + line.substr(7).find_first_not_of(" \t"));
            uint64_t caps = 0;
            const auto r = std::from_chars(hex.data(), hex.data() + hex.size(), caps, 16);
            if (r.ec != std::errc()) throw std::runtime_error("proc/self/status: unreadable CapEff");
            out["cap_ipc_lock"] = ((caps >> 14) & 1) != 0;
            caps_seen = true;
        }
    }
    if (!limit_seen) throw std::runtime_error("proc/self/limits: missing Max locked memory");
    if (!caps_seen) throw std::runtime_error("proc/self/status: missing CapEff");
    return out;
}

/* The amdgpu driver's cap on what every process together pins (radiance's amdgpu_pin_cap): RAM
 * less 1/64 and 1.5 GiB, half of RAM less 1/64 below 3 GiB, unless amdgpu.no_system_mem_limit
 * lifts it. Null cap when lifted, or when the amdgpu module is not loaded. */
Json amdgpu_pin_cap(const fs::path& root, uint64_t mem_total_kb) {
    const fs::path module = root / "sys/module/amdgpu";
    if (!fs::is_directory(module)) return {{"loaded", false}, {"lifted", false}, {"cap_mib", nullptr}};
    std::string v;
    { std::ifstream f(module / "parameters/no_system_mem_limit"); f >> v; }
    const bool lifted = v == "Y" || v == "1";
    Json out = {{"loaded", true}, {"lifted", lifted}, {"cap_mib", nullptr}};
    if (lifted) return out;
    const uint64_t total = mem_total_kb * 1024, reserve = uint64_t(3) << 29;
    const uint64_t cap = total - (total >> 6);
    out["cap_mib"] = (cap < 2 * reserve ? cap >> 1 : cap - reserve) / 1048576;
    return out;
}

void check_caps(Json& values, const Json& baseline, const Json& caps, const Json& facts,
                const std::string& source) {
    if (!caps.is_object()) throw std::runtime_error(source + ": hard_caps must be a table");
    std::vector<std::pair<std::string, Json>> entries;
    flatten(caps, "hard_caps", entries);
    for (const auto& [key, cap] : entries) {
        const std::string target = key.substr(std::string("hard_caps.").size());
        if (target != "memory.host_pool_mib" && target != "memory.host_kv_mib" &&
            target != "memory.helper_budgets_mib")
            throw std::runtime_error(source + ": unknown cap " + key +
                                     " (allowed: hard_caps.memory.*)");
        const Field* field = field_for(target);
        if (target == "memory.host_kv_mib" && !cap.is_number_integer())
            throw std::runtime_error(source + ": " + key + ": hard cap must be integer MiB");
        validate_value(*field, cap, source + ":hard cap");
        auto actual = value_at(values, target);
        if (cap.is_array()) {
            if (cap.size() != actual.size())
                throw std::runtime_error(source + ": " + key + " length mismatch");
            for (size_t i = 0; i < cap.size(); ++i)
                if (actual[i].get<uint64_t>() > cap[i].get<uint64_t>())
                    throw std::runtime_error(source + ": hard cap refusal: " + target +
                                             "[" + std::to_string(i) + "]");
        } else if (actual.get<uint64_t>() > cap.get<uint64_t>()) {
            throw std::runtime_error(source + ": hard cap refusal: " + target);
        }
        // A site's cap cannot be looser than detected physical capacity.
        uint64_t physical = facts.at("host").at("mem_total_mib").get<uint64_t>();
        if ((target == "memory.host_pool_mib" || target == "memory.host_kv_mib") &&
            cap.get<uint64_t>() > physical)
            throw std::runtime_error(source + ": " + key + " exceeds detected RAM");
        const Json previous = value_at(baseline, target);
        if (cap.is_array()) {
            if (cap.size() != previous.size())
                throw std::runtime_error(source + ": hard cap baseline length mismatch: " + target);
            for (size_t i = 0; i < cap.size(); ++i)
                if (cap[i].get<uint64_t>() > previous[i].get<uint64_t>())
                    throw std::runtime_error(source + ": hard caps may only tighten: " + target);
        } else if (previous.is_string() && target == "memory.host_kv_mib") {
            // An expression has no numeric baseline until measured. Physical RAM bounds
            // the authored cap here; the final numeric resolution rechecks the actual size.
            (void)parse_host_kv_setting(previous);
        } else if (cap.get<uint64_t>() > previous.get<uint64_t>()) {
            throw std::runtime_error(source + ": hard caps may only tighten: " + target);
        }
    }
}

} // namespace

const std::vector<OptionField>& engine_option_fields() {
    static const std::vector<OptionField> all = [] {
        static constexpr std::string_view kPrefix = "/spec/processes/engine/";
        static const std::set<std::string> kSections = {"sampling", "limits", "chat", "lora", "vision", "tuning", "diagnostics"};
        std::vector<OptionField> out;
        // Amendment 14: a field that stands in for an environment variable is a resolver key like the flags are. It has no
        // flag; the engine sets the variable from it (rad0070).
        for (const auto& b : v2::kEnvBindings) {
            if (b.path.substr(0, kPrefix.size()) != kPrefix) continue;
            const std::string_view rest = b.path.substr(kPrefix.size());
            const auto slash = rest.find('/');
            if (slash == std::string_view::npos) continue;
            OptionField o;
            o.section = std::string(rest.substr(0, slash));
            o.name = std::string(rest.substr(slash + 1));
            o.key = o.section + "." + o.name;
            o.path = std::string(b.path);
            o.kind = std::string(b.kind);
            o.env = std::string(b.env);
            for (const auto& f : v2::kFields) if (f.path == b.path) o.doc = std::string(f.doc);
            out.push_back(std::move(o));
        }
        for (const auto& f : v2::kFields) {
            if (f.radiance_option.empty() || f.path.substr(0, kPrefix.size()) != kPrefix) continue;
            const std::string_view rest = f.path.substr(kPrefix.size());
            const auto slash = rest.find('/');
            if (slash == std::string_view::npos || !kSections.count(std::string(rest.substr(0, slash)))) continue;
            OptionField o;
            o.section = std::string(rest.substr(0, slash));
            o.name = std::string(rest.substr(slash + 1));
            o.key = o.section + "." + o.name;
            o.path = std::string(f.path);
            o.kind = std::string(f.kind);
            o.doc = std::string(f.doc);
            o.is_switch = f.radiance_switch;
            out.push_back(std::move(o));
        }
        return out;
    }();
    return all;
}


// The CPUs this process may run on: its affinity set (a cpuset or taskset narrows it, hardware_concurrency does not).
// The helpers are children of bc-serve and inherit it.
unsigned available_cpus() {
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    if (sched_getaffinity(0, sizeof allowed, &allowed) == 0 && CPU_COUNT(&allowed) > 0)
        return unsigned(CPU_COUNT(&allowed));
    return std::max(1u, std::thread::hardware_concurrency());
}

Json detect(const fs::path& root) {
    const auto kfd = root / "sys/class/kfd/kfd/topology/nodes";
    if (!fs::is_directory(kfd))
        throw std::runtime_error("KFD topology missing: " + kfd.string());
    std::vector<std::pair<uint64_t, fs::path>> nodes;
    for (const auto& entry : fs::directory_iterator(kfd)) {
        if (!entry.is_directory()) continue;
        auto name = entry.path().filename().string();
        if (name.empty() || name.find_first_not_of("0123456789") != std::string::npos)
            throw std::runtime_error("non-numeric KFD node directory: " + name);
        nodes.emplace_back(parse_uint_text(name, "KFD node"), entry.path());
    }
    std::sort(nodes.begin(), nodes.end());
    Json gpus = Json::array();
    std::set<std::string> bdfs;
    for (const auto& [node_number, path] : nodes) {
        const auto props = properties(path / "properties");
        const uint64_t version = pval(props, "gfx_target_version", path);
        if (version == 0) continue;  // KFD CPU node; not a HIP device.
        const uint64_t major = version / 10000;
        const uint64_t minor = (version / 100) % 100;
        const uint64_t stepping = version % 100;
        const std::string arch = "gfx" + std::to_string(major) +
                                 std::to_string(minor) + std::to_string(stepping);
        const std::string bdf =
            pci_bdf(pval(props, "domain", path), pval(props, "location_id", path));
        if (!bdfs.insert(bdf).second)
            throw std::runtime_error("duplicate KFD PCI locator " + bdf);
        auto pci = root / "sys/bus/pci/devices" / bdf;
        Json gpu = {
            {"kfd_node", node_number}, {"hip_ordinal", gpus.size()},
            {"arch", arch}, {"gfx_target_version", version},
            {"simd_count", pval(props, "simd_count", path)},
            {"bdf", bdf},
            {"drm_render_minor", pval(props, "drm_render_minor", path)},
            {"vram_total_mib", read_uint(pci / "mem_info_vram_total") / 1048576},
            {"vram_used_mib", read_uint(pci / "mem_info_vram_used") / 1048576},
            {"current_link_speed", read_text(pci / "current_link_speed")},
            {"current_link_width", read_uint(pci / "current_link_width")},
            {"max_link_speed", read_text(pci / "max_link_speed")},
            {"max_link_width", read_uint(pci / "max_link_width")}
        };
        const auto numa_s = read_text(pci / "numa_node");
        int numa = -1;
        try { numa = std::stoi(numa_s); }
        catch (...) { throw std::runtime_error(pci.string() + ": invalid numa_node"); }
        gpu["numa_node"] = numa;
        const auto total = gpu.at("vram_total_mib").get<uint64_t>();
        const auto used = gpu.at("vram_used_mib").get<uint64_t>();
        if (used > total) throw std::runtime_error(bdf + ": used VRAM exceeds total");
        gpu["vram_available_mib"] = total - used;
        // Trim the newline in the sysfs speed string.
        for (const char* k : {"current_link_speed", "max_link_speed"}) {
            auto s = gpu[k].get<std::string>();
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            gpu[k] = s;
        }
        gpus.push_back(std::move(gpu));
    }
    auto mem = parse_meminfo(root / "proc/meminfo");
    struct statvfs st {};
    const auto shm = root / "dev/shm";
    if (::statvfs(shm.c_str(), &st))
        throw std::runtime_error("cannot statvfs " + shm.string());
    return {
        {"source", "kfd+sysfs+proc+statvfs+cgroup"},
        {"gpus", gpus},
        {"host", {
            {"mem_total_mib", mem.at("MemTotal")},
            {"mem_available_mib", mem.at("MemAvailable")},
            {"mem_free_mib", mem.at("MemFree")},
            {"swap_total_mib", mem.at("SwapTotal")},
            {"shm_total_mib", (uint64_t(st.f_blocks) * st.f_frsize) / 1048576},
            {"shm_available_mib", (uint64_t(st.f_bavail) * st.f_frsize) / 1048576},
            {"cpu_count", available_cpus()},
            {"memory_cgroups", memory_cgroups(root)},
            {"memlock", memlock(root)},
            {"amdgpu_pin", amdgpu_pin_cap(root, mem.at("MemTotal_kB").get<uint64_t>())}
        }}
    };
}

Json schema_defaults() {
    Json out = Json::object();
    for (const auto& f : schema_fields())
        if (!f.fallback.is_null()) out[f.key] = f.fallback;
    return out;
}
Json json_schema() {
    Json root = {
        {"$schema", "https://json-schema.org/draft/2020-12/schema"},
        {"title", "BigCherry serving manifest input v1"}, {"type", "object"},
        {"additionalProperties", false}, {"properties", Json::object()}
    };
    for (const auto& f : schema_fields()) {
        Json prop = Json::object();
        if (f.kind == "host_kv_setting") {
            prop["oneOf"] = Json::array({Json{{"type", "integer"}, {"minimum", 0}, {"maximum", UINT32_MAX}},
                Json{{"type", "string"}, {"pattern", "^(auto|[0-9]+(\\.[0-9]+)?x (kv|session))$"}}});
        } else if (f.kind == "host_system_reserve") {
            prop["oneOf"] = Json::array({Json{{"type", "integer"}, {"minimum", 0}, {"maximum", UINT32_MAX}},
                Json{{"type", "number"}, {"exclusiveMinimum", 0}, {"exclusiveMaximum", 1}}});
        } else if (f.kind == "integer" || f.kind == "integer_array") {
            prop["type"] = f.kind == "integer" ? "integer" : "array";
            Json item = {{"type", "integer"}, {"minimum", f.lo}, {"maximum", f.hi}};
            if (f.kind == "integer") prop.update(item);
            else prop["items"] = item;
        } else if (f.kind == "string_array") {
            prop["type"] = "array";
            prop["items"] = {{"type", "string"}, {"minLength", 1}};
        } else {
            prop["type"] = f.kind;
            if (f.kind == "string") prop["minLength"] = 1;
        }
        if (!f.choices.empty()) prop["enum"] = f.choices;
        if (!f.fallback.is_null()) prop["default"] = f.fallback;
        prop["x-origin"] = f.origin;
        prop["x-class"] = f.category;
        prop["x-lifecycle"] = f.lifecycle;
        if (f.derived) prop["readOnly"] = true;
        const auto dot = f.key.find('.');
        if (dot == std::string::npos) {
            root["properties"][f.key] = prop;
            if (f.fallback.is_null() && !f.derived && !f.optional)
                root["required"].push_back(f.key);
        } else {
            const std::string section = f.key.substr(0, dot);
            const std::string key = f.key.substr(dot + 1);
            if (!root["properties"].contains(section))
                root["properties"][section] = {
                    {"type", "object"}, {"additionalProperties", false},
                    {"properties", Json::object()}
                };
            root["properties"][section]["properties"][key] = prop;
            if (f.fallback.is_null() && !f.derived && !f.optional &&
                (section == "engine" || section == "handoff")) {
                auto& group = root["properties"][section];
                if (!group.contains("required")) group["required"] = Json::array();
                group["required"].push_back(key);
            }
        }
    }
    // Site-only constraint namespace; it never becomes a resolved value.
    Json caps = {{"type", "object"}, {"additionalProperties", false},
                 {"properties", Json::object()}};
    Json mem = {{"type", "object"}, {"additionalProperties", false},
                {"properties", Json::object()}};
    for (const auto& key : {"host_pool_mib", "host_kv_mib",
                            "helper_budgets_mib"}) {
        const auto* f = field_for("memory." + std::string(key));
        Json prop = {{"type", f->kind == "integer_array" ? "array" : "integer"}};
        Json range = {{"type", "integer"}, {"minimum", f->lo}, {"maximum", f->hi}};
        if (f->kind == "integer_array") prop["items"] = range;
        else { prop["minimum"] = f->lo; prop["maximum"] = f->hi; }
        mem["properties"][key] = prop;
    }
    caps["properties"]["memory"] = mem;
    caps["description"] = "site file only; maxima can only tighten";
    root["properties"]["hard_caps"] = caps;
    const auto* reserve = field_for("memory.host_reserve_mib");
    root["properties"]["hard_floors"] = {
        {"type", "object"}, {"additionalProperties", false},
        {"description", "site file only; minima can only raise"},
        {"properties", {{"memory", {{"type", "object"}, {"additionalProperties", false},
            {"properties", {{"host_reserve_mib", {{"type", "integer"}, {"minimum", reserve->lo},
                                                  {"maximum", reserve->hi}}}}}}}}}};
    return root;
}

std::optional<std::string> layered_string(const Options& options, const std::string& section, const std::string& key) {
    const std::string dotted = section + "." + key + "=";
    for (auto it = options.sets.rbegin(); it != options.sets.rend(); ++it)
        if (it->starts_with(dotted)) {
            const std::string text = it->substr(dotted.size());
            const Json parsed = Json::parse(text, nullptr, false);
            return parsed.is_string() ? parsed.get<std::string>() : text;
        }
    for (const fs::path* file : {&options.profile, &options.site}) {
        const Json layer = read_toml(*file);
        if (layer.contains(section) && layer.at(section).is_object() && layer.at(section).contains(key) &&
            layer.at(section).at(key).is_string())
            return layer.at(section).at(key).get<std::string>();
    }
    return std::nullopt;
}

// Whether the model's routed experts are W4NL64: the form the helper serves with the engine's own expert block, pre-queued per row class.
// Read from the container's encoding of the first complete expert, as the planner does; false when the file cannot be read.
bool helper_experts_are_native_w4(const std::string& model) {
    bc::experts::Container container;
    if (!container.open(model.c_str())) return false;
    for (uint32_t l = 0; l < container.layers; ++l)
        for (uint32_t e = 0; e < container.experts; ++e)
            if (container.weight(l, e, 0) && container.weight(l, e, 1)) {
                MoeExpertDesc d{};
                return bc::experts::describe_expert(container, l, e, &d) && d.weight.format == MOE_FMT_W4NL64;
            }
    return false;
}

Calibration calibration_of(const Resolved& r, const std::filesystem::path& cache) {
    Calibration c = Calibration::standard(cache);
    if (!r.layout_calibration.empty())
        c.add_layout(r.values.at("layout").at("name").get<std::string>(), r.layout_calibration);
    return c;
}

Resolved resolve(const Options& options, const Json& facts, const NativeEngineSettings* native) {
    Json values = Json::object(), provenance = Json::object();
    for (const auto& f : schema_fields())
        if (!f.fallback.is_null())
            put(values, provenance, f, f.fallback, "schema-default", f.origin);
    const Json site = read_toml(options.site), profile = read_toml(options.profile);
    if (profile.contains("hard_caps"))
        throw std::runtime_error(options.profile.string() + ": hard_caps: site-only; profile cannot change hard caps");
    if (profile.contains("hard_floors"))
        throw std::runtime_error(options.profile.string() + ": hard_floors: site-only; profile cannot change hard floors");
    std::string name = exists(values, "layout.name") && value_at(values, "layout.name").is_string()
                           ? value_at(values, "layout.name").get<std::string>() : std::string();
    name = selection_name(site, name);
    name = selection_name(profile, name);
    for (const auto& set : options.sets) {
        auto eq = set.find('=');
        if (eq == std::string::npos || eq == 0)
            throw std::runtime_error("--set expects dotted.key=value");
        if (set.substr(0, eq) == "layout.name")
            name = parse_set("layout.name", set.substr(eq + 1)).get<std::string>();
    }
    if (name.empty())
        throw std::runtime_error("layout.name is required: name a layout in the site or profile, or --set layout.name=NAME "
                                 "(no default layout)");
    const auto layout = recipe_for(name, options);
    const Json layout_calibration = options.inspected ? options.inspected->x.calibration : Json::array();
    const auto calibration_here = [&] {
        Calibration c = Calibration::standard(options.calibration_cache);
        if (!layout_calibration.empty()) c.add_layout(name, layout_calibration);
        return c;
    };
    std::set<std::string> used;
    Json engine = Json::array();
    for (const auto& [arch, count] : layout.engine_groups)
        for (const auto& g : choose(facts, arch, used, count)) engine.push_back(g);
    Json engine_cards = Json::array();
    for (const auto& g : engine) engine_cards.push_back(g.at("bdf"));
    Json cards = Json::array(), budgets = Json::array(), selected = Json::array(), group_of = Json::array();
    std::vector<bool> budget_derived;   /* no budget-mib: re-derived below from the card and the helper's own footprint */
    for (size_t gi = 0; gi < layout.groups.size(); ++gi) {
        const HelperGroup& group = layout.groups[gi];
        for (const auto& g : choose(facts, group.arch, used, group.count < 0 ? kEveryCard : size_t(group.count))) {
            const uint64_t limit = g.at("vram_total_mib").get<uint64_t>() - std::min<uint64_t>(
                g.at("vram_total_mib").get<uint64_t>(), arch_info(g.at("arch")).reserve_mib);
            cards.push_back(g.at("bdf")); budgets.push_back(group.budget_mib ? group.budget_mib : limit);
            selected.push_back(g); group_of.push_back(gi); budget_derived.push_back(group.budget_mib == 0);
        }
    }
    const bool engine_only = cards.empty();
    auto derived = [&](const std::string& key, const Json& v,
                       const std::string& detail, Json inputs = Json::array()) {
        put(values, provenance, *field_for(key), v, "discovered", detail, inputs);
    };
    derived("layout.engine_cards", engine_cards,
            "KFD and PCI inventory, " + name, Json::array({"layout.name", "facts.gpus"}));
    derived("layout.helper_cards", cards, "KFD and PCI inventory, " + name,
            Json::array({"layout.name", "facts.gpus"}));
    if (layout.engine_groups.size() > 1)
        derived("layout.rank_devices", engine_cards, "KFD and PCI inventory, " + name + " engine groups",
                Json::array({"layout.engine_cards"}));
    derived("memory.helper_budgets_mib", budgets,
            "layout " + name + " (" + layout.source + ")" + " (interim; RSC03)",
            Json::array({"layout.name", "facts.gpus"}));
    derived("handoff.placement", layout.tail ? "tail" : "roundrobin",
            "layout " + name + " (" + layout.source + ")",
            Json::array({"layout.name"}));
    derived("helper.count", cards.size(), "RSC05 KFD selection",
            Json::array({"layout.helper_cards"}));
    derived("helper.engine_ranks", engine_cards.size(), "layout engine count",
            Json::array({"layout.engine_cards"}));
    put(values, provenance, *field_for("engine.tp"), engine_cards.size(), "derived",
        "layout engine count: one rank per engine card", Json::array({"layout.engine_cards"}));
    if (layout.tp_wire)
        put(values, provenance, *field_for("engine.tp_wire"), *layout.tp_wire, "discovered",
            "layout " + name + " (" + layout.source + ")" + " tp-wire", Json::array({"layout.name"}));
    // The layout's own settings (tuning.tp_ownership, service.*, ...): a policy layer under the site and profile, which
    // override it, with the same strict key and type checks as a profile.
    if (!layout.settings.empty())
        layer(values, provenance, layout.settings, "profile", "layout " + name + " (" + layout.source + ")");
    const Json baseline_values = values;
    layer(values, provenance, site, "site", options.site.empty() ? "site" : options.site.string());
    layer(values, provenance, profile, "profile",
          options.profile.empty() ? "profile" : options.profile.string());
    for (const auto& set : options.sets) {
        const auto eq = set.find('=');
        if (eq == std::string::npos || eq == 0)
            throw std::runtime_error("--set expects dotted.key=value");
        const std::string key = set.substr(0, eq);
        if (key.rfind("hard_caps.", 0) == 0)
            throw std::runtime_error("--set " + key + ": hard caps are site-only");
        const Field* f = field_for(key);
        if (!f) throw std::runtime_error("--set: unknown key " + key +
                                         " (nearest valid key: " + closest(key) + ")");
        if (f->derived)
            throw std::runtime_error("--set " + key + ": derived, cannot override");
        put(values, provenance, *f, parse_set(key, set.substr(eq + 1)),
            "cli", "--set", Json::array({set}));
    }
    // Mutable telemetry is session state, never runtime-bundle data. The
    // owner supplies run_dir; derive only when the effective config/site/
    // profile/CLI did not state a histogram (including explicit "off").
    if (!engine_only && !exists(values, "handoff.histogram") && !options.run_dir.empty()) {
        const fs::path histogram = fs::absolute(options.run_dir) / "heat.live";
        put(values, provenance, *field_for("handoff.histogram"), histogram.lexically_normal().string(),
            "derived", "session run directory (portable heat.live default)",
            Json::array({"session.run_dir"}));
        // The live policy needs fresh heat; never overwrite a period from
        // the config, site, profile or CLI.
        if (provenance.at("handoff.histogram_period_s").at("origin") == "schema-default")
            put(values, provenance, *field_for("handoff.histogram_period_s"), 1,
                "derived", "1-second recording for live heat policy",
                Json::array({"handoff.histogram"}));
    }
    // A native W4 helper pre-queues each small lane at one fixed row count and runs every request that fits it at that capacity, so a
    // capacity above the step's live rows is dead work on every layer. A decode step is one verify pass of the draft depth plus the token
    // it verifies: unless the config states small_rows, take that width (never above the schema default). The private lane and the other
    // helper formats keep the schema default.
    if (!engine_only && provenance.at("handoff.small_rows").at("origin") == "schema-default" &&
        exists(values, "engine.model") && value_at(values, "engine.model").is_string() &&
        value_at(values, "handoff.prequeue") != "off") {
        const Json depth = native && native->speculative_tokens ? Json(uint64_t(*native->speculative_tokens))
                                                                : value_at(values, "engine.num_speculative_tokens");
        const uint64_t verify = depth.get<uint64_t>() + 1u;
        if (verify < value_at(values, "handoff.small_rows").get<uint64_t>() &&
            helper_experts_are_native_w4(value_at(values, "engine.model").get<std::string>()))
            put(values, provenance, *field_for("handoff.small_rows"), verify, "derived",
                "the MTP verify width of a native W4 helper: engine.num_speculative_tokens + 1 rows a decode step",
                Json::array({"engine.num_speculative_tokens", "engine.model", "handoff.prequeue"}));
    }
    if (value_at(values, "layout.name") != name)
        throw std::runtime_error("layout.name: resolution inconsistency");
    if (!exists(values, "helper.combine_threads")) {
        // Not set by any layer: the calibrated ceiling, held to the CPUs this host has (the worker clamps to the same
        // count), so a smaller host resolves instead of refusing a literal it never chose.
        const Calibration calibration = calibration_here();
        const Calibrated ceiling = calibration.get("calibration.combine_threads.max",
            CalibrationMatch{"", name, value_at(values, "service.objective").get<std::string>()});
        if (!ceiling.value.is_number_integer() || ceiling.value.get<int64_t>() < 1)
            throw std::runtime_error("calibration.combine_threads.max: expected a positive integer");
        const uint64_t cpus = facts.at("host").at("cpu_count").get<uint64_t>();
        const uint64_t threads = std::max<uint64_t>(1, std::min(ceiling.value.get<uint64_t>(), cpus));
        put(values, provenance, *field_for("helper.combine_threads"), threads, "derived",
            "min(" + std::to_string(ceiling.value.get<uint64_t>()) + ", " + std::to_string(cpus) + " discovered CPUs); " +
            ceiling.describe("calibration.combine_threads.max"),
            Json::array({"facts.host.cpu_count", "calibration.combine_threads.max"}));
    }
    // An omitted budget-mib (RAD49): the EXPERT budget is the card's VRAM less its archs.yaml reserve-mib less the helper's own
    // device memory besides its arena (its lanes, pointer banks, slot map and one incoming slot, worker_footprint.h, the
    // definition the worker checks its allocations against), so the owner planner (plan_owners) and the helper's arena agree.
    // Only while no site, profile or --set gave the budgets; the lanes follow the resolved hand-off and power-save settings.
    if (std::find(budget_derived.begin(), budget_derived.end(), true) != budget_derived.end() &&
        provenance.contains("memory.helper_budgets_mib") &&
        provenance.at("memory.helper_budgets_mib").at("origin") == "discovered" && exists(values, "engine.model")) {
        const std::string model = value_at(values, "engine.model").get<std::string>();
        bc::experts::Container container;
        MoeShape cs{};
        if (!container.open(model.c_str()) || !bc::experts::container_shape(container, &cs))
            throw std::runtime_error("memory.helper_budgets_mib: cannot read the model container " + model +
                                     " to derive the helpers' expert budgets (routed models require n_expert_used)");
        namespace fp = r3::worker_footprint;
        const fp::Shape shape{container.layers, cs.experts, cs.hidden, cs.intermediate,
                              cs.top_k, r3::moe_shm::kActGroup};
        uint64_t largest = 0;
        for (uint32_t l = 0; l < container.layers; ++l)
            for (uint32_t e = 0; e < container.experts; ++e)
                if (container.weight(l, e, 0) && container.weight(l, e, 1)) {
                    const int64_t b = bc::experts::laid_out_bytes(container, true, l, e);
                    if (b <= 0) throw std::runtime_error("memory.helper_budgets_mib: an expert has no device layout size");
                    largest = std::max(largest, uint64_t(b));
                }
        // The lanes the helpers will prepare: the helper_common section the manifest emits for these values (its small-lane
        // classes and power save, helper_profile.yaml with the resolved rows) and the hand-off rows -- the settings the worker
        // reads (v1 helper settings) and sizes its lanes with through the same worker_footprint.h functions.
        const Json common = helper_common_settings(values);
        std::vector<uint32_t> small_lanes;
        for (const auto& v : common.at("lanes").at("small_lanes")) small_lanes.push_back(v.get<uint32_t>());
        const bool power_save = common.at("runtime").at("power_save").get<bool>();
        const uint32_t max_rows = uint32_t(value_at(values, "handoff.max_rows").get<uint64_t>());
        const fp::SmallClasses classes =
            fp::small_classes(small_lanes, uint32_t(value_at(values, "handoff.small_rows").get<uint64_t>()), max_rows);
        Json derived_budgets = value_at(values, "memory.helper_budgets_mib");
        std::string tail_note;
        Json inputs = Json::array({"layout.name", "facts.gpus", "engine.model", "handoff.max_rows", "handoff.small_rows",
                                   "helper.power_save", "helper_profile.yaml lanes/small_lanes"});
        for (size_t i = 0; i < selected.size(); ++i) {
            if (!budget_derived[i]) continue;
            const fp::Lanes lanes = fp::lanes_for(classes, max_rows, uint32_t(cards.size()), uint32_t(i),
                                                  uint32_t(engine_cards.size()), power_save);
            const uint64_t fixed = fp::fixed_bytes(shape, lanes, fp::stride_bound(largest));
            const uint64_t mib = 1ull << 20;
            const uint64_t card = selected[i].at("vram_total_mib").get<uint64_t>() * mib;
            const uint64_t reserve = arch_info(selected[i].at("arch")).reserve_mib * mib;
            const uint64_t budget = fp::expert_budget_bytes(card, reserve, fixed) / mib;
            if (!budget)
                throw std::runtime_error("memory.helper_budgets_mib[" + std::to_string(i) + "]: the " +
                                         selected[i].at("arch").get<std::string>() + " card's VRAM less its reserve does not "
                                         "hold the helper's own lanes, pointer banks and slot map");
            derived_budgets[i] = budget;
            // The tail group's share (no budget-mib on it): what the calibration records say it can serve without
            // outrunning the slowest head (tail_budget.h). No record: the full derived budget, as before.
            if (layout.tail && group_of[i].get<size_t>() + 1 == layout.groups.size()) {
                std::vector<std::string> head_archs;
                for (size_t j = 0; j < selected.size(); ++j)
                    if (group_of[j].get<size_t>() + 1 != layout.groups.size() &&
                        std::find(head_archs.begin(), head_archs.end(), selected[j].at("arch").get<std::string>()) == head_archs.end())
                        head_archs.push_back(selected[j].at("arch").get<std::string>());
                const Calibration calibration = calibration_here();
                const CalibrationMatch at{"", name, value_at(values, "service.objective").get<std::string>()};
                if (const auto share = tail_share(calibration, at, selected[i].at("arch").get<std::string>(), head_archs)) {
                    derived_budgets[i] = scale_budget_mib(budget, share->ppm);
                    for (const auto& in : share->inputs) inputs.push_back(in);
                    tail_note += "; tail helper " + std::to_string(i) + " keeps " + std::to_string(share->ppm) + " ppm of " +
                                 std::to_string(budget) + " MiB (" + share->detail + ")";
                }
            }
            // Last, the card itself: what its measuring helper found free for the arena (the plugin's scratch and the
            // runtime can exceed reserve-mib).
            const std::string record = helper_memory::key(name, i, selected[i].at("arch").get<std::string>());
            const uint64_t capped = helper_memory::capped_mib(derived_budgets[i].get<uint64_t>(),
                                                              helper_memory::recorded_room(options.helper_memory, record));
            if (capped != derived_budgets[i].get<uint64_t>()) {
                tail_note += "; helper " + std::to_string(i) + " measured " + std::to_string(capped) +
                             " MiB free for its experts, under the " + std::to_string(derived_budgets[i].get<uint64_t>()) +
                             " MiB derived (" + options.helper_memory.string() + ")";
                derived_budgets[i] = capped;
            }
        }
        put(values, provenance, *field_for("memory.helper_budgets_mib"), derived_budgets, "derived",
            "card VRAM less archs.yaml reserve-mib less the helper's lanes, pointer banks, slot map and incoming slot "
            "(worker_footprint.h)" + tail_note, inputs);
    }
    {
        // The host RAM reserve: calibrated rule parameters for this layout and objective, then the site's floor.
        const Calibration calibration = calibration_here();
        const CalibrationMatch at{"", name, value_at(values, "service.objective").get<std::string>()};
        const Calibrated floor = calibration.get("calibration.host_reserve.floor_mib", at);
        const Calibrated fraction = calibration.get("calibration.host_reserve.total_fraction_ppm", at);
        if (!floor.value.is_number_integer() || floor.value.get<int64_t>() < 0 || !fraction.value.is_number_integer() ||
            fraction.value.get<int64_t>() < 0 || fraction.value.get<int64_t>() >= 1000000)
            throw std::runtime_error("calibration.host_reserve: floor_mib must be a whole MiB count and "
                                     "total_fraction_ppm an integer in [0, 1000000)");
        const uint64_t total = facts.at("host").at("mem_total_mib").get<uint64_t>();
        const uint64_t ppm = fraction.value.get<uint64_t>();
        const uint64_t scaled = total / 1000000 * ppm + (total % 1000000 * ppm + 999999) / 1000000;   // ceil, no overflow
        const uint64_t system_reserve = host_system_reserve_mib(value_at(values, "memory.host_system_reserve"), total);
        const uint64_t reserve = std::max({floor.value.get<uint64_t>(), scaled, system_reserve});
        const Field& field = *field_for("memory.host_reserve_mib");
        put(values, provenance, field, reserve, "calibrated",
            "memory.host_system_reserve=" + value_at(values, "memory.host_system_reserve").dump() + "; max(system reserve, " + std::to_string(floor.value.get<uint64_t>()) + " MiB, " + std::to_string(ppm) + " ppm x " +
            std::to_string(total) + " MiB MemTotal); " + floor.describe("calibration.host_reserve.floor_mib") +
            "; " + fraction.describe("calibration.host_reserve.total_fraction_ppm"),
            Json::array({"memory.host_system_reserve", "facts.host.mem_total_mib", "calibration.host_reserve.floor_mib",
                         "calibration.host_reserve.total_fraction_ppm"}));
        put(values, provenance, *field_for("memory.host_system_reserve"), system_reserve, "derived",
            "memory.host_system_reserve=" + value_at(values, "memory.host_system_reserve").dump() +
            ": resolved MiB from MemTotal; contract owner setting");
        if (site.contains("hard_floors")) {
            const Json& floors = site.at("hard_floors");
            std::vector<std::pair<std::string, Json>> entries;
            if (!floors.is_object()) throw std::runtime_error(options.site.string() + ": hard_floors must be a table");
            flatten(floors, "hard_floors", entries);
            for (const auto& [key, v] : entries) {
                if (key != "hard_floors.memory.host_reserve_mib")
                    throw std::runtime_error(options.site.string() + ": unknown floor " + key +
                                             " (allowed: hard_floors.memory.host_reserve_mib)");
                validate_value(field, v, options.site.string() + ":hard floor");
                if (v.get<uint64_t>() > total)
                    throw std::runtime_error(options.site.string() + ": " + key + " exceeds detected RAM");
                if (v.get<uint64_t>() > reserve)
                    put(values, provenance, field, v, "site",
                        options.site.string() + ": hard floor raises the calibrated reserve of " +
                        std::to_string(reserve) + " MiB",
                        Json::array({options.site.string() + ":" + key, "calibration.host_reserve.floor_mib",
                                     "calibration.host_reserve.total_fraction_ppm"}));
            }
        }
    }
    if (layout.tail && value_at(values, "memory.helper_budgets_mib").empty())
        throw std::runtime_error("memory.helper_budgets_mib: missing tail helper");


    // Preserve authored intent while the engine's measuring start gets only staging enabled.
    const Json host_kv_request = value_at(values, "memory.host_kv_mib");
    if (host_kv_request.is_string())
        put(values, provenance, *field_for("memory.host_kv_mib"), kHostKvProbeMib, "derived",
            "memory.host_kv_mib=" + host_kv_request.dump() + ": measuring-start staging probe");

    const auto native_value = [&](const char* key, const Json& value) {
        Field field = *field_for(key);
        // The native parser has already validated the RoPE syntax.
        if (field.key == "engine.rope_scaling")
            field.choices.clear();
        if (field.key == "engine.checkpoint_interval")
            field.lo = 0;
        // Radiance's measured "auto" n-gram placement is an authored intent: the engine's measuring start decides the tier
        // and the owner seals it (rad0011 rank receipt); the resolver carries the intent until then.
        if (field.key == "engine.ngram_placement")
            field.choices.push_back("auto");
        const bool undecided = field.key == "engine.ngram_placement" && value == "auto";
        put(values, provenance, field, value, "native",
            undecided ? "sealed Radiance YAML: auto, an intent; the engine's measuring start chooses ram, disk or vram and the "
                        "sealed manifest carries that tier (derived, rad0011 rank receipt)"
                      : "sealed Radiance YAML (matched native parser)");
    };
    if (native) {
        // reconcile_native_config (session.cpp) refuses an unset depth or RoPE scaling before the resolver is reached.
        native_value("engine.port", native->port);
        if (native->max_context)
            native_value("service.max_context", native->max_context);
        else
            put(values, provenance, *field_for("service.max_context"), value_at(values, "service.max_context"), "derived",
                "no max-model-len: the engine's measuring start decides it; this is a placeholder until then");
        native_value("service.max_sessions", native->max_sequences);
        native_value("engine.max_num_batched_tokens", native->max_batched_tokens);
        native_value("engine.checkpoint_interval", native->checkpoint_interval);
        native_value("engine.placement", native->placement);
        native_value("engine.ngram_placement", native->ngram_placement);
        native_value("engine.kv_cache_dtype", native->kv_dtype);
        native_value("engine.num_speculative_tokens", native->speculative_tokens.value());
        native_value("engine.rope_scaling", native->rope_scaling);
        native_value("engine.prefix_resume", native->prefix_resume);
        // The YAML is the one source, and the engine's parser the one list of names: a value from anywhere else
        // would never reach the engine.
        if (provenance.contains("engine.kv_cache_method"))
            throw std::runtime_error(
                "engine.kv_cache_method: set by " +
                provenance.at("engine.kv_cache_method").at("origin").get<std::string>() +
                ", which the engine never reads; state kv-cache-method in the native YAML (models.<id>.kv-cache-method)");
        if (!native->kv_cache_method.empty()) native_value("engine.kv_cache_method", native->kv_cache_method);
        if (native->prefix_cache) {
            values.at("engine").erase("no_prefix_cache");
            provenance.erase("engine.no_prefix_cache");
        } else {
            native_value("engine.no_prefix_cache", "on");
        }
        // The YAML is the one source of the tuning options: nothing else (config, site, profile, --set) sets them.
        for (const auto& field : kNativeTuningFields) {
            const char* name = field.name;
            if (values.contains("tuning") && values.at("tuning").contains(name)) {
                values.at("tuning").erase(name);
                provenance.erase(std::string("tuning.") + name);
            }
        }
        for (const auto& [name, value] : native->tuning)
            native_value(("tuning." + name).c_str(), value);
        if (native->prefill_interleave) {
            native_value("tuning.prefill_interleave", *native->prefill_interleave);
        } else {
            if (values.contains("tuning")) {
                values.at("tuning").erase("prefill_interleave");
                if (values.at("tuning").empty()) values.erase("tuning");
            }
            provenance.erase("tuning.prefill_interleave");
        }
    }

    // Canonical derived engine option names. There is no argv/env conversion.
    auto alias = [&](const std::string& key, const Json& v,
                     const std::string& source, const std::string& input) {
        put(values, provenance, *field_for(key), v, "derived", source,
            Json::array({input}));
    };
    alias("engine.max_num_seqs", value_at(values, "service.max_sessions"),
          "RSC01 service/session projection", "service.max_sessions");
    alias("engine.max_model_len", value_at(values, "service.max_context"),
          "RSC01 service/context projection", "service.max_context");
    alias("engine.host_pool_mib", value_at(values, "memory.host_pool_mib"),
          "RSC01 memory/pool projection", "memory.host_pool_mib");
    alias("engine.prefix_cache_mib", value_at(values, "memory.host_kv_mib"),
          "RSC01 memory/host KV projection", "memory.host_kv_mib");
    alias("engine.host_headroom_mib", value_at(values, "memory.host_reserve_mib"),
          "RSC03 memory/reserve projection: one reserve for the plan and the engine", "memory.host_reserve_mib");
    // Exchange providers first for TP, then the engine architecture's plugins (archs.yaml), each engine card's mailbox library when helpers exist, then ref.
    {
        // every engine group's plugins, in rank order and once each (a mixed world loads each architecture's libraries)
        std::string exchanges, stems, archs, mailboxes;
        // A config that states no server.kernels gets the card types' engine-plugins; a stated list is checked and kept.
        const bool stated = native && !native->kernels.empty();
        size_t world = 0;
        for (const auto& group : layout.engine_groups) world += group.second;
        std::set<std::string> have;
        for (const auto& [arch, count] : layout.engine_groups) {
            archs += (archs.empty() ? "" : "+") + arch;
            const ArchInfo info = arch_info(arch);
            if (world > 1) {
                if (info.exchange.empty())
                    throw std::runtime_error("archs.yaml: " + arch + " has no exchange library");
                const auto exchange = info.exchange.substr(0, info.exchange.rfind(".so"));
                if (have.insert(exchange).second) exchanges += exchange + ",";
                if (stated) {
                    const auto& list = native->kernels;
                    const auto provider = std::find(list.begin(), list.end(), exchange);
                    if (provider == list.end())
                        throw std::runtime_error("native config admission: kernel list lacks topology plugin " + exchange);
                    for (const auto& plugin : info.plugins) {
                        const auto stem = plugin.substr(0, plugin.rfind(".so"));
                        if (std::find(list.begin(), provider, stem) != provider)
                            throw std::runtime_error("native config admission: " + exchange + " must precede " + stem);
                    }
                }
            }
            const bool compose = native && !stated;
            if (compose && info.engine_plugins.empty())
                throw std::runtime_error("archs.yaml: " + arch + " has no engine-plugins; state server.kernels");
            for (const std::string& plugin : compose ? info.engine_plugins : info.plugins) {
                const std::string stem = plugin.substr(0, plugin.rfind(".so"));
                if (have.insert(stem).second) stems += (stems.empty() ? "" : ",") + stem;
            }
            if (engine_only) continue;
            if (info.mailbox.empty())
                throw std::runtime_error("archs.yaml: " + arch + " has no mailbox library");
            const std::string mailbox = info.mailbox.substr(0, info.mailbox.rfind(".so"));
            if (have.insert(mailbox).second) mailboxes += "," + mailbox;
        }
        const std::string required = exchanges + stems + mailboxes + ",libref";
        if (stated) {
            std::istringstream tokens(required);
            for (std::string kernel; std::getline(tokens, kernel, ',');)
                if (std::find(native->kernels.begin(), native->kernels.end(), kernel) == native->kernels.end())
                    throw std::runtime_error("native config admission: kernel list lacks topology plugin " + kernel);
            std::string order;
            for (const auto& kernel : native->kernels)
                order += (order.empty() ? "" : ",") + kernel;
            native_value("engine.kernels", order);
        } else if (native) {
            alias("engine.kernels", required, "engines/radiance/archs.yaml " + archs + " engine-plugins",
                  "layout.engine_cards");
        } else {
            alias("engine.kernels", required,
                  "engines/radiance/archs.yaml " + archs + " plugin; launcher ENGINE_KERNELS",
                  "layout.engine_cards");
        }
    }

    for (const char* key : {"engine.model", "engine.radiance_home"})
        if (!exists(values, key))
            throw std::runtime_error(std::string("missing required key: ") + key);
    for (const auto& field : schema_fields())
        if (!field.optional && !exists(values, field.key))
            throw std::runtime_error("missing required key: " + field.key +
                                     " (" + field.origin + ")");
    // The handoff files belong to a configuration with helpers; an engine-only one has no use for them.
    for (const char* key : {"handoff.heat", "handoff.heat_form", "handoff.histogram"})
        if (!engine_only && !exists(values, key))
            throw std::runtime_error(std::string("missing required key: ") + key + " (" + field_for(key)->origin + ")");
    if (value_at(values, "engine.tp").get<size_t>() > 1 && !exists(values, "engine.tp_wire"))
        throw std::runtime_error("missing required key: engine.tp_wire (a multi-card engine needs its all-reduce transport)");
    const auto max_rows = value_at(values, "handoff.max_rows").get<uint64_t>();
    const auto small = value_at(values, "handoff.small_rows").get<uint64_t>();
    // A stated ladder replaces small_rows (worker_footprint.h small_classes), so only the single lane is held to max_rows.
    if (!exists(values, "handoff.small_lanes")) {
        if (small > max_rows)
            throw std::runtime_error("handoff: require small_rows <= max_rows");
    } else {
        const std::string by = provenance.at("handoff.small_rows").at("origin").get<std::string>();
        if (by != "schema-default" && by != "derived")
            throw std::runtime_error("handoff: state small_lanes or small_rows, not both (small_rows is set by " + by + ")");
    }
    const auto shm = value_at(values, "handoff.shm").get<std::string>();
    if (shm[0] != '/' || shm.size() <= 1 || shm.find('/', 1) != std::string::npos)
        throw std::runtime_error("handoff.shm must be a POSIX shm name /name");
    const auto hcount = value_at(values, "helper.count").get<size_t>();
    const auto hindex = value_at(values, "helper.index").get<size_t>();
    if (hindex >= std::max<size_t>(hcount, 1))
        throw std::runtime_error("helper.index must be below helper.count");
    if (hcount != cards.size())
        throw std::runtime_error("helper.count must match selected layout helper cards");
    r3::moe_shm::v26::Counts topology{};
    if (!engine_only &&
        (hcount > UINT32_MAX || engine_cards.size() > UINT32_MAX ||
         r3::moe_shm::v26::counts_for({uint32_t(hcount), uint32_t(engine_cards.size())}, &topology)
             != r3::moe_shm::v26::Refusal::None))
        throw std::runtime_error("layout " + name + ": helper/engine topology is not representable by v26 "
                                 "(typed combine, owner and participant masks or arithmetic overflow)");
    if (value_at(values, "helper.engine_ranks").get<size_t>() !=
        value_at(values, "engine.tp").get<size_t>())
        throw std::runtime_error("helper.engine_ranks must equal engine.tp");
    // the combine runs in a helper: an engine-only configuration starts no combine threads
    if (!engine_only && value_at(values, "helper.combine_threads").get<uint64_t>() >
        facts.at("host").at("cpu_count").get<uint64_t>())
        throw std::runtime_error("helper.combine_threads exceeds discovered CPU count");
    if (value_at(values, "layout.engine_cards") != engine_cards ||
        value_at(values, "layout.helper_cards") != cards)
        throw std::runtime_error("layout: selectors must match the discovered named layout; no fallback");

    const Json effective_budgets = value_at(values, "memory.helper_budgets_mib");
    if (effective_budgets.size() != cards.size())
        throw std::runtime_error("memory.helper_budgets_mib must match helper card count");
    for (size_t i = 0; i < selected.size(); ++i) {
        const uint64_t budget = effective_budgets[i].get<uint64_t>();
        const uint64_t total = selected[i].at("vram_total_mib").get<uint64_t>();
        const uint64_t reserve = arch_info(selected[i].at("arch")).reserve_mib;
        if (budget == 0 || total < reserve || budget > total - reserve)
            throw std::runtime_error("memory.helper_budgets_mib[" +
                                     std::to_string(i) + "] exceeds detected VRAM minus arch reserve");
    }
    const uint64_t host_total = facts.at("host").at("mem_total_mib").get<uint64_t>();
    const uint64_t pool = value_at(values, "memory.host_pool_mib").get<uint64_t>();
    if (pool > host_total)
        throw std::runtime_error("memory.host_pool_mib exceeds discovered MemTotal");
    if (site.contains("hard_caps"))
        check_caps(values, baseline_values, site.at("hard_caps"), facts, options.site.string());

    Resolved r;
    r.layout_calibration = layout_calibration;
    r.host_kv_request = host_kv_request;
    // A site cap holds the default where it is: auto could ask for more than the cap allows, and the start would refuse.
    r.host_kv_unstated = provenance.at("memory.host_kv_mib").at("origin") == "schema-default" &&
                         !(site.contains("hard_caps") && site.at("hard_caps").contains("memory") &&
                           site.at("hard_caps").at("memory").contains("host_kv_mib"));
    r.values = values; r.provenance = provenance; r.facts = facts;
    r.typed.schema_version = values.at("schema_version").get<uint32_t>();
    auto& c = r.typed;
    const auto& s = values.at("service");
    c.service = {s.at("objective"), s.at("retention"), s.at("quality"),
                 s.at("max_sessions"), s.at("max_context")};
    const auto& l = values.at("layout");
    c.layout = {l.at("name"), l.at("engine_cards").get<std::vector<std::string>>(),
                l.at("helper_cards").get<std::vector<std::string>>()};
    const auto& m = values.at("memory");
    c.memory = {m.at("host_pool_mib"), m.at("host_kv_mib"), m.at("host_reserve_mib"),
                m.at("helper_budgets_mib").get<std::vector<uint64_t>>()};
    const auto& a = values.at("handoff");
    c.handoff = {a.at("shm"), a.value("heat", std::string()), a.value("heat_form", std::string()), a.value("histogram", std::string()),   // empty: an engine-only layout has none
                
                 a.at("placement"), a.at("max_rows"), a.at("small_rows"),
                 a.at("histogram_period_s"),
                 a.at("moe_down_tile"), a.at("skip_owned")};
    const auto& h = values.at("helper");
    c.helper.count = h.at("count");
    c.helper.index = h.at("index");
    c.helper.engine_ranks = h.at("engine_ranks");
    c.helper.power_save = h.at("power_save");
    c.helper.combine = h.at("combine");
    c.helper.combine_min_rows = h.at("combine_min_rows");
    c.helper.combine_threads = h.at("combine_threads");
    const auto& e = values.at("engine");
    c.engine = {e.at("model"), e.at("radiance_home"), e.at("kernels"),
                e.at("placement"), e.at("ngram_placement"), e.at("kv_cache_dtype"),
                e.at("rope_scaling"), e.at("prefix_resume"), e.at("port"),
                e.at("tp"), e.at("max_num_seqs"), e.at("max_num_batched_tokens"),
                e.at("checkpoint_interval"), e.at("num_speculative_tokens"),
                e.at("max_model_len"), e.at("host_pool_mib"), e.at("prefix_cache_mib"),
                e.at("host_headroom_mib")};
    if (e.contains("tp_wire")) c.engine.tp_wire = e.at("tp_wire").get<std::string>();
    c.engine.no_prefix_cache = e.contains("no_prefix_cache");
    if (e.contains("gpu_headroom_mib")) c.engine.gpu_headroom_mib = e.at("gpu_headroom_mib").get<uint32_t>();
    Json process_helpers = Json::array();
    for (size_t i = 0; i < cards.size(); ++i) {
        Json worker = h;
        worker["index"] = i;
        const HelperGroup& group = layout.groups[group_of[i].get<size_t>()];
        const ArchInfo arch = arch_info(selected[i].at("arch"));
        const bool tail_card = group.tail;
        const uint64_t share = tail_card ? 0 : group.share;
        process_helpers.push_back({
            {"config", worker}, {"bdf", cards[i]},
            {"arch", selected[i].at("arch")}, {"budget_mib", effective_budgets[i]},
            {"hip_ordinal", selected[i].at("hip_ordinal")},
            {"plugins", arch.plugins},
            {"formats", arch.formats},
            {"placement", tail_card ? "tail" : "head"}, {"share", share},
            {"provenance", {{"origin", "archs.yaml + layout + KFD"},
                            {"inputs", Json::array({"layout.name", "facts.gpus"})},
                            {"lifecycle", "startup-only"}}}
        });
    }
    // The resolver's own record (--explain --json, --validate's hash, the manifest writer's helper list): not a file any
    // process reads. The serving manifest v1 (manifest_writer.cpp) is the one document processes load.
    r.manifest = {{"values", values}, {"provenance", provenance}, {"facts", facts}, {"process_helpers", process_helpers}};
    r.hash = sha256_hex(r.manifest.dump());
    return r;
}
uint64_t arch_reserve_mib(const std::string& arch) { return arch_info(arch).reserve_mib; }

} // namespace bc::serving

#pragma once

#include <algorithm>
#include <nlohmann/json.hpp>
#include <charconv>
#include <cstdio>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace bc::serving::effective {
using Json = nlohmann::json;

// The worker lines of one helper in the log of an engine that runs them all (ENG29): the lines read below name their helper.
inline std::string helper_lines(const std::string& log, size_t helper) {
    const std::string n = std::to_string(helper);
    const std::string names[] = {"\"helper\":" + n + ",", " helper " + n + " ", " helper=" + n};
    std::string out;
    for (size_t at = 0; at < log.size();) {
        const size_t end = std::min(log.find('\n', at), log.size());
        const std::string_view line(log.data() + at, end - at);
        if (line.starts_with("r3_moe_worker: ") &&
            (line.find(names[0]) != line.npos || line.find(names[1]) != line.npos || line.ends_with(names[2])))
            out.append(line).push_back('\n');
        at = end + 1;
    }
    return out;
}

// Only emit known reasons and numeric fields. Worker logs can contain paths,
// prompts and environment data that do not belong in status.
inline Json helper_state(const std::string& log) {
    static const std::map<std::string, std::pair<std::string, std::string>> reasons{
        {"ready", {"on", "small lanes prepared"}},
        {"disabled", {"off", "disabled by runtime/prequeue"}},
        {"cpu", {"does not apply", "CPU helper"}},
        {"format", {"does not apply", "unsupported expert format"}},
        {"placement", {"does not apply", "live placement owns the lanes"}},
        {"forced-moves", {"does not apply", "forced moves own the lanes"}},
        {"shared-lanes", {"does not apply", "no dedicated small lanes"}},
        {"unavailable", {"not acting", "worker built without prequeue"}},
        {"refused", {"not acting", "preparation refused"}},
    };
    char enabled[4]{}, code[24]{};
    unsigned lanes{}, wanted{};
    unsigned long long experts{}, bytes{};
    const auto pos = log.rfind("r3_moe_worker: state prequeue=");
    if (pos != std::string::npos &&
        std::sscanf(log.c_str() + pos,
                    "r3_moe_worker: state prequeue=%3s lanes=%u wanted=%u reason=%23s experts=%llu bytes=%llu",
                    enabled, &lanes, &wanted, code, &experts, &bytes) == 6 && reasons.contains(code)) {
        const auto& [state, reason] = reasons.at(code);
        if (lanes <= wanted && (lanes > 0) == (state == "on") && std::string_view(enabled) == (lanes ? "on" : "off")) {
            const bool partial = lanes < wanted;
            const auto detail = std::to_string(lanes) + " of " + std::to_string(wanted) + " lanes prepared";
            return {{"state", partial ? "not acting" : state}, {"reason", partial ? detail : reason},
                    {"lanes", lanes}, {"wanted", wanted}, {"experts", experts}, {"bytes", bytes}};
        }
    }
    return {{"state", "not acting"}, {"reason", "missing helper state"}};
}

inline std::string setting(const Json& doc, const std::string& key) {
    for (const auto& row : doc.at("rows")) {
        if (row.at("option") != key || !row.contains("value")) continue;
        const auto& value = row.at("value");
        if (value.is_string()) return value.get<std::string>();
        if (value.is_number_integer()) return value.dump();
    }
    return {};
}

inline bool positive(const std::string& s) {
    unsigned long long value{};
    const auto end = s.data() + s.size();
    const auto parsed = std::from_chars(s.data(), end, value);
    return parsed.ec == std::errc{} && parsed.ptr == end && value > 0;
}

inline void report_features(Json& doc, std::string_view engine, const std::vector<std::string>& logs) {
    auto& features = doc["features"] = Json::object();
    auto& warnings = doc["warnings"];
    if (warnings.is_null()) warnings = Json::array();
    // RSC55: a size the engine lowered to what fits, one line each.
    {
        constexpr std::string_view mark = "setting lowered: ";
        for (size_t at = engine.find(mark); at != std::string_view::npos; at = engine.find(mark, at + mark.size())) {
            const auto from = at + mark.size();
            const Json line = std::string(engine.substr(from, engine.find('\n', from) - from));
            if (std::find(warnings.begin(), warnings.end(), line) == warnings.end()) warnings.push_back(line);
        }
    }
    auto add = [&](const char* id, std::string state, std::string reason) {
        features[id] = {{"state", state}, {"reason", reason}};
        if (state == "not acting") warnings.push_back(std::string(id) + ": " + reason);
    };
    if (logs.empty()) {
        add("expert_workers", "off", "no helpers configured");
        add("helper_prequeue", "does not apply", "no helpers");
    } else {
        // The session owner adds a helper log only after its readiness gate.
        auto helpers = Json::array();
        size_t active = 0, disabled = 0;
        std::string failed;
        for (const auto& log : logs) {
            constexpr std::string_view mark = "r3_moe_worker: warning: helper ";
            if (const auto at = log.rfind(mark); at != std::string::npos) {
                unsigned helper = 0;
                unsigned long long planned = 0, held = 0;
                char layers[1024]{};
                if (std::sscanf(log.c_str() + at + mark.size(),
                                "%u planned %llu experts, holds %llu; excluded layers %1023[0-9,]",
                                &helper, &planned, &held, layers) == 4 &&
                    helper == helpers.size() && held < planned)
                    warnings.push_back("Helper " + std::to_string(helper) + " holds " + std::to_string(held) +
                                       " of " + std::to_string(planned) + " planned experts. Excluded layers " + layers + ".");
            }
            auto row = helper_state(log);
            if (row["state"] == "on") ++active;
            if (row["state"] == "off") ++disabled;
            if (row["state"] == "not acting")
                failed += (failed.empty() ? "" : ", ") + std::string("helper ") +
                          std::to_string(helpers.size()) + " " + row["reason"].get<std::string>();
            helpers.push_back(std::move(row));
        }
        add("expert_workers", "on", std::to_string(logs.size()) + " ready");
        if (!failed.empty()) add("helper_prequeue", "not acting", failed);
        else if (active) add("helper_prequeue", "on", std::to_string(active) + " helpers prepared");
        else if (disabled) add("helper_prequeue", "off", "disabled by runtime/prequeue");
        else add("helper_prequeue", "does not apply", helpers[0].at("reason"));
        features["helper_prequeue"]["helpers"] = std::move(helpers);
    }
    const auto host_weights = doc.value("host_weight_bytes", int64_t{0});
    if (!logs.empty() && host_weights > 0 && engine.find("has protected experts; kept local") != engine.npos) {
        char gib[32]{};
        std::snprintf(gib, sizeof(gib), "%.2f", static_cast<double>(host_weights) / (1ull << 30));
        warnings.push_back(std::string(gib) +
                           " GiB of engine expert weights are in RAM on the fullest card. "
                           "Layers with protected experts must stay on the engine path.");
    }
    // The declaring plugin knows whether the exchange is fused. A missing
    // message alone is not proof that a model rejected the option.
    const auto decision = engine.rfind("bc: pipelined-prefill requested: ");
    if (decision != engine.npos) {
        const auto note = engine.substr(decision);
        if (note.starts_with("bc: pipelined-prefill requested: ready"))
            add("pipelined_prefill", "on", "eligible for overlapping spans");
        else if (note.starts_with("bc: pipelined-prefill requested: fused"))
            add("pipelined_prefill", "not acting", "all exchanges are fused into the output write");
        else if (note.starts_with("bc: pipelined-prefill requested: no-span"))
            add("pipelined_prefill", "not acting", "prefill does not span multiple pieces");
        else if (note.starts_with("bc: pipelined-prefill requested: single"))
            add("pipelined_prefill", "does not apply", "one engine card");
    }
    const auto depth = setting(doc, "num-speculative-tokens");
    const bool adaptive = setting(doc, "draft-window") == "adaptive" || setting(doc, "draft-depth") == "adaptive";
    const auto pos = engine.rfind("speculation: '");
    const auto line = pos == engine.npos ? std::string_view{} : engine.substr(pos, engine.find('\n', pos) - pos);
    const bool block = line.find("in ONE block pass") != line.npos;
    if (engine.find("proposes a tree of ") != engine.npos) add("speculation", "on", "tree");
    else if (block || line.find("serial pass(es)") != line.npos)
        add("speculation", "on", std::string(block ? "block" : "serial") + (adaptive ? ", adaptive" : ", fixed"));
    else if (engine.find("speculation: prompt lookup only") != engine.npos)
        add("speculation", "on", "prompt lookup only");
    else if (depth == "0") add("speculation", "off", "zero draft depth");
    else if (engine.find("speculation: off -- this container carries no draft head") != engine.npos)
        add("speculation", "does not apply", "no draft head");
    else if (positive(depth) && !engine.empty()) add("speculation", "not acting", "num-speculative-tokens set but no drafter reported");
    const auto size = setting(doc, "prefix-cache-mib");
    const bool off = engine.find("kv tiers: off (no --prefix-cache-mib)") != engine.npos;
    const bool started = engine.find("kv tiers: cache method ") != engine.npos ||
        engine.find("kv tiers: a finished conversation's KV is copied to host memory") != engine.npos;
    if (engine.find("kv tiers: off (unified memory") != engine.npos)
        add("kv_host_tier", "does not apply", "unified memory");
    else if (positive(size) && (off || !started))
        add("kv_host_tier", "not acting", "prefix-cache-mib set but host tier did not start on all ranks");
    else if (started) add("kv_host_tier", "on", "host tier started");
    else if (size == "0" || off) add("kv_host_tier", "off", "zero RAM cache budget");
}
} // namespace bc::serving::effective

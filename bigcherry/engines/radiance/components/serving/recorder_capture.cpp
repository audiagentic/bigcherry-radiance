#include "recorder_capture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <initializer_list>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bc::serving::session::recorder_capture {
namespace {
using Json = nlohmann::json;

bool named(const std::string& name, bool ns = false, bool unit = false) {
    if (name.empty() || name.front() < 'a' || name.front() > 'z') return false;
    for (char c : name)
        if (!((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' ||
              ((ns || unit) && (c == '.' || c == '-')) ||
              (unit && (c == '/' || c == '%')))) return false;
    return true;
}
void keys(const Json& object, std::initializer_list<std::string_view> permitted) {
    if (!object.is_object()) throw std::invalid_argument("recorder object required");
    for (auto it = object.begin(); it != object.end(); ++it) {
        bool found = false;
        for (auto p : permitted) if (it.key() == p) found = true;
        if (!found) throw std::invalid_argument("unrecognized recorder property");
    }
}
uint64_t uint64(const Json& value) {
    if (!value.is_number_unsigned() && !(value.is_number_integer() && value.get<int64_t>() >= 0))
        throw std::invalid_argument("recorder expected unsigned integer");
    return value.get<uint64_t>();
}
std::size_t maximum_provider(const Json& provider) {
    Json maximum = provider;
    maximum["status"] = "ok";
    maximum.erase("reason");
    maximum["values"] = Json::object();
    for (const auto& f : provider.at("fields")) {
        const std::string type = f.at("type").get<std::string>();
        const std::string name = f.at("name").get<std::string>();
        if (type == "i64") maximum["values"][name] = std::numeric_limits<int64_t>::min();
        else if (type == "u64") maximum["values"][name] = std::numeric_limits<uint64_t>::max();
        else if (type == "f64") maximum["values"][name] = -std::numeric_limits<double>::max();
        else maximum["values"][name] = false;
    }
    const auto ok_bytes = maximum.dump().size();
    maximum["status"] = "unavailable";
    maximum["reason"] = "invalid_declaration";
    maximum["values"] = Json::object();
    // All failure statuses and reasons are from finite, static protocol enums.
    // This is the longest status/reason pair in the v1 declaration.
    return std::max(ok_bytes, maximum.dump().size());
}
} // namespace

Json unavailable(std::string_view reason) {
    static const std::set<std::string> reasons{
        "not_ready", "process_exited", "timeout", "snapshot_error",
        "invalid_payload", "capture_incomplete", "not_registered",
    };
    if (!reasons.count(std::string(reason))) throw std::invalid_argument("invalid recorder reason");
    return {{"status", "unavailable"}, {"reason", reason}};
}

Prepared prepare(std::string_view raw) {
    if (raw.empty()) throw std::invalid_argument("empty recorder response");
    // Standard JSON parsers silently keep only the last duplicate key. Preserve
    // the native source contract by refusing ambiguity before materialization.
    std::vector<std::set<std::string>> keys_seen;
    const Json snapshot = Json::parse(raw,
        [&](int, Json::parse_event_t event, Json& token) -> bool {
            if (event == Json::parse_event_t::object_start)
                keys_seen.emplace_back();
            else if (event == Json::parse_event_t::key) {
                if (keys_seen.empty() ||
                    !keys_seen.back().insert(token.get<std::string>()).second)
                    throw std::invalid_argument("duplicate recorder JSON key");
            } else if (event == Json::parse_event_t::object_end) {
                if (keys_seen.empty()) throw std::invalid_argument("invalid recorder JSON");
                keys_seen.pop_back();
            }
            return true;
        });
    keys(snapshot, {"recorder_schema", "engine_instance", "process", "capture", "providers", "complete"});
    if (snapshot.at("recorder_schema") != 1 || !snapshot.at("complete").is_boolean() ||
        !snapshot.at("providers").is_array()) throw std::invalid_argument("recorder envelope mismatch");
    uint64(snapshot.at("engine_instance"));
    const auto& process = snapshot.at("process");
    keys(process, {"start_mono_ns", "generation", "model_instance", "clock_domain"});
    const auto start = uint64(process.at("start_mono_ns"));
    uint64(process.at("generation"));
    if (process.at("clock_domain") != "steady" ||
        !process.at("model_instance").is_string()) throw std::invalid_argument("invalid recorder process");
    const auto model = process.at("model_instance").get<std::string>();
    if (model.empty() || !((model[0] >= 'a' && model[0] <= 'z') ||
                           (model[0] >= 'A' && model[0] <= 'Z')))
        throw std::invalid_argument("invalid recorder model identity");
    for (const char c : model)
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
              (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '-'))
            throw std::invalid_argument("invalid recorder model identity");
    const auto& capture = snapshot.at("capture");
    keys(capture, {"sequence", "start_mono_ns", "end_mono_ns", "final"});
    uint64(capture.at("sequence"));
    const auto begun = uint64(capture.at("start_mono_ns"));
    const auto ended = uint64(capture.at("end_mono_ns"));
    if (begun < start || ended < begun || !capture.at("final").is_boolean())
        throw std::invalid_argument("invalid recorder capture clocks");
    std::set<std::string> namespaces;
    Json bound = snapshot;
    bound["engine_instance"] = std::numeric_limits<uint64_t>::max();
    bound["process"]["start_mono_ns"] = std::numeric_limits<uint64_t>::max();
    bound["process"]["generation"] = std::numeric_limits<uint64_t>::max();
    for (const char* name : {"sequence", "start_mono_ns", "end_mono_ns"})
        bound["capture"][name] = std::numeric_limits<uint64_t>::max();
    bound["capture"]["final"] = false;
    bound["complete"] = false;
    auto& max_providers = bound["providers"];
    bool complete = true;
    Json statuses = Json::array();
    for (std::size_t i = 0; i < snapshot["providers"].size(); ++i) {
        const auto& p = snapshot["providers"][i];
        keys(p, {"namespace", "data_version", "status", "reason", "fields", "values"});
        const auto ns = p.at("namespace").get<std::string>();
        if (!named(ns, true) || !namespaces.insert(ns).second ||
            uint64(p.at("data_version")) == 0 || !p.at("fields").is_array() ||
            !p.at("values").is_object()) throw std::invalid_argument("invalid recorder provider declaration");
        const auto status = p.at("status").get<std::string>();
        if (status != "ok" && status != "unavailable" && status != "error" &&
            status != "oversize" && status != "not_reached")
            throw std::invalid_argument("invalid provider status");
        if (status != "ok" && p.contains("reason")) {
            static const std::set<std::string> reasons{
                "snapshot_error", "not_ready", "not_registered", "process_exited",
                "timeout", "over_budget", "invalid_payload", "invalid_declaration",
                "counter_reset", "capture_incomplete",
            };
            if (!p["reason"].is_string() ||
                !reasons.count(p["reason"].get<std::string>()))
                throw std::invalid_argument("invalid recorder reason");
        }
        if (status != "ok") {
            complete = false;
            if (!p["values"].empty() || !p.contains("reason") || !p["reason"].is_string())
                throw std::invalid_argument("failed provider contains data");
        } else if (p.contains("reason")) throw std::invalid_argument("successful provider has reason");
        std::set<std::string> fields;
        for (const auto& f : p["fields"]) {
            keys(f, {"name", "type", "unit", "kind", "phase", "better", "comparable"});
            const auto name = f.at("name").get<std::string>();
            const auto type = f.at("type").get<std::string>();
            const auto unit = f.at("unit").get<std::string>();
            const auto kind = f.at("kind").get<std::string>();
            const auto phase = f.at("phase").get<std::string>();
            const auto better = f.at("better").get<std::string>();
            if (!named(name) || !fields.insert(name).second || !named(unit, false, true) ||
                (type != "i64" && type != "u64" && type != "f64" && type != "bool") ||
                (kind != "counter" && kind != "gauge") ||
                (phase != "decode" && phase != "prefill" && phase != "other") ||
                (better != "higher" && better != "lower" && better != "neutral") ||
                !f.at("comparable").is_boolean() ||
                (kind == "counter" && type == "bool"))
                throw std::invalid_argument("invalid recorder field");
        }
        for (auto it = p["values"].begin(); it != p["values"].end(); ++it) {
            if (!fields.count(it.key())) throw std::invalid_argument("undeclared recorder value");
            for (const auto& f : p["fields"]) {
                if (f["name"] != it.key()) continue;
                const auto type = f["type"].get<std::string>();
                bool valid = false;
                if (type == "bool") valid = it.value().is_boolean();
                else if (type == "i64") valid = it.value().is_number_integer() &&
                    (!it.value().is_number_unsigned() || it.value().get<uint64_t>() <= uint64_t(INT64_MAX));
                else if (type == "u64") valid = it.value().is_number_unsigned() ||
                    (it.value().is_number_integer() && it.value().get<int64_t>() >= 0);
                else if (it.value().is_number_unsigned())
                    valid = it.value().get<uint64_t>() <= (uint64_t{1} << 53);
                else if (it.value().is_number_integer())
                    valid = it.value().get<int64_t>() >= -(int64_t{1} << 53) &&
                            it.value().get<int64_t>() <= (int64_t{1} << 53);
                else valid = it.value().is_number_float() &&
                    std::isfinite(it.value().get<double>());
                if (!valid) throw std::invalid_argument("invalid recorder scalar");
            }
        }
        statuses.push_back({{"namespace", ns}, {"status", status}});
        if (p.contains("reason")) statuses.back()["reason"] = p["reason"];
        // The string sizes and field count come from the same declarations
        // the engine registry froze before announcing readiness.
        const std::size_t candidate = maximum_provider(p);
        max_providers[i] = p;
        max_providers[i]["values"] = Json::object();
        max_providers[i]["status"] = "unavailable";
        max_providers[i]["reason"] = "invalid_declaration";
        // Use the longer of the two wire encodings; no arbitrary byte cap.
        const std::size_t unavailable_size = max_providers[i].dump().size();
        if (candidate > unavailable_size) {
            max_providers[i]["status"] = "ok";
            max_providers[i].erase("reason");
            for (const auto& f : p["fields"]) {
                const auto type = f["type"].get<std::string>();
                const auto name = f["name"].get<std::string>();
                if (type == "i64") max_providers[i]["values"][name] = std::numeric_limits<int64_t>::min();
                else if (type == "u64") max_providers[i]["values"][name] = std::numeric_limits<uint64_t>::max();
                else if (type == "f64") max_providers[i]["values"][name] = -std::numeric_limits<double>::max();
                else max_providers[i]["values"][name] = false;
            }
        }
    }
    if (snapshot["complete"].get<bool>() && !complete)
        throw std::invalid_argument("inconsistent recorder completeness");
    const std::size_t max_bytes = bound.dump().size();
    if (raw.size() > max_bytes)
        throw std::length_error("recorder response exceeds registered-provider bound");
    Prepared result;
    result.maximum_bytes = max_bytes;
    result.receipt = {{"status", "available"}, {"file", "recorder.snapshot.v1.json"},
                      {"size_bytes", raw.size()}, {"complete", snapshot["complete"]},
                      {"providers", statuses}, {"captured_before_stop", true}};
    return result;
}

} // namespace bc::serving::session::recorder_capture

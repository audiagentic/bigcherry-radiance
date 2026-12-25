#pragma once
#include <nlohmann/json.hpp>
#include <charconv>
#include <string>

namespace bc::serving::effective {
using Json = nlohmann::json;

inline bool complete_start(const Json& doc) {
    return !doc.contains("unavailable") && !doc.contains("launcher_unavailable");
}

// The baseline is a projection, never the diagnostics response or the previous change list.
inline Json snapshot(const Json& doc) {
    Json values = Json::object();
    auto number = [&](const std::string& name, const Json& value) {
        if (value.is_number_unsigned() || (value.is_number_integer() && value >= 0)) {
            values[name] = value;
        } else if (value.is_string()) {
            const auto& s = value.get_ref<const std::string&>();
            uint64_t n{};
            const auto end = s.data() + s.size();
            const auto result = std::from_chars(s.data(), end, n);
            if (result.ec == std::errc{} && result.ptr == end) values[name] = n;
        }
    };
    for (const auto& row : doc.at("rows")) {
        if (!row.contains("value")) continue;
        for (auto option : {"kv-cache-tokens", "max-model-len", "max-num-seqs", "prefix-cache-mib",
                            "checkpoint-slots", "host-pool-per-rank-mib"})
            if (row.at("option") == option) number(option, row.at("value"));
    }
    // Prefer the sizes the engine obtained to settings from the launcher.
    for (const auto& [key, option] : {std::pair{"kv_cache_tokens", "kv-cache-tokens"},
                                     {"max_model_len", "max-model-len"}, {"host_kv_mib", "prefix-cache-mib"},
                                     {"checkpoint_slots", "checkpoint-slots"}})
        if (doc.contains(key)) number(option, doc.at(key));
    if (doc.contains("ranks") && doc.at("ranks").is_array()) {
        for (const auto& rank : doc.at("ranks")) {
            if (!rank.contains("card") || !rank.at("card").is_string()) continue;
            const auto card = rank.at("card").get<std::string>();
            if (card.empty() || card.size() > 16 || card.find_first_not_of("0123456789abcdefABCDEF:.") != card.npos)
                continue;
            for (auto field : {"experts_owned", "experts_resident", "host_weight_bytes", "kv_bytes", "host_pool_bytes"})
                if (rank.contains(field)) number(card + " " + field, rank.at(field));
        }
    }
    if (doc.contains("features")) {
        const auto& features = doc.at("features");
        for (auto name : {"expert_workers", "helper_prequeue", "speculation", "kv_host_tier", "pipelined_prefill"}) {
            if (!features.contains(name) || !features.at(name).contains("state")) continue;
            const auto& state = features.at(name).at("state");
            if (state == "on" || state == "off" || state == "does not apply" || state == "not acting")
                values[name] = state;
        }
    }
    return {{"version", 1}, {"config", doc.at("config")}, {"values", values}};
}

inline Json changes(const Json& prior, const Json& current) {
    auto result = Json::array();
    if (!prior.is_object() || !prior.contains("version") || prior.at("version") != 1 ||
        !prior.contains("config") || prior.at("config") != current.at("config") ||
        !prior.contains("values") || !prior.at("values").is_object()) return result;
    const auto& old = prior.at("values");
    for (const auto& [name, now] : current.at("values").items()) {
        if (!old.contains(name) || old.at(name) == now) continue;
        const auto& before = old.at(name);
        if (now.is_string()) {
            if (before != "on" && before != "off" && before != "does not apply" && before != "not acting") continue;
        } else if (!before.is_number_integer() || before < 0) continue;
        result.push_back({{"field", name}, {"before", before}, {"after", now}});
    }
    return result;
}
} // namespace bc::serving::effective

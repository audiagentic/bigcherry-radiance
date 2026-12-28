#pragma once
#include <nlohmann/json.hpp>
#include <iomanip>
#include <sstream>
#include <string>
#include <algorithm>
#include <cctype>

namespace bc::serving::effective {
using Json = nlohmann::json;

inline std::string origin(std::string s) {
    if (s.starts_with("models.") || s.starts_with("server.") || s == "profile" || s == "cli") return "config";
    if (s == "schema_default" || s == "schema-default") return "default";
    if (s == "auto" || s == "calibrated" || s == "detected") return "derived";
    return s;
}

inline Json launcher(const Json& manifest, const Json& selection, const std::string& at) {
    Json rows = Json::array();
    const Json asked = selection.value("requested_memory", Json::object());
    const auto add = [&](std::string option, std::string path, std::string request = "") {
        const Json::json_pointer ptr(path);
        if (!manifest.contains(ptr)) return;
        const auto& value = manifest.at(ptr);
        if (!value.is_number_integer() && !value.is_string()) return;
        Json row = {{"option", option}, {"value", value}, {"source", "derived"}, {"why", "by bc-serve"}};
        if (manifest.contains("provenance") && manifest.at("provenance").contains(path)) {
            const auto& p = manifest.at("provenance").at(path);
            const auto src = p.value("origin", "derived");
            row["source"] = origin(src);
            row["why"] = p.value("source", "by bc-serve");
            if (src == "detected" && p.value("source", "").starts_with("sealed Radiance YAML"))
                row["source"] = "config";
        }
        // Admission may tag a computed pool override as CLI. Only an equal authored value is config.
        if (!request.empty()) {
            row["source"] = "derived";
            row["why"] = "memory plan";
        }
        if (asked.contains(request)) {
            row["asked_for"] = asked.at(request);
            row["source"] = asked.at(request) == value ? "config" : "derived";
            row["why"] = asked.at(request) == value ? "layout" : "memory plan";
        }
        rows.push_back(row);
    };
    add("max-num-seqs", "/spec/intent/service/max_sessions");
    add("max-model-len", "/spec/intent/service/max_context_tokens");
    add("kv-cache-dtype", "/spec/processes/engine/execution/kv_cache_dtype");
    add("num-speculative-tokens", "/spec/processes/engine/execution/num_speculative_tokens");
    add("host-pool-per-rank-mib", "/spec/resources/host/pool_mib", "host-pool-mib");
    add("prefix-cache-mib", "/spec/resources/host/kv_mib", "host-kv-mib");
    add("checkpoint-slots", "/spec/resources/host/checkpoint_slots", "checkpoint-slots");
    add("host-headroom-mib", "/spec/resources/host/reserve_mib", "host-reserve-mib");
    return {{"version", 1}, {"at", at}, {"config", selection.value("config", "")},
            {"cards", selection.value("engine_cards", Json::array())}, {"rows", rows}};
}

inline Json* find(Json& rows, const std::string& key) {
    for (auto& r : rows)
        if (r.at("option") == key) return &r;
    return nullptr;
}

// Project individual fields. Never copy the environment, raw reply or parse exception.
inline void collect_ranks(Json& doc, const Json& run) {
    for (auto key : {"max_model_len", "kv_cache_tokens", "host_kv_mib", "checkpoint_slots"})
        if (run.contains(key) && run.at(key).is_number_integer() && run.at(key) >= 0)
            doc[key] = run.at(key);
    if (!run.contains("ranks") || !run.at("ranks").is_array() || run.at("ranks").empty()) return;
    auto ranks = Json::array();
    for (const auto& source : run.at("ranks")) {
        if (!source.contains("card") || !source.at("card").is_string()) return;
        const auto card = source.at("card").get<std::string>();
        if (card.empty() || card.size() > 16 || card.find_first_not_of("0123456789abcdefABCDEF:.") != card.npos) return;
        Json rank = {{"card", card}};
        for (auto key : {"experts_owned", "experts_resident", "host_weight_bytes", "spill_bytes", "host_pool_bytes", "kv_bytes"}) {
            if (!source.contains(key) || !source.at(key).is_number_integer() || source.at(key) < 0) return;
            rank[key] = source.at(key);
        }
        if (rank.at("experts_resident") > rank.at("experts_owned")) return;
        for (auto key : {"claimable_bytes", "all_weights_bytes", "session_kv_bytes", "requested_kv_bytes"})
            if (source.contains(key) && source.at(key).is_number_integer() && source.at(key) >= 0)
                rank[key] = source.at(key);
        if (source.contains("spills") && source.at("spills").is_boolean()) rank["spills"] = source.at("spills");
        ranks.push_back(std::move(rank));
    }
    doc["ranks"] = std::move(ranks);
    if (run.contains("avoidable_spill") && run.at("avoidable_spill") == true) {
        const bool stated = run.contains("stated_tokens") && run.at("stated_tokens") == true;
        const auto& cards = doc.at("ranks");
        const auto owners = std::count_if(cards.begin(), cards.end(), [](const Json& r) {
            return r.at("experts_owned") > 0;
        });
        for (const auto& rank : cards) {
            if (!rank.value("spills", true)) continue;
            if (rank.at("spill_bytes") == 0 || rank.at("experts_resident") == rank.at("experts_owned")) continue;
            std::string message = "experts-from-host: card " + rank.at("card").get<std::string>() +
                " keeps " + rank.at("experts_resident").dump() + " of " + rank.at("experts_owned").dump() +
                " experts resident. ";
            if (!stated && doc.contains("max_model_len") && doc.at("max_model_len") > 0)
                message += "Set kv-cache-tokens: " + doc.at("max_model_len").dump() + " for one session.";
            else
                message += owners > 1 ? "Check the split between cards." : "Check the VRAM available for experts.";
            doc["warnings"].push_back(message);
        }
    } else if (run.contains("stated_cache_spill") && run.at("stated_cache_spill") == true)
        doc["stated_cache_spill"] = true;
}

// The max-model-len row shows the length that is served. The engine's own row says what was asked: a derived length the
// cache cut short still reads as the model's, and a stated one that was lowered reads as if it had been stated so.
inline void served_length(Json& doc, const std::string& stated) {
    auto* row = find(doc.at("rows"), "max-model-len");
    if (!row || !row->contains("value") || !doc.contains("max_model_len") || !(doc.at("max_model_len") > 0)) return;
    const std::string served = doc.at("max_model_len").dump();
    const auto text = [](const Json& v) { return v.is_string() ? v.get<std::string>() : v.dump(); };
    const std::string shown = text(row->at("value"));
    const bool lowered = !stated.empty() && stated != served;
    if (!lowered && shown == served) return;
    (*row)["value"] = served;
    (*row)["source"] = "derived";
    (*row)["why"] = lowered ? "lowered from " + stated : "limited by the cache; the model allows " + shown;
    if (lowered) (*row)["asked_for"] = stated;
}

inline Json collect(Json doc, const Json& engine) {
    auto& rows = doc.at("rows");
    std::string stated;   // the config's own max-model-len, before the engine's row replaces the launcher's
    if (const auto* own = find(rows, "max-model-len"); own && own->value("source", "") == "config" && own->contains("value"))
        stated = own->at("value").is_string() ? own->at("value").get<std::string>() : own->at("value").dump();
    for (const auto& group : {"configuration", "derived"}) {
        const bool derived = std::string_view(group) == "derived";
        if (!engine.at(group).is_array()) throw std::invalid_argument("invalid diagnostics");
        for (const auto& item : engine.at(group)) {
            auto key = item.at(derived ? "topic" : "option").get<std::string>();
            if (key.starts_with("--")) key.erase(0, 2);
            std::string name = key;
            for (auto& c : name) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (name.find("key") != name.npos || name.find("prompt") != name.npos ||
                name.find("password") != name.npos || name.find("secret") != name.npos ||
                name.find("auth") != name.npos || name.find("environment") != name.npos) continue;
            const auto raw = derived ? std::string("auto") : item.at("source").get<std::string>();
            const bool env = raw.starts_with("environment");
            Json row = {{"option", key}, {"source", origin(raw)}};
            if (!env) {
                row["value"] = item.at("value").get<std::string>();
                if (item.contains("why")) row["why"] = item.at("why").get<std::string>();
            }
            auto* prior = find(rows, key);
            if (raw == "engine admission") {
                const auto* own = key == "host-pool-mib" ? find(rows, "host-pool-per-rank-mib") : prior;
                row["source"] = own ? own->at("source") : Json("derived");
                row["why"] = own ? own->at("why") : Json("by bc-serve");
                if (prior && prior->contains("asked_for")) row["asked_for"] = prior->at("asked_for");
            }
            if (prior && !derived) *prior = row;
            else rows.push_back(row);
        }
    }
    if (engine.contains("hardware") && engine.at("hardware").contains("run")) {
        const auto& run = engine.at("hardware").at("run");
        collect_ranks(doc, run);
        doc["engine_version"] = run.value("version", "");
        if (run.contains("host_weight_bytes") && run.at("host_weight_bytes").is_number_integer())
            doc["host_weight_bytes"] = run.at("host_weight_bytes");
        served_length(doc, stated);
    }
    return doc;
}

inline std::string summary(const Json& doc) {
    std::ostringstream out;
    out << "Effective settings for " << doc.at("config").get<std::string>();
    if (doc.contains("engine_version")) out << " (radiance " << doc.at("engine_version").get<std::string>() << ")";
    out << '\n';
    for (auto key : {"max-num-seqs", "max-model-len", "kv-cache-tokens", "kv cache", "kv-cache-dtype", "host-pool-mib",
                     "host-pool-per-rank-mib", "prefix-cache-mib", "checkpoint-slots", "num-speculative-tokens",
                     "draft-window", "draft-verify", "prefix-resume", "prefill-interleave", "pipelined-prefill"}) {
        for (const auto& row : doc.at("rows")) {
            if (row.at("option") != key) continue;
            const auto show = [](const Json& v) { return v.is_string() ? v.get<std::string>() : v.dump(); };
            const auto value = row.contains("value") ? show(row.at("value")) : "(hidden)";
            out << "  " << std::left << std::setw(26) << key << std::setw(18) << value << " " << show(row.at("source"));
            if (row.contains("asked_for") && show(row.at("asked_for")) != value)
                out << " (requested " << show(row.at("asked_for")) << ")";
            if (row.at("source") == "derived" && row.contains("why")) out << "  " << show(row.at("why"));
            out << '\n';
            break;
        }
    }
    if (doc.contains("changes") && !doc.at("changes").empty()) {
        auto show = [](const Json& value) { return value.is_string() ? value.get<std::string>() : value.dump(); };
        out << "  changed since the last good start";
        const char* separator = "  ";
        for (const auto& change : doc.at("changes")) {
            out << separator << show(change.at("field")) << " " << show(change.at("before")) << " -> " << show(change.at("after"));
            separator = "; ";
        }
        out << '\n';
    }
    if (doc.contains("host_weight_bytes"))
        out << "  experts in RAM, fullest card  " << doc.at("host_weight_bytes") << " bytes  engine\n";
    if (doc.contains("ranks")) {
        for (const auto& rank : doc.at("ranks")) {
            out << "  " << rank.at("card").get<std::string>();
            if (rank.contains("experts_owned") && rank.contains("experts_resident")) {
                out << "  experts ";
                if (rank.at("experts_owned") == 0) out << "none";
                else if (rank.at("experts_resident") == rank.at("experts_owned")) out << "all";
                else out << rank.at("experts_resident") << " of " << rank.at("experts_owned");
            }
            if (rank.contains("host_weight_bytes")) out << "  weights in RAM " << rank.at("host_weight_bytes") << " bytes";
            if (rank.contains("host_pool_bytes")) out << "  host pool " << rank.at("host_pool_bytes") << " bytes";
            if (rank.contains("kv_bytes")) out << "  KV " << rank.at("kv_bytes") << " bytes";
            out << '\n';
        }
        if (doc.value("stated_cache_spill", false))
            out << "  experts in RAM because of kv-cache-tokens\n";
    }
    if (doc.contains("launcher_unavailable")) out << "launcher settings not available\n";
    if (doc.contains("features")) {
        for (const auto& [name, row] : doc.at("features").items())
            out << "  " << std::left << std::setw(26) << name << std::setw(18) << row.at("state").get<std::string>()
                << " " << row.at("reason").get<std::string>() << '\n';
    }
    if (doc.contains("warnings"))
        for (const auto& warning : doc.at("warnings")) out << "  warning: " << warning.get<std::string>() << '\n';
    out << "  Full settings in bc-serve status --run-dir DIR --json\n";
    if (doc.contains("unavailable")) out << "engine values not available: " << doc.at("unavailable").get<std::string>() << '\n';
    return out.str();
}
} // namespace bc::serving::effective

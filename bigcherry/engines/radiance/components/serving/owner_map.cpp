#include "owner_map.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstdint>
#include <map>
#include <set>

namespace bc::serving {
namespace {
using C = v2::ConfigErrorCode;

v2::Status mismatch(const std::string& path, const std::string& message) {
    return v2::make_error(C::ownership_mismatch, path, message);
}

std::string join(const std::vector<std::string>& parts) {
    std::string s;
    for (size_t i = 0; i < parts.size(); ++i) s += (i ? "," : "") + parts[i];
    return s;
}
}  // namespace

std::vector<bc::experts::OwnerPolicy> owner_policies(const v2::Manifest& m) {
    const auto& helpers = m.spec.processes.helpers;
    std::vector<std::string> shares;
    for (const v2::HelperProcess& h : helpers) shares.push_back(std::to_string(h.share));
    std::vector<bc::experts::OwnerPolicy> out;
    for (size_t i = 0; i < helpers.size(); ++i) {
        const v2::HelperProcess& h = helpers[i];
        bc::experts::OwnerPolicy p;
        p.heat = m.spec.handoff->placement.heat_file;
        p.heat_form = std::string(v2::kHeatFormNames[static_cast<size_t>(m.spec.handoff->placement.heat_form)]);
        p.placement = std::string(v2::kPlacementStrategyNames[static_cast<size_t>(m.spec.handoff->placement.strategy)]);
        std::vector<std::string> formats;
        for (v2::ExpertFormat f : h.formats) formats.push_back(std::string(v2::kExpertFormatNames[static_cast<size_t>(f)]));
        p.engine_units = static_cast<uint64_t>(m.spec.handoff->placement.engine_resident_units.value_or(0));
        p.formats = join(formats);
        p.shares = join(shares);
        out.push_back(std::move(p));
    }
    return out;
}

std::vector<std::string> helper_archs(const v2::Manifest& m) {
    std::map<std::string, std::string> arch;
    for (const v2::GpuFact& g : m.spec.facts.gpus) arch[g.bdf] = g.arch;
    std::vector<std::string> out;
    for (const v2::HelperProcess& h : m.spec.processes.helpers) out.push_back(arch.count(h.gpu) ? arch.at(h.gpu) : std::string());
    return out;
}

std::vector<uint64_t> helper_budgets(const v2::Manifest& m) {
    std::vector<uint64_t> out;
    // never wraps: a budget outside what 64 bits of bytes can count (negative or too large) is clamped to the range (verify_owner_map refuses it before it gets here)
    for (const v2::HelperProcess& h : m.spec.processes.helpers)
        out.push_back(static_cast<uint64_t>(std::clamp<int64_t>(h.vram_budget_mib, 0, static_cast<int64_t>(UINT64_MAX >> 20))) << 20);
    return out;
}

namespace {
v2::Status invalid(const std::string& path, const std::string& message) { return v2::make_error(C::invalid_value, path, message); }

/* What the verifier needs of the manifest before it plans anything: it is a public entry point for producers, so it does
 * not rely on the reader having run. Every refusal names the field that is wrong. */
v2::Status preconditions(const v2::Manifest& m) {
    const auto& helpers = m.spec.processes.helpers;
    const auto& got = m.spec.plan.owner_map.helpers;
    if (got.size() != helpers.size())
        return mismatch("spec.plan.owner_map.helpers", std::to_string(got.size()) + " owned set(s) in the manifest, " +
                                                          std::to_string(helpers.size()) + " helper(s)");
    std::map<std::string, std::string> arch;
    for (const v2::GpuFact& g : m.spec.facts.gpus) arch[g.bdf] = g.arch;
    const bool tail = m.spec.handoff->placement.strategy == v2::PlacementStrategy::kTail;
    if (tail && helpers.size() < 2)
        return invalid("spec.handoff.placement.strategy", "the tail strategy needs at least two helpers, not " + std::to_string(helpers.size()));
    std::set<std::string> used(m.spec.processes.engine.device.gpus.begin(), m.spec.processes.engine.device.gpus.end());
    uint64_t total_share = 0;
    for (size_t i = 0; i < helpers.size(); ++i) {
        const v2::HelperProcess& h = helpers[i];
        const std::string at = "spec.processes.helpers[" + std::to_string(i) + "]";
        if (!arch.count(h.gpu))
            return v2::make_error(C::unresolved_reference, at + ".gpu", "GPU " + h.gpu + " is not among spec.facts.gpus");
        if (!used.insert(h.gpu).second)
            return v2::make_error(C::duplicate_field, at + ".gpu", "GPU " + h.gpu + " is already used by the engine or an earlier helper");
        if (h.vram_budget_mib <= 0)
            return invalid(at + ".vram_budget_mib", std::to_string(h.vram_budget_mib) + " MiB is not a budget");
        if (h.vram_budget_mib > static_cast<int64_t>(UINT64_MAX >> 20))
            return invalid(at + ".vram_budget_mib", std::to_string(h.vram_budget_mib) + " MiB does not fit 64 bits of bytes");
        if (h.share < 0) return invalid(at + ".share", std::to_string(h.share) + " is negative");
        if (h.share > 1000000)
            return invalid(at + ".share", std::to_string(h.share) + " is above 1000000, the largest share the ownership selector accepts");
        total_share += static_cast<uint64_t>(h.share);
        // the declared tier is the arrangement the placement strategy implies: tail gives the cold end to the last helper
        const v2::HelperTier want = tail && i + 1 == helpers.size() && helpers.size() > 1 ? v2::HelperTier::kTail : v2::HelperTier::kHead;
        if (h.tier != want)
            return mismatch(at + ".tier", std::string("the placement strategy ") +
                                              std::string(v2::kPlacementStrategyNames[static_cast<size_t>(m.spec.handoff->placement.strategy)]) +
                                              " makes this helper a " + (want == v2::HelperTier::kTail ? "tail" : "head") + " helper");
    }
    if (total_share == 0) {
        return invalid("spec.processes.helpers", "every helper's share is 0: nobody would own an expert");
    }
    for (size_t i = 0; i < got.size(); ++i)
        if (got[i].count != static_cast<int64_t>(got[i].experts.size()))
            return mismatch("spec.plan.owner_map.helpers[" + std::to_string(i) + "].count",
                            "count " + std::to_string(got[i].count) + " but " + std::to_string(got[i].experts.size()) + " owned experts");
    return std::nullopt;
}
}  // namespace

v2::Status verify_owner_map(const v2::Manifest& m, const bc::experts::Container& model) {
    if (m.spec.processes.helpers.empty())   // engine-only: nothing to own, and the map must say so
        return m.spec.plan.owner_map.helpers.empty() ? v2::Status{} : mismatch("spec.plan.owner_map.helpers", "owned sets for an engine-only configuration");
    if (auto e = preconditions(m)) return e;
    bc::experts::OwnerMap planned;
    std::string why;
    if (!bc::experts::plan_owners(model, owner_policies(m), helper_archs(m), helper_budgets(m), &planned, &why))
        return mismatch("spec.plan.owner_map", "the declared placement cannot be planned for this model: " + why);
    const auto& got = m.spec.plan.owner_map.helpers;
    if (planned.helpers.size() != got.size())
        return mismatch("spec.plan.owner_map.helpers", std::to_string(got.size()) + " owned set(s) in the manifest, " +
                                                          std::to_string(planned.helpers.size()) + " planned");
    for (size_t i = 0; i < got.size(); ++i) {
        const std::string at = "spec.plan.owner_map.helpers[" + std::to_string(i) + "]";
        const bc::experts::Owned& want = planned.helpers[i];
        if (want.expert.size() != got[i].experts.size())
            return mismatch(at + ".experts", "the manifest owns " + std::to_string(got[i].experts.size()) + " expert(s), the planner selects " +
                                                 std::to_string(want.expert.size()));
        for (size_t k = 0; k < want.expert.size(); ++k)
            if (static_cast<int64_t>(want.expert[k].first) != got[i].experts[k][0] ||
                static_cast<int64_t>(want.expert[k].second) != got[i].experts[k][1])
                return mismatch(at + ".experts[" + std::to_string(k) + "]",
                                "the manifest has [" + std::to_string(got[i].experts[k][0]) + ", " + std::to_string(got[i].experts[k][1]) +
                                    "], the planner selects [" + std::to_string(want.expert[k].first) + ", " +
                                    std::to_string(want.expert[k].second) + "] at this position");
        if (static_cast<int64_t>(want.bytes) != got[i].bytes)
            return mismatch(at + ".bytes", "the manifest says " + std::to_string(got[i].bytes) + " device bytes, the experts take " +
                                               std::to_string(want.bytes));
    }
    return std::nullopt;
}

nlohmann::json expert_placement(const nlohmann::json& spec) {
    using nlohmann::json;
    const auto& processes = spec.at("processes");
    const auto& helpers = processes.at("helpers");
    auto rows = json::array();
    if (helpers.empty()) return rows;

    const auto& plan = spec.at("plan");
    const auto& owned = plan.at("owner_map").at("helpers");
    const auto& placement = spec.at("handoff").at("placement");
    const bool measured = plan.contains("engine_memory");
    const uint64_t reservation = placement.value("engine_resident_units", uint64_t{0});
    const auto card_name = [&](const std::string& bdf) {
        for (const auto& card : spec.at("facts").at("gpus"))
            if (card.at("bdf") == bdf)
                return "gpu" + card.at("hip_ordinal").dump() + " " + card.at("arch").get<std::string>() + " (" + bdf + ")";
        return bdf;
    };
    bc::experts::Container model;
    const auto path = spec.at("intent").at("model").get<std::string>();
    if (!model.open(path.c_str())) throw std::runtime_error("cannot read expert placement from " + path);
    const auto [local_layers, local_units] = bc::experts::required_engine_layers(model);
    std::vector<uint32_t> counts;
    if (placement.value("heat_form", std::string{}) == "counts") {
        if (std::ifstream heat(placement.value("heat_file", std::string{}), std::ios::binary); heat) {
            counts.resize(static_cast<size_t>(model.layers) * model.experts);
            if (!heat.read(reinterpret_cast<char*>(counts.data()), static_cast<std::streamsize>(counts.size() * sizeof(uint32_t))))
                counts.clear();
        }
    }
    std::vector<bool> remote(static_cast<size_t>(model.layers) * model.experts, false);
    std::vector<uint64_t> helper_traffic(helpers.size());
    for (size_t i = 0; i < helpers.size(); ++i) {
        for (const auto& pair : owned.at(i).at("experts")) {
            const auto index = pair.at(0).get<size_t>() * model.experts + pair.at(1).get<size_t>();
            remote.at(index) = true;
            if (!counts.empty()) helper_traffic[i] += counts.at(index);
        }
    }
    uint64_t engine_total = 0, engine_bytes = 0, engine_traffic = 0;
    for (uint32_t layer = 0; layer < model.layers; ++layer) {
        for (uint32_t expert = 0; expert < model.experts; ++expert) {
            const auto index = static_cast<size_t>(layer) * model.experts + expert;
            // All traffic from a protected layer stays local even when the
            // container's standard-format IDs differ from the model's IDs.
            if (local_layers[layer] && !counts.empty()) engine_traffic += counts[index];
            if (remote[index] || !model.weight(layer, expert, 0)) continue;
            ++engine_total;
            if (!measured) {
                const auto bytes = bc::experts::canonical_expert_bytes(model, layer, expert);
                if (bytes > 0) engine_bytes += static_cast<uint64_t>(bytes);
            }
            if (!local_layers[layer] && !counts.empty()) engine_traffic += counts[index];
        }
    }
    uint64_t traffic_total = engine_traffic;
    for (const uint64_t traffic : helper_traffic) traffic_total += traffic;
    const auto share = [&](uint64_t traffic) -> json {
        return traffic_total ? json(100.0 * static_cast<double>(traffic) / static_cast<double>(traffic_total)) : json();
    };
    const auto& engine_cards = processes.at("engine").at("device").at("gpus");
    const bool single_engine = engine_cards.size() == 1;
    const auto unit_cards = measured ? plan.at("engine_memory").at("expected").at("vram").value("cards", json::array())
                                     : json::array();
    const uint64_t ranked = reservation > local_units ? reservation - local_units : 0;
    std::string engine_rank = local_units ? "local layers" : "";
    if (ranked) engine_rank += (local_units ? " + " : "") + std::string("first ") + std::to_string(ranked);
    const uint64_t reserved = std::min(reservation, engine_total);
    for (size_t i = 0; i < engine_cards.size(); ++i) {
        const auto bdf = engine_cards.at(i).get<std::string>();
        const auto unit = i < unit_cards.size() ? unit_cards.at(i).value("expert_unit_max", uint64_t{0}) : uint64_t{0};
        const json experts = single_engine ? json(measured ? reserved : engine_total) : json();
        const json bytes = !single_engine ? json()
                         : !measured ? json(engine_bytes)
                         : unit || reserved == 0 ? json(unit * reserved) : json();
        rows.push_back({{"card", card_name(bdf)}, {"bdf", bdf}, {"role", "engine"},
                        {"planned", experts}, {"bytes", bytes}, {"unit_bytes", unit},
                        {"ranking", measured && single_engine ? engine_rank : ""},
                        {"traffic_pct", single_engine ? share(engine_traffic) : json()},
                        {"from", measured ? "stored plan" : "estimated, measured at the first start"}});
    }
    for (size_t i = 0; i < helpers.size(); ++i) {
        const auto& helper = helpers.at(i);
        const auto bdf = helper.at("gpu").get<std::string>();
        const auto role = helper.at("tier").get<std::string>();
        rows.push_back({{"card", card_name(bdf)}, {"bdf", bdf}, {"role", role},
                        {"planned", owned.at(i).at("count")}, {"bytes", owned.at(i).at("bytes")},
                        {"ranking", !measured ? "" : role == "tail" ? "last" : "shared from " + std::to_string(ranked + 1)},
                        {"traffic_pct", share(helper_traffic[i])}, {"from", measured ? "stored plan" : "budget"}});
    }
    // Only the measured reservation fixes how much of the engine's share fits on card.
    const bool ram_known = measured && single_engine;
    const auto ram = engine_total - reserved;
    const auto unit = rows.at(0).at("unit_bytes").get<uint64_t>();
    rows.push_back({{"card", "RAM"}, {"role", ""}, {"planned", ram_known ? json(ram) : json()},
                    {"bytes", ram_known && (unit || ram == 0) ? json(ram * unit) : json()},
                    {"ranking", ""}, {"traffic_pct", nullptr},
                    {"from", ram_known ? "outside engine reservation"
                                       : measured ? "count unavailable" : "not known before the first start"}});
    return rows;
}

void apply_held_experts(nlohmann::json& rows, const nlohmann::json& effective) {
    using nlohmann::json;
    if (rows.empty()) return;
    const auto ranks = effective.value("ranks", json::array());
    const auto helpers = effective.value("features", json::object()).value("helper_prequeue", json::object())
                             .value("helpers", json::array());
    uint64_t spill_count = 0, spill_bytes = 0;
    bool resident_known = true;
    size_t helper = 0;
    for (auto& row : rows) {
        if (row.at("card") == "RAM") continue;
        if (row.at("role") != "engine") {
            if (helper < helpers.size() && helpers.at(helper).contains("experts") && helpers.at(helper).contains("bytes")) {
                row["held"] = helpers.at(helper).at("experts");
                row["bytes"] = helpers.at(helper).at("bytes");
                row["from"] = "running helper";
            } else {
                row["from"] = "held count unavailable";
            }
            ++helper;
            continue;
        }
        const auto rank = std::find_if(ranks.begin(), ranks.end(),
                                       [&](const json& entry) { return entry.at("card") == row.at("bdf"); });
        if (rank == ranks.end()) {
            resident_known = false;
            row["from"] = "held count unavailable";
            continue;
        }
        const auto held = rank->at("experts_resident").get<uint64_t>();
        row["held"] = held;
        const auto unit = row.at("unit_bytes").get<uint64_t>();
        row["bytes"] = unit ? json(unit * held) : json();
        row["from"] = "running engine";
        // Engine rank rows show shards. The RAM row shows the busiest rank,
        // matching the existing host-weights summary instead of double-counting.
        spill_count = std::max(spill_count, rank->at("experts_owned").get<uint64_t>() - held);
        spill_bytes = std::max(spill_bytes, rank->at("host_weight_bytes").get<uint64_t>());
    }
    if (resident_known) {
        auto& ram = rows.back();
        ram["held"] = spill_count;
        ram["bytes"] = spill_bytes;
        ram["from"] = "fullest rank";
    }
}

std::string expert_placement_table(const nlohmann::json& rows) {
    if (rows.empty()) return "Expert placement: no helpers configured\n";
    std::ostringstream out;
    out << "\nExpert placement\n" << std::left << std::setw(30) << "card" << std::setw(9) << "role"
        << std::setw(18) << "experts" << std::setw(10) << "GiB" << std::setw(24) << "ranking"
        << std::setw(12) << "traffic" << "from\n";
    for (const auto& row : rows) {
        const auto& planned = row.at("planned");
        std::string experts = planned.is_null() ? "" : planned.dump();
        if (row.contains("held")) {
            const auto& held = row.at("held");
            experts = !planned.is_null() && held != planned ? held.dump() + " / " + planned.dump() : held.dump();
        }
        std::ostringstream bytes, traffic;
        if (row.at("bytes").is_number()) bytes << std::fixed << std::setprecision(2) << row.at("bytes").get<double>() / (1ull << 30);
        if (row.at("traffic_pct").is_number()) traffic << std::fixed << std::setprecision(1) << row.at("traffic_pct").get<double>() << '%';
        out << std::setw(30) << row.at("card").get<std::string>() << std::setw(9) << row.at("role").get<std::string>()
            << std::setw(18) << experts << std::setw(10) << bytes.str()
            << std::setw(24) << row.at("ranking").get<std::string>() << std::setw(12) << traffic.str()
            << row.at("from").get<std::string>();
        if (row.contains("held") && !planned.is_null() && row.at("held") != planned) out << " (held / planned)";
        out << '\n';
    }
    return out.str();
}

}  // namespace bc::serving

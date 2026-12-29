#include "rank_demand.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace bc::serving {
namespace {

constexpr int64_t kMaxMeasuredInteger = (int64_t{1} << 53) - 1;

void exact_fields(const nlohmann::json& value, const std::vector<const char*>& fields,
                  const std::string& where) {
    if (!value.is_object() || value.size() != fields.size())
        throw std::runtime_error(where + ": missing or unknown members");
    for (const char* field : fields)
        if (!value.contains(field)) throw std::runtime_error(where + ": missing " + field);
}

int64_t measured_integer(const nlohmann::json& value, const std::string& where, bool positive) {
    if (!value.is_number_integer()) throw std::runtime_error(where + ": exact integer required");
    const int64_t parsed = value.get<int64_t>();
    if (parsed < 0 || parsed > kMaxMeasuredInteger || (positive && parsed == 0))
        throw std::runtime_error(where + ": out of measured wire range");
    return parsed;
}

}  // namespace

std::string admitted_ngram_placement(const EngineRankDemand& measured, bool has_pinned_ngram,
                                     const std::string& requested) {
    if (requested != "auto" && requested != "ram" && requested != "disk" && requested != "vram")
        throw std::runtime_error("native n-gram placement: unsupported native YAML intent");
    if (requested == "auto" && !measured.ngram_placement)
        throw std::runtime_error("native auto n-gram placement requires an exact measured rank receipt; remeasure");
    const std::string chosen =
        requested == "auto" ? *measured.ngram_placement : requested;
    if (measured.ngram_placement && *measured.ngram_placement != chosen)
        throw std::runtime_error("native n-gram placement differs from engine measured rank receipt");
    if ((chosen == "ram") != has_pinned_ngram)
        throw std::runtime_error("native n-gram tier differs from measured pinned-table consumer");
    return chosen;
}

bool every_rank_holds_its_experts(const EngineRankDemand& measured) {
    if (measured.gpu.empty()) return false;
    for (const EngineRankGpuDemand& gpu : measured.gpu)
        if (!gpu.engine_expert_bytes || !gpu.engine_expert_resident_bytes || *gpu.engine_expert_bytes <= 0 ||
            *gpu.engine_expert_resident_bytes != *gpu.engine_expert_bytes)
            return false;
    return true;
}

std::optional<uint64_t> measured_expert_slots(const EngineRankGpuDemand& gpu) {
    if (!gpu.expert_plane_bytes || !gpu.expert_unit_bytes) return std::nullopt;
    // Dense ranks publish a zero unit because there are no routed experts.
    return *gpu.expert_unit_bytes == 0 ? 0 : static_cast<uint64_t>(*gpu.expert_plane_bytes / *gpu.expert_unit_bytes);
}

uint64_t engine_resident_units(const EngineRankDemand& measured) {
    if (measured.gpu.empty()) throw std::runtime_error("engine expert reservation: no rank facts; remeasure");
    uint64_t units = UINT64_MAX;
    for (const EngineRankGpuDemand& gpu : measured.gpu) {
        const auto slots = measured_expert_slots(gpu);
        if (!slots)
            throw std::runtime_error("engine expert reservation: rank " + gpu.bdf +
                                     " has no expert-plane facts; remeasure");
        units = std::min(units, *slots);
    }
    return units;
}

EngineFirstDerivation derive_engine_first(const EngineRankDemand& measured) {
    if (measured.gpu.empty()) return {EngineFirstReason::facts_missing, 0};
    for (const EngineRankGpuDemand& gpu : measured.gpu)
        if (!gpu.expert_plane_bytes || !gpu.expert_unit_bytes) return {EngineFirstReason::facts_missing, 0};
    const uint64_t units = engine_resident_units(measured);
    return {units ? EngineFirstReason::derived : EngineFirstReason::no_room, units};
}

EngineFirstDerivation bound_engine_first(EngineFirstDerivation derived, uint64_t routed, uint64_t helper_held) {
    if (derived.reason != EngineFirstReason::derived || derived.units < routed) return derived;
    const uint64_t units = routed - std::min(helper_held, routed);
    return {units ? EngineFirstReason::derived : EngineFirstReason::helpers_hold_all, units};
}

std::optional<uint64_t> reduce_engine_reservation(uint64_t units, uint64_t required_local,
                                                  const std::vector<HelperExpertRoom>& helpers) {
    const auto floor = std::max<uint64_t>(required_local, 1);
    if (units <= floor) return std::nullopt;
    const auto available = units - floor;
    uint64_t release = 0;
    bool any_empty = false;
    for (const auto& helper : helpers) {
        if (helper.assigned_units == 0) {
            any_empty = true;
            release += std::min<uint64_t>(1, available - release);
            continue;
        }
        if (helper.assigned_bytes < helper.assigned_units ||
            helper.assigned_bytes % helper.assigned_units || helper.assigned_bytes > helper.budget_bytes)
            return std::nullopt;
        const auto unit_bytes = helper.assigned_bytes / helper.assigned_units;
        const auto free_slots = (helper.budget_bytes - helper.assigned_bytes) / unit_bytes;
        release += std::min(free_slots, available - release);
    }
    return any_empty && release ? std::optional<uint64_t>{units - release} : std::nullopt;
}

const char* engine_first_reason_name(EngineFirstReason reason) {
    switch (reason) {
    case EngineFirstReason::derived: return "derived";
    case EngineFirstReason::no_room: return "no_room";
    case EngineFirstReason::facts_missing: return "facts_missing";
    case EngineFirstReason::measure_refused: return "measure_refused";
    case EngineFirstReason::room_shrank: return "room_shrank";
    case EngineFirstReason::helpers_hold_all: return "helpers_hold_all";
    case EngineFirstReason::helper_would_be_empty: return "helper_would_be_empty";
    }
    return "unknown";
}

EngineRankDemand decode_engine_rank_demand(const nlohmann::json& record,
                                           const std::vector<std::string>& ordered_bdfs,
                                           const std::string& where) {
    nlohmann::json fixed = record;
    if (fixed.is_object()) {
        fixed.erase("ngram_placement");
        fixed.erase("context_tokens");
        fixed.erase("cache_tokens");
    }
    exact_fields(fixed, {"schema_version", "kind", "gpu", "resident_other_bytes"}, where);
    if (!record.at("schema_version").is_number_integer() || record.at("schema_version") != 1 ||
        !record.at("kind").is_string() || record.at("kind") != "radiance_p1_rank_demand" ||
        !record.at("gpu").is_array() || record.at("gpu").size() != ordered_bdfs.size())
        throw std::runtime_error(where + ": invalid source identity or rank count");

    EngineRankDemand out;
    if (record.contains("ngram_placement")) {
        const auto& choice = record.at("ngram_placement");
        if (!choice.is_string() || (choice != "ram" && choice != "disk" && choice != "vram"))
            throw std::runtime_error(where + ".ngram_placement: resolved engine tier must be ram, disk or vram");
        out.ngram_placement = choice.get<std::string>();
    }
    if (record.contains("context_tokens")) {
        const int64_t tokens = measured_integer(record.at("context_tokens"), where + ".context_tokens", false);
        if (tokens > UINT32_MAX) throw std::runtime_error(where + ".context_tokens: out of range");
        if (tokens) out.context_tokens = static_cast<uint32_t>(tokens);
    }
    if (record.contains("cache_tokens"))
        (void)measured_integer(record.at("cache_tokens"), where + ".cache_tokens", false);
    out.resident_other_bytes = measured_integer(record.at("resident_other_bytes"),
                                                where + ".resident_other_bytes", false);
    out.gpu.reserve(ordered_bdfs.size());
    for (size_t i = 0; i < ordered_bdfs.size(); ++i) {
        const auto& row = record.at("gpu").at(i);
        const std::string row_where = where + ".gpu[" + std::to_string(i) + "]";
        const bool has_plane = row.is_object() && (row.contains("expert_plane_bytes") || row.contains("expert_unit_bytes"));
        const bool has_held = row.is_object() &&
                              (row.contains("engine_expert_bytes") || row.contains("engine_expert_resident_bytes"));
        std::vector<const char*> fields{"bdf", "required_bytes", "fixed_bytes", "claimable_bytes", "evidence"};
        if (has_plane) fields.insert(fields.end(), {"expert_plane_bytes", "expert_unit_bytes"});
        if (has_held) fields.insert(fields.end(), {"engine_expert_bytes", "engine_expert_resident_bytes"});
        exact_fields(row, fields, row_where);
        if (i && has_held != out.gpu.front().engine_expert_bytes.has_value())
            throw std::runtime_error(row_where + ": engine expert facts on some ranks only");
        if (!row.at("bdf").is_string() || row.at("bdf").get<std::string>().empty() ||
            row.at("bdf").get<std::string>() != ordered_bdfs[i])
            throw std::runtime_error(row_where + ".bdf: differs from selected ordered engine devices");
        if (!row.at("evidence").is_string() || row.at("evidence").get<std::string>().empty() ||
            row.at("evidence").get<std::string>().find("rad0011") == std::string::npos)
            throw std::runtime_error(row_where + ".evidence: native rad0011 source required");
        EngineRankGpuDemand gpu;
        gpu.bdf = ordered_bdfs[i];
        gpu.required_bytes = measured_integer(row.at("required_bytes"), row_where + ".required_bytes", true);
        gpu.fixed_bytes = measured_integer(row.at("fixed_bytes"), row_where + ".fixed_bytes", true);
        gpu.claimable_bytes = measured_integer(row.at("claimable_bytes"), row_where + ".claimable_bytes", true);
        if (has_plane) {
            gpu.expert_plane_bytes = measured_integer(row.at("expert_plane_bytes"), row_where + ".expert_plane_bytes", false);
            gpu.expert_unit_bytes = measured_integer(row.at("expert_unit_bytes"), row_where + ".expert_unit_bytes", false);
            if (*gpu.expert_plane_bytes > gpu.claimable_bytes)
                throw std::runtime_error(row_where + ": expert plane exceeds measured claimable room");
        }
        if (has_held) {
            gpu.engine_expert_bytes = measured_integer(row.at("engine_expert_bytes"), row_where + ".engine_expert_bytes", false);
            gpu.engine_expert_resident_bytes = measured_integer(row.at("engine_expert_resident_bytes"),
                                                                row_where + ".engine_expert_resident_bytes", false);
            if (*gpu.engine_expert_resident_bytes > *gpu.engine_expert_bytes ||
                *gpu.engine_expert_resident_bytes > gpu.claimable_bytes)
                throw std::runtime_error(row_where + ": resident experts exceed the rank's experts or its claimable room");
        }
        gpu.evidence = row.at("evidence").get<std::string>();
        if (gpu.fixed_bytes > gpu.required_bytes || gpu.required_bytes > gpu.claimable_bytes)
            throw std::runtime_error(row_where + ": fixed/required demand exceeds measured claimable room");
        out.gpu.push_back(std::move(gpu));
    }
    return out;
}

}  // namespace bc::serving

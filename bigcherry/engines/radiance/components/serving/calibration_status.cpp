#include "calibration_status.h"
#include "live_policy.h"

#include <cstdio>

namespace bc::serving {
namespace {
using Json = nlohmann::json;

// Three decimals, sized by need (no fixed buffer).
std::string fixed3(double value) {
    const int n = std::snprintf(nullptr, 0, "%.3f", value);
    std::string out(n > 0 ? size_t(n) : 0, '\0');
    std::snprintf(out.data(), out.size() + 1, "%.3f", value);
    return out;
}
std::string number(const Json& v) {
    if (v.is_number_integer() || v.is_number_unsigned()) return std::to_string(v.get<int64_t>());
    if (v.is_number_float()) return fixed3(v.get<double>());
    return v.dump();
}
double real(const Json& j, const char* key) {
    return j.contains(key) && j.at(key).is_number() ? j.at(key).get<double>() : 0.0;
}
} // namespace

size_t calibration_status_present(const Json& status) {
    size_t n = 0;
    if (!status.is_object() || !status.contains("measured") || !status.at("measured").is_object()) return 0;
    for (const auto& name : live_policy_required_measurements())
        if (status.at("measured").contains(name)) ++n;
    return n;
}

std::string calibration_status_line(const Json& status) {
    if (!status.is_object() || !status.contains("measured") || !status.contains("absent"))
        return "calibration status: no helper status yet";
    const auto& required = live_policy_required_measurements();
    const Json& measured = status.at("measured");
    const Json& absent = status.at("absent");
    const size_t present = calibration_status_present(status);
    std::string have, lack;
    for (const auto& name : required) {
        if (measured.contains(name)) {
            have += (have.empty() ? "" : ", ") + name + "=" + number(measured.at(name));
        } else {
            const std::string why = absent.contains(name) && absent.at(name).is_string() ? absent.at(name).get<std::string>() : "not reported";
            lack += (lack.empty() ? "" : "; ") + name + " (" + why + ")";
        }
    }
    std::string line = "calibration status: ";
    line += present == required.size() ? "COMPLETE " : "";
    line += "required " + std::to_string(present) + "/" + std::to_string(required.size());
    if (!have.empty()) line += " present [" + have + "]";
    if (!lack.empty()) line += "; absent [" + lack + "]";
    if (status.contains("drift") && status.at("drift").is_object()) {
        const Json& d = status.at("drift");
        const double nearest = real(d, "overlap_nearest"), farthest = real(d, "overlap_farthest");
        const uint64_t half_life = d.contains("half_life_observations") ? d.at("half_life_observations").get<uint64_t>() : 0;
        line += "; drift " + (d.contains("intervals") ? number(d.at("intervals")) : std::string("?")) + "/" +
                (d.contains("capacity") ? number(d.at("capacity")) : std::string("?")) + " intervals, overlap nearest " + fixed3(nearest) +
                " farthest " + fixed3(farthest) + ", half-overlap target " + fixed3(0.5 * nearest) + ": ";
        line += half_life ? "crossed at " + std::to_string(half_life) + " observations" : "not crossed";
    }
    if (status.contains("transactions") && status.at("transactions").is_object()) {
        const Json& t = status.at("transactions");
        line += "; transactions committed " + number(t.value("committed", Json(0))) + " (tail " + number(t.value("tail_committed", Json(0))) +
                "), aborts " + number(t.value("aborts", Json(0)));
        const uint64_t cycles = t.value("probe_cycle_samples", uint64_t(0));
        if (cycles) line += ", probe-cycle transactions " + std::to_string(cycles) + " of one group of " +
                            std::to_string(t.value("probe_cycle_bytes", uint64_t(0))) + " bytes (repeats, not independent moves)";
    }
    if (status.contains("accepted_heat_deltas")) line += "; heat deltas " + number(status.at("accepted_heat_deltas"));
    const std::string waiting = status.value("waiting", std::string());
    if (!waiting.empty()) line += "; stalled: " + waiting;
    return line;
}

} // namespace bc::serving

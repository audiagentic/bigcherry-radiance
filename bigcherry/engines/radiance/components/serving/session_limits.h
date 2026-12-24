/* The session's operator time limits (RSC24): one table drives the x-bigcherry.limits keys, their validation, the
 * values explain prints and what the owner and the client wait for. Unset means the value in Timing. */
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

#include <nlohmann/json.hpp>

namespace bc::serving {

struct Timing {
    std::chrono::milliseconds helper_timeout{std::chrono::minutes(3)};
    std::chrono::milliseconds helper_interval{std::chrono::milliseconds(200)};
    std::chrono::milliseconds health_timeout{std::chrono::minutes(10)};
    std::chrono::milliseconds health_interval{std::chrono::seconds(2)};
    std::chrono::milliseconds canary_timeout{std::chrono::seconds(90)};
    std::chrono::milliseconds stop_grace{std::chrono::seconds(60)};
    std::chrono::milliseconds poll{std::chrono::milliseconds(200)};
    std::chrono::milliseconds quality_timeout{std::chrono::minutes(30)};
    std::chrono::milliseconds measuring_helper_timeout{std::chrono::minutes(15)};
    std::chrono::milliseconds measuring_engine_timeout{std::chrono::minutes(15)};
    // Zero: stop_grace.
    std::chrono::milliseconds helper_stop_timeout{0};
    // Zero: derived from the limits of the phases (start_total, stop_total).
    std::chrono::milliseconds detached_start_timeout{0};
    std::chrono::milliseconds stop_wait_timeout{0};

    std::chrono::milliseconds helper_stop() const {
        return helper_stop_timeout.count() ? helper_stop_timeout : stop_grace;
    }
    // The phases that follow one another: each helper in turn, then the engine.
    std::chrono::milliseconds measuring_total(std::size_t helpers) const {
        return measuring_helper_timeout * helpers + measuring_engine_timeout;
    }
    std::chrono::milliseconds serving_total(std::size_t helpers) const {
        return helper_timeout * helpers + health_timeout + canary_timeout;
    }
    // The engine (SIGINT, then SIGKILL, each one grace), each helper likewise, then the card release.
    std::chrono::milliseconds stop_total(std::size_t helpers) const {
        return stop_grace * 2 + helper_stop() * 2 * helpers + stop_grace;
    }
};

struct Limit {
    const char* key;                               // x-bigcherry.limits.KEY, whole seconds
    std::chrono::milliseconds Timing::*field;
    const char* bounds;
};

inline constexpr Limit kLimits[] = {
    {"helper-ready-s", &Timing::helper_timeout, "one serving helper's ready line"},
    {"health-s", &Timing::health_timeout, "engine start to /health"},
    {"canary-s", &Timing::canary_timeout, "the start canary"},
    {"stop-grace-s", &Timing::stop_grace, "each stop stage of the engine, and the card release"},
    {"helper-stop-s", &Timing::helper_stop_timeout, "each stop stage of a helper (default: stop-grace-s)"},
    {"quality-s", &Timing::quality_timeout, "a KL score or record run"},
    {"measuring-helper-s", &Timing::measuring_helper_timeout, "one measuring helper's ready line"},
    {"measuring-engine-s", &Timing::measuring_engine_timeout, "one measuring engine run"},
    {"detached-start-s", &Timing::detached_start_timeout, "`start` waits this long (default: the phases' sum)"},
    {"stop-wait-s", &Timing::stop_wait_timeout, "`stop` waits this long (default: the stop stages' sum)"},
};

// `section` is the validated x-bigcherry.limits mapping.
inline void apply_limits(const nlohmann::json& section, Timing& timing) {
    for (const Limit& limit : kLimits)
        if (section.contains(limit.key))
            timing.*limit.field = std::chrono::seconds(section.at(limit.key).get<std::int64_t>());
}

// One line per limit, for explain and the session log.
inline std::string describe_limits(const nlohmann::json& section) {
    Timing timing;
    apply_limits(section, timing);
    std::string out;
    for (const Limit& limit : kLimits) {
        auto value = timing.*limit.field;
        if (limit.field == &Timing::helper_stop_timeout) value = timing.helper_stop();
        out += std::string("limit ") + limit.key + " " +
               (value.count() ? std::to_string(value.count() / 1000) : std::string("derived")) +
               (section.contains(limit.key) ? " (x-bigcherry.limits)" : " (default)") + ": " + limit.bounds + "\n";
    }
    return out;
}

}  // namespace bc::serving

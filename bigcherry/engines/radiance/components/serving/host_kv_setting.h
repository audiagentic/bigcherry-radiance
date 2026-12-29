#pragma once
#include <charconv>
#include <cmath>
#include <regex>
#include <stdexcept>
#include <string>
#include <nlohmann/json.hpp>

namespace bc::serving {
struct HostKvSetting {
    enum class Mode { fixed, automatic, kv, session } mode = Mode::fixed;
    uint64_t mib = 0;
    long double multiplier = 0;
};

// Validate at the configuration boundary, before any measuring start or allocation.
inline HostKvSetting parse_host_kv_setting(const nlohmann::json& value) {
    const auto refuse = []() -> HostKvSetting {
        throw std::invalid_argument("memory.host_kv_mib: expected nonnegative integer MiB, auto, or '<n>x kv' / '<n>x session' (finite decimal n > 0)");
    };
    if (value.is_number_integer()) {
        if ((!value.is_number_unsigned() && value.get<int64_t>() < 0) || value.get<uint64_t>() > UINT32_MAX)
            return refuse();
        return {HostKvSetting::Mode::fixed, value.get<uint64_t>(), 0};
    }
    if (!value.is_string()) return refuse();
    const auto text = value.get<std::string>();
    if (text == "auto") return {HostKvSetting::Mode::automatic};
    static const std::regex expression(R"(^([0-9]+(?:\.[0-9]+)?)x (kv|session)$)");
    std::smatch match;
    if (!std::regex_match(text, match, expression)) return refuse();
    const auto decimal = match[1].str();
    long double n = 0;
    const auto parsed = std::from_chars(decimal.data(), decimal.data() + decimal.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != decimal.data() + decimal.size() || !std::isfinite(n) || n <= 0)
        return refuse();
    return {match[2] == "kv" ? HostKvSetting::Mode::kv : HostKvSetting::Mode::session, 0, n};
}

inline uint64_t host_system_reserve_mib(const nlohmann::json& value, uint64_t total_mib) {
    if (value.is_number_integer()) {
        if ((!value.is_number_unsigned() && value.get<int64_t>() < 0) || value.get<uint64_t>() > UINT32_MAX)
            throw std::invalid_argument("memory.host_system_reserve: MiB must be a nonnegative integer within uint32 range");
        return value.get<uint64_t>();
    }
    if (value.is_number_float()) {
        const auto fraction = value.get<double>();
        if (std::isfinite(fraction) && fraction > 0 && fraction < 1)
            return static_cast<uint64_t>(std::ceil(fraction * static_cast<double>(total_mib)));
    }
    throw std::invalid_argument("memory.host_system_reserve: expected integer MiB or finite fraction of MemTotal in (0, 1)");
}
} // namespace bc::serving

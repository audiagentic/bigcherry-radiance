#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdio>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

/* RSC63 step 3: one line with each start stage's bytes and rate, read from this start's own logs. Nothing is measured
 * here: the helpers print bootstrap_stage_timing and the engine prints its table and weight loads. A stage with no line is
 * left out; an empty result means no stage was found. Units are GB (10^9 bytes). */
namespace bc::serving {

struct StartStage {
    double bytes = 0, seconds = 0;
};

/* The helper's whole layer loads (layer_load), with the bytes it read for them: what the start waited for. Its `read`
 * time alone counts only the loading thread's wait while the read-ahead runs, which overstates the drive. */
inline StartStage helper_stage(const std::string& log) {
    static const std::string mark = "bootstrap_stage_timing ";
    const auto at = log.rfind(mark);
    if (at == std::string::npos) return {};
    const auto begin = at + mark.size();
    const auto end = log.find('\n', begin);
    const auto doc = nlohmann::json::parse(log.substr(begin, end == std::string::npos ? end : end - begin), nullptr, false);
    try {
        const auto& totals = doc.at("totals");
        return {totals.at("read").at(0).get<double>(), totals.at("layer_load").at(2).get<double>() / 1e9};
    } catch (const nlohmann::json::exception&) {
        return {};
    }
}

/* Every match of a "... SIZE UNIT ... in N s" line, added up. Sizes under 1 MiB (the table's scale) are not a stage. */
inline StartStage engine_stage(const std::string& log, const std::regex& line) {
    StartStage sum;
    std::istringstream lines(log);
    for (std::string text; std::getline(lines, text);) {
        std::smatch found;
        if (!std::regex_search(text, found, line) || text.find("reused (probes match)") != std::string::npos) continue;
        const std::string unit = found[2];
        const double scale = unit == "GiB" ? 1024.0 * 1024 * 1024 : unit == "MiB" ? 1024.0 * 1024 : unit == "KiB" ? 1024.0 : 1.0;
        const double bytes = std::stod(found[1]) * scale;
        if (bytes < 1024.0 * 1024) continue;
        sum.bytes += bytes;
        sum.seconds += std::stod(found[3]);
    }
    return sum;
}

/* A shared table another engine filled is only probed, not copied: its seconds, with no bytes or rate. Negative: none. */
inline double reused_table_seconds(const std::string& engine_log) {
    static const std::regex line(R"(placement: n-gram table .*reused \(probes match\) in ([0-9.]+) s)");
    double seconds = -1;
    std::istringstream lines(engine_log);
    for (std::string text; std::getline(lines, text);) {
        std::smatch found;
        if (std::regex_search(text, found, line)) seconds = std::max(seconds, 0.0) + std::stod(found[1]);
    }
    return seconds;
}

inline std::string start_rates(const std::string& engine_log, const std::vector<std::string>& helper_logs, double total_s,
                               double measure_s = 0, double identity_s = 0, double helper_start_s = 0) {
    static const std::regex table(R"(placement: n-gram table .*?, ([0-9.]+) (B|KiB|MiB|GiB)\b.* in ([0-9.]+) s)");
    static const std::regex weights(R"(load: one pass over the container, ([0-9.]+) (B|KiB|MiB|GiB) read in ([0-9.]+) s)");
    const auto say = [](const StartStage& s) {
        char text[96];
        std::snprintf(text, sizeof text, "%.1f GB in %.1f s (%.2f GB/s)", s.bytes / 1e9, s.seconds,
                      s.seconds > 0 ? s.bytes / 1e9 / s.seconds : 0.0);
        return std::string(text);
    };
    std::string helpers;
    StartStage combined;
    size_t reporting = 0;
    for (const auto& log : helper_logs) {
        const StartStage s = helper_stage(log);
        if (s.bytes <= 0 || s.seconds <= 0) continue;
        helpers += (helpers.empty() ? "; helpers " : ", ") + say(s);
        ++reporting;
        combined.bytes += s.bytes;
        combined.seconds = std::max(combined.seconds, s.seconds);   // they load at once
    }
    const StartStage t = engine_stage(engine_log, table), w = engine_stage(engine_log, weights);
    const double reused = reused_table_seconds(engine_log);
    if (measure_s <= 0 && identity_s <= 1 && helper_start_s <= 1 && helpers.empty() && t.bytes <= 0 && w.bytes <= 0 && reused < 0) return {};
    char total[48];
    std::snprintf(total, sizeof total, "start %.1f s", total_s);
    std::string line = total;
    double named = 0;
    const auto phase = [&](const char* name, double seconds) {
        char text[64];
        std::snprintf(text, sizeof text, "; %s %.1f s", name, seconds);
        line += text;
        named += seconds;
    };
    if (identity_s > 1) phase("runtime identity", identity_s);
    if (measure_s > 0) phase("measuring", measure_s);
    if (helper_start_s > 1) phase("helper startup", helper_start_s);
    line += helpers;
    if (reporting > 1 && reporting == helper_logs.size()) line += "; helpers together " + say(combined);
    if (t.bytes > 0) line += "; table " + say(t);
    if (reused >= 0) {
        char text[48];
        std::snprintf(text, sizeof text, "; table reused (%.1f s)", reused);
        line += text;
    }
    if (w.bytes > 0) line += "; weights " + say(w);
    const double rest = total_s - named - combined.seconds - t.seconds - std::max(reused, 0.0) - w.seconds;
    if (rest >= 0) {   // negative means stages overlapped: then there is no remainder to state
        char text[32];
        std::snprintf(text, sizeof text, "; rest %.1f s", rest);
        line += text;
    }
    return line;
}

}  // namespace bc::serving

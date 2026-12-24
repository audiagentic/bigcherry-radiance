#pragma once
/* The derived tail budget: how much of the tail helper's derived expert budget it keeps, in parts per million.
 *
 * Rule: the tail owns the largest set of experts for which its predicted time per layer-chunk does not exceed the
 * slowest head helper's. A helper's time is a fixed cost plus a cost per routed expert (a least-squares fit the helper
 * prints at exit, `service large ...`); the window is the mean routes per layer-chunk the tail and the slowest head
 * serve at the tail's full budget. Routes are taken to fall in proportion to the experts owned, so the ceiling is
 *   head_us = head_fixed + head_ns_per_route x head_routes / 1000
 *   ceiling = (head_us - tail_fixed) x 1000 / tail_ns_per_route   routes
 *   ppm     = min(1000000, ceiling x 1000000 / tail_routes)
 * All integers; the inputs are calibration records, never constants in code. */
#include "calibration.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace bc::serving {

struct ServiceFit {
    int64_t fixed_us = 0;        // service time of a layer-chunk with no routed expert
    int64_t ns_per_route = 0;    // added per routed expert
};

struct TailWindow {
    int64_t tail_routes = 0;     // routes the tail serves per layer-chunk at its full budget
    int64_t head_routes = 0;     // routes the slowest head serves per layer-chunk
};

inline uint64_t tail_fraction_ppm(const ServiceFit& tail, const ServiceFit& head, const TailWindow& w) {
    if (tail.fixed_us < 0 || head.fixed_us < 0 || tail.ns_per_route <= 0 || head.ns_per_route < 0 ||
        w.tail_routes <= 0 || w.head_routes < 0)
        throw std::runtime_error("tail budget: fit and window values must be positive (tail ns_per_route and tail_routes) "
                                 "or non-negative (the rest)");
    const __int128 head_ns = (__int128)head.fixed_us * 1000 + (__int128)head.ns_per_route * w.head_routes;
    const __int128 room_ns = head_ns - (__int128)tail.fixed_us * 1000;
    if (room_ns <= 0)
        throw std::runtime_error("tail budget: the tail's fixed cost per layer-chunk exceeds the slowest head's time, so "
                                 "no tail budget meets the rule; give the tail group budget-mib or drop it");
    const __int128 ceiling = room_ns / tail.ns_per_route;      // routes
    const __int128 ppm = ceiling * 1000000 / w.tail_routes;
    if (ppm >= 1000000) return 1000000;
    if (ppm < 1)
        throw std::runtime_error("tail budget: the ceiling is under one part per million of the tail's routes");
    return (uint64_t)ppm;
}

/* A budget scaled by ppm (rounded down, at least 1 MiB). */
inline uint64_t scale_budget_mib(uint64_t mib, uint64_t ppm) {
    return std::max<uint64_t>(1, (uint64_t)((unsigned __int128)mib * ppm / 1000000));
}

/* What the calibration says about the tail's share. Two kinds of record, per layout (the match) and per card architecture
 * (the key):
 *   calibration.helper.<arch>.service_fixed_us / service_ns_per_route   a card's fit, for the tail and every head arch
 *   calibration.helper_tail.window_tail_routes / window_head_routes     the window the fits were taken at
 * all of which, present together, give the fraction by the rule above; or
 *   calibration.helper_tail.budget_fraction_ppm                         a measured share, used when the fits are not all there.
 * Neither present: nothing (the tail keeps today's full budget; evidence, never a precondition). `detail` names the
 * records used. A cache record wins over a seed at equal match, as everywhere (Calibration::find). */
struct TailShare {
    uint64_t ppm = 1000000;
    std::string detail;
    nlohmann::json inputs = nlohmann::json::array();
};

inline std::optional<TailShare> tail_share(const Calibration& c, const CalibrationMatch& at, const std::string& tail_arch,
                                           const std::vector<std::string>& head_archs) {
    const auto fit = [&](const std::string& arch, std::string* why) -> std::optional<ServiceFit> {
        const std::string base = "calibration.helper." + arch;
        const auto fixed = c.find(base + ".service_fixed_us", at), ns = c.find(base + ".service_ns_per_route", at);
        if (!fixed || !ns) return std::nullopt;
        if (!fixed->value.is_number_integer() || !ns->value.is_number_integer())
            throw std::runtime_error("calibration: " + base + " service values must be integers");
        *why += fixed->describe(base + ".service_fixed_us") + "; " + ns->describe(base + ".service_ns_per_route") + "; ";
        return ServiceFit{fixed->value.get<int64_t>(), ns->value.get<int64_t>()};
    };
    TailShare out;
    std::string why;
    const auto tail = fit(tail_arch, &why);
    const auto tr = c.find("calibration.helper_tail.window_tail_routes", at);
    const auto hr = c.find("calibration.helper_tail.window_head_routes", at);
    bool heads = !head_archs.empty();
    std::vector<ServiceFit> head;
    for (const auto& a : head_archs) {
        const auto f = fit(a, &why);
        if (!f) { heads = false; break; }
        head.push_back(*f);
    }
    if (tail && tr && hr && heads) {
        if (!tr->value.is_number_integer() || !hr->value.is_number_integer())
            throw std::runtime_error("calibration: the tail window routes must be integers");
        const TailWindow w{tr->value.get<int64_t>(), hr->value.get<int64_t>()};
        uint64_t ppm = 0;   // the slowest head sets the ceiling: the largest share over the head architectures
        for (const ServiceFit& h : head) ppm = std::max(ppm, tail_fraction_ppm(*tail, h, w));
        out.ppm = ppm;
        out.detail = "fitted service times: " + why + tr->describe("calibration.helper_tail.window_tail_routes") + "; " +
                     hr->describe("calibration.helper_tail.window_head_routes");
        out.inputs = nlohmann::json::array({"calibration.helper." + tail_arch + ".service_fixed_us",
                                            "calibration.helper." + tail_arch + ".service_ns_per_route",
                                            "calibration.helper_tail.window_tail_routes",
                                            "calibration.helper_tail.window_head_routes"});
        return out;
    }
    if (const auto f = c.find("calibration.helper_tail.budget_fraction_ppm", at)) {
        if (!f->value.is_number_integer() || f->value.get<int64_t>() < 1 || f->value.get<int64_t>() > 1000000)
            throw std::runtime_error("calibration: calibration.helper_tail.budget_fraction_ppm must be an integer in [1, 1000000]");
        out.ppm = (uint64_t)f->value.get<int64_t>();
        out.detail = f->describe("calibration.helper_tail.budget_fraction_ppm");
        out.inputs = nlohmann::json::array({"calibration.helper_tail.budget_fraction_ppm"});
        return out;
    }
    return std::nullopt;
}

}  // namespace bc::serving

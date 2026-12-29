#include "tail_budget.h"
#include <cassert>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <string>

namespace sv = bc::serving;
using Json = nlohmann::json;

template <class F>
static bool refused(F&& f, const char* part) {
    try { f(); }
    catch (const std::exception& e) { return std::string(e.what()).find(part) != std::string::npos; }
    return false;
}

static sv::Calibration load(const std::string& body) {
    return sv::Calibration::load(Json{{"schema_version", 1}, {"entry", Json::parse(body)}});
}

static std::string rec(const std::string& key, long long value, const std::string& match = "{}") {
    return "{\"key\":\"" + key + "\",\"match\":" + match + ",\"value\":" + std::to_string(value) +
           ",\"seeded\":\"d\",\"evidence\":\"e\"}";
}

int main() {
    // The rule: head 560 us + 0.24 us x 9000 routes = 2720 us; tail 1700 us + 1.91 us per route -> 534 routes of 2000.
    const sv::ServiceFit tail{1700, 1910}, head{560, 240};
    assert(sv::tail_fraction_ppm(tail, head, {2000, 9000}) == 267000);
    // The tail already no slower than the head at its full routes keeps all of it.
    assert(sv::tail_fraction_ppm(tail, head, {100, 9000}) == 1000000);
    // A tail whose fixed cost alone exceeds the head's time meets no budget; a zero cost per route is not a fit.
    assert(refused([&] { (void)sv::tail_fraction_ppm({5000, 1910}, head, {2000, 9000}); }, "exceeds the slowest head"));
    assert(refused([&] { (void)sv::tail_fraction_ppm({1700, 0}, head, {2000, 9000}); }, "must be positive"));
    assert(refused([&] { (void)sv::tail_fraction_ppm(tail, head, {0, 9000}); }, "must be positive"));
    // Below one part per million is refused rather than rounded to nothing.
    assert(refused([&] { (void)sv::tail_fraction_ppm({1700, 1910}, {1701, 1}, {2000000000, 0}); }, "under one part per million"));
    // Scaling: rounded down, never below 1 MiB.
    assert(sv::scale_budget_mib(11940, 250000) == 2985);
    assert(sv::scale_budget_mib(11940, 1000000) == 11940);
    assert(sv::scale_budget_mib(3, 1) == 1);

    // Records. The fits (tail gfx1030, head gfx1100) and the window, all present: the rule decides.
    const sv::CalibrationMatch at{"", "flashnext-4gpu", "balanced"};
    const std::string fits =
        rec("calibration.helper.gfx1030.service_fixed_us", 1700) + "," + rec("calibration.helper.gfx1030.service_ns_per_route", 1910) +
        "," + rec("calibration.helper.gfx1100.service_fixed_us", 560) + "," + rec("calibration.helper.gfx1100.service_ns_per_route", 240) +
        "," + rec("calibration.helper_tail.window_tail_routes", 2000) + "," + rec("calibration.helper_tail.window_head_routes", 9000);
    {
        const sv::Calibration c = load("[" + fits + "]");
        const auto s = sv::tail_share(c, at, "gfx1030", {"gfx1100"});
        assert(s && s->ppm == 267000);
        assert(s->detail.find("fitted service times") != std::string::npos);
        assert(s->inputs.size() == 4);
    }
    // The fitted share wins over a measured fraction, and the slower of two head architectures (the larger time) sets the ceiling.
    {
        const sv::Calibration c = load("[" + fits + "," + rec("calibration.helper_tail.budget_fraction_ppm", 900000) + "," +
                                       rec("calibration.helper.gfx1010.service_fixed_us", 900) + "," +
                                       rec("calibration.helper.gfx1010.service_ns_per_route", 240) + "]");
        assert(sv::tail_share(c, at, "gfx1030", {"gfx1100"})->ppm == 267000);
        const auto two = sv::tail_share(c, at, "gfx1030", {"gfx1100", "gfx1010"});
        assert(two && two->ppm > 267000 && two->ppm == sv::tail_fraction_ppm(tail, {900, 240}, {2000, 9000}));
    }
    // A missing piece (a head arch without a fit) falls to the measured fraction; with no fraction either: nothing.
    {
        const sv::Calibration c = load("[" + fits + "," + rec("calibration.helper_tail.budget_fraction_ppm", 250000) + "]");
        const auto s = sv::tail_share(c, at, "gfx1030", {"gfx1100", "gfx1010"});
        assert(s && s->ppm == 250000 && s->detail.find("budget_fraction_ppm") != std::string::npos);
        assert(!sv::tail_share(load("[" + rec("calibration.helper.gfx1030.service_fixed_us", 1700) + "]"), at, "gfx1030", {"gfx1100"}));
        assert(!sv::tail_share(load("[]"), at, "gfx1030", {"gfx1100"}));
    }
    // A fraction outside (0, 1000000] and non-integer fits are refused.
    assert(refused([&] { (void)sv::tail_share(load("[" + rec("calibration.helper_tail.budget_fraction_ppm", 0) + "]"), at, "a", {"b"}); },
                   "in [1, 1000000]"));
    {
        const sv::Calibration c = load("[{\"key\":\"calibration.helper.a.service_fixed_us\",\"value\":\"x\",\"seeded\":\"d\",\"evidence\":\"e\"},"
                                       "{\"key\":\"calibration.helper.a.service_ns_per_route\",\"value\":1,\"seeded\":\"d\",\"evidence\":\"e\"}]");
        assert(refused([&] { (void)sv::tail_share(c, at, "a", {"b"}); }, "must be integers"));
    }
    // Scope: a record for one layout does not reach another; the release's seed names flashnext-4gpu only.
    {
        const sv::Calibration c = load("[" + rec("calibration.helper_tail.budget_fraction_ppm", 400000, "{\"layout\":\"other\"}") + "]");
        assert(!sv::tail_share(c, at, "gfx1030", {"gfx1100"}));
        assert(sv::tail_share(c, {"", "other", "balanced"}, "gfx1030", {"gfx1100"})->ppm == 400000);
    }
    {
        const sv::Calibration standard = sv::Calibration::standard();
        const auto s = sv::tail_share(standard, at, "gfx1030", {"gfx1100"});
        assert(s && s->ppm == 250000 && s->detail.find("2090.25.0") != std::string::npos);
        for (const char* layout : {"flashnext-4gpu-bf16i8", "flashnext-2xtx-rdna2-tail", "flashnext-2xtx-rdna2-tail-combine",
                                   "flashnext-tp2xtx"})
            assert(!sv::tail_share(standard, {"", layout, "balanced"}, "gfx1030", {"gfx1100"}));
    }
    // A cache record of the same match wins over the seed (the cache is the refit).
    {
        const sv::Calibration c = sv::Calibration::load(
            Json{{"schema_version", 1}, {"entry", Json::parse("[" + rec("calibration.helper_tail.budget_fraction_ppm", 250000, "{\"layout\":\"x\"}") + "]")}});
        assert(sv::tail_share(c, {"", "x", "balanced"}, "a", {"b"})->ppm == 250000);
    }
    return 0;
}

// RSC24: the limit table against Timing and the x-bigcherry decoder.
#include "session_limits.h"
#include "xbigcherry.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace bc::serving;
using std::chrono::seconds;
using Json = nlohmann::json;

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)

static Json config(Json limits) {
    return Json{{"schema", 1}, {"description", "t"}, {"ranks", Json::array({{{"arch", "gfx1100"}, {"count", 1}}})},
                {"limits", std::move(limits)}};
}

static bool refused(const Json& limits) {
    try { (void)decode_x_bigcherry(config(limits)); } catch (const std::invalid_argument&) { return true; }
    return false;
}

int main() {
    // every key of the table is accepted, sets its own field and no other, and is named by explain
    for (const Limit& limit : kLimits) {
        Timing timing;
        apply_limits(decode_x_bigcherry(config({{limit.key, 7}})).limits, timing);
        for (const Limit& other : kLimits)
            CHECK(timing.*other.field == (&other == &limit ? std::chrono::milliseconds(seconds(7)) : Timing{}.*other.field));
        CHECK(describe_limits({{limit.key, 7}}).find(std::string(limit.key) + " 7 (x-bigcherry.limits)") !=
              std::string::npos);
        for (const Json& bad : {Json(0), Json(-1), Json(1.5), Json("60"), Json(true)})
            CHECK(refused({{limit.key, bad}}));
    }
    CHECK(refused({{"poll-s", 1}}));

    // the totals follow the phases, per helper, and an override of one phase carries through
    Timing timing;
    CHECK(timing.helper_stop() == timing.stop_grace);
    CHECK(timing.measuring_total(3) == seconds(3 * 900 + 900));
    CHECK(timing.serving_total(3) == seconds(3 * 180 + 600 + 90));
    CHECK(timing.stop_total(3) == seconds(3 * 60 + 3 * 120));
    apply_limits({{"stop-grace-s", 180}, {"helper-ready-s", 10}}, timing);
    CHECK(timing.serving_total(3) == seconds(30 + 600 + 90));
    CHECK(timing.stop_total(1) == seconds(540 + 360));
    apply_limits({{"helper-stop-s", 5}}, timing);
    CHECK(timing.stop_total(1) == seconds(540 + 10));
    std::puts("limits_test: ok");
    return 0;
}

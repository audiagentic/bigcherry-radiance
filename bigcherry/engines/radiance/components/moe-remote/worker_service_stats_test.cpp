// Card-free test of the helper's service-time totals: the lane-class split and the report text.
#include "worker_service_stats.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using r3::service::Stats;

static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "service stats FAIL: %s\n", why); std::exit(1); }
}
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static std::string capture(const Stats& s, const uint32_t* rows) {
    std::FILE* f = std::tmpfile();
    check(f != nullptr, "tmpfile");
    s.report(f, rows);
    std::fflush(f);
    std::rewind(f);
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof buf, f)) out += buf;
    std::fclose(f);
    return out;
}

int main() {
    // Lane split: 2 lanes per class, 4 small classes, so lanes 0..7 are small and lane 8 and up are large.
    {
        Stats s(10, 2, 4);
        check(s.is_small(0) && s.is_small(7) && !s.is_small(8) && !s.is_small(9), "lane classes");
        s.record_small(0, 100.0);
        s.record_small(1, 200.0);   // class 0
        s.record_small(2, 50.0);    // class 1
        s.record_small(0, -1.0);    // rejected
        s.record_small(0, std::nan(""));
        check(s.small_class(0).n == 2 && near(s.small_class(0).us, 300.0, 1e-9), "small class 0 totals");
        check(s.small_class(1).n == 1 && s.small_class(2).n == 0, "small class 1 and empty class 2");
        const uint32_t rows[4] = {8, 16, 32, 64};
        const std::string text = capture(s, rows);
        check(text.find("service small class=0 rows_le=8 samples=2 mean_us=150.00") != std::string::npos, "class 0 line");
        check(text.find("service small class=1 rows_le=16 samples=1 mean_us=50.00") != std::string::npos, "class 1 line");
        check(text.find("class=2") == std::string::npos, "no line for an empty class");
    }
    std::puts("service stats: ok");
    return 0;
}

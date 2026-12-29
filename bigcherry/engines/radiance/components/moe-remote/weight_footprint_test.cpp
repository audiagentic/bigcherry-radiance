// RUM26 S1a: sizing from the layout. The sizes are the layout's, the slot cost rounds each operand, and nothing is answered before
// the layout was primed (the worker primes before slot_plan/slot_cost/upload; this test is that order).
#include "weight_footprint.h"

#include <cstdio>
#include <cstdlib>

using r3::weight_footprint::Footprint;
using r3::weight_footprint::Matrix;
using r3::weight_footprint::arena_round;

static void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "r3_weight_footprint_test: FAILED %s\n", why); std::exit(1); }
}

int main() {
    int64_t c = -1, s = -1;
    Footprint f;
    check(!f.primed() && !f.sizes(true, 8, 8, &c, &s), "a footprint answers before it is primed");
    check(!f.prime({4096, 2048, 0, 64}, {2048, 1024, 100, 8}), "a layout with no weight bytes was accepted");
    check(!f.prime({4096, 2048, 100, -1}, {2048, 1024, 100, 8}), "a negative scale size was accepted");
    check(!f.primed(), "a refused prime left the footprint primed");
    check(f.prime({4096, 2048, 4194304, 262144}, {2048, 2048, 2097152, 131072}), "valid layouts refused");
    check(f.sizes(true, 4096, 2048, &c, &s) && c == 4194304 && s == 262144, "gate/up sizes are not the layout's");
    check(f.sizes(false, 2048, 2048, &c, &s) && c == 2097152 && s == 131072, "down sizes are not the layout's");
    check(!f.sizes(true, 2048, 2048, &c, &s) && !f.sizes(false, 4096, 2048, &c, &s), "an entry of another shape was sized");
    // A failed re-prime drops the previous answer.
    check(!f.prime({0, 0, 0, 0}, {0, 0, 0, 0}) && !f.sizes(true, 4096, 2048, &c, &s), "a stale primed answer survived");
    // A format with no scale operand (IQ2): the scale is absent, not a rounded minimum.
    check(f.prime({4096, 2048, 1000, 0}, {2048, 2048, 500, 0}) && f.sizes(true, 4096, 2048, &c, &s) && s == 0,
          "an absent scale was not kept absent");
    check(Footprint::slot_bytes(1000, 0, 500, 0) == arena_round(1000) + arena_round(500), "no-scale slot cost");
    // Each operand rounds on its own: 300 and 300 take 512 + 512, not the 768 of their sum.
    check(Footprint::slot_bytes(300, 300, 256, 1) == 512 + 512 + 256 + 256, "per-operand rounding");
    check(arena_round(0) == 256 && arena_round(256) == 256 && arena_round(257) == 512, "arena rounding");
    check(Footprint::slot_bytes(INT64_MAX, INT64_MAX, INT64_MAX, INT64_MAX) == 0, "an overflowing slot cost was accepted");
    std::puts("r3_weight_footprint_test: ok");
    return 0;
}

#include "lane_reload.h"

#include <cstdio>

using namespace r3::lane_reload;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

int main() {
    /* The park released fronts up to 112 of generation 1; generation 2 queued 109 again and it has not started. */
    CHECK(behind(stamp(1, 112), 2, 109));
    /* RSC56 step B, a release inside a burst: done 108, the released fronts had begun up to 112. Without a new arm their
     * stamp answers for 109 queued again and the net never fires; so the lane is armed again before it re-queues. */
    CHECK(!behind(stamp(2, 112), 2, 109));
    CHECK(behind(stamp(2, 112), 3, 109));
    CHECK(behind(stamp(2, 109), 3, 109));   /* nor does the released front of the same number answer for it */
    /* A call that did nothing waits the bound again and counts as no failure. */
    Watch idle;
    idle.open(5, 0);
    idle.waited(10000000);
    CHECK(!idle.overdue(10000001, 100) && idle.failed == 0 && !idle.freed);
    CHECK(idle.overdue(20000000, 100));
    CHECK(!behind(stamp(2, 109), 2, 109));
    CHECK(!behind(stamp(2, 110), 2, 109));
    CHECK(behind(stamp(2, 108), 2, 109));
    /* A late store of the old generation leaves the new front not started. */
    CHECK(behind(stamp(1, 4000), 2, 109));
    /* Wrap of sequence and of generation. */
    CHECK(behind(stamp(2, 0xffffffffu), 2, 1u));
    CHECK(!behind(stamp(2, 1u), 2, 0xffffffffu));
    CHECK(behind(stamp(0xffffffffu, 7), 0u, 1));

    CHECK(bound_us(0, 20) == 0);
    CHECK(bound_us(170, 0) == 2000000);       /* first request: the stall wait */
    CHECK(bound_us(3000000, 0) == 3000000);
    CHECK(bound_us(0, 0) == 0);
    CHECK(bound_us(170, 20) == 170);
    CHECK(bound_us(170, 900) == 900);

    Watch w;
    w.open(5, 1000);
    CHECK(!w.overdue(1901000, 170));          /* no release measured yet: the stall wait */
    CHECK(w.overdue(2001001, 170));
    CHECK(!w.overdue(1000000000, 0));
    Watch first = w;                          /* a first request the net frees counts for nothing */
    first.freed = true;
    CHECK(!first.overdue(1000000000, 170));
    first.release(5000000);
    first.open(6, 6000000);
    CHECK(!first.overdue(7900000, 170));
    CHECK(first.overdue(8000001, 170));
    w.release(1020);
    CHECK(w.slowest_release == 20);
    CHECK(!w.overdue(1000000, 170));          /* released: a slow request is not a stall */
    w.open(6, 2000);
    w.open(6, 2500);                          /* the same request keeps its clock */
    CHECK(!w.overdue(2170, 170));
    CHECK(w.overdue(2171, 170));
    CHECK(!w.overdue(1000000, 0));            /* no reload timed: no net */
    w.freed = true;
    CHECK(!w.overdue(1000000, 170));          /* once a request */
    w.release(9000000);
    CHECK(w.slowest_release == 20);           /* a freed request is not a normal wait */
    w.open(7, 9000000);
    CHECK(w.overdue(9000171, 170));


    /* A fake lane whose reload call fails: the request stays unfreed, waits its bound again, and the third failure in a
     * row stops the helper. */
    Watch failing;
    failing.open(5, 0);
    const uint64_t late = 10000000;
    CHECK(failing.overdue(late, 100));
    CHECK(!failing.reloaded(false, late) && !failing.freed);
    CHECK(!failing.overdue(late + 1, 100));
    CHECK(failing.overdue(2 * late, 100));
    CHECK(!failing.reloaded(false, 2 * late));
    CHECK(failing.reloaded(false, 3 * late));
    /* One that succeeds frees the request and starts the count again. */
    Watch ok;
    ok.open(5, 0);
    CHECK(!ok.reloaded(false, late));
    CHECK(!ok.reloaded(true, 2 * late) && ok.freed && ok.failed == 0);
    CHECK(!ok.overdue(3 * late, 100));

    if (failures) return 1;
    std::puts("lane_reload: all cases pass");
    return 0;
}

#include "lane_in_use.h"
#include "native_prequeue_contract.h"

#include <cstdio>
#include <initializer_list>

using r3::lane_in_use::Choice;

static int failures = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); ++failures; } } while (0)

/* A lane with request 1 finished and 2 to 4 queued ahead. `passed`: the front of 2 was released before it saw the
 * limit, so 2 is published by the drain. */
struct FakeLane {
    r3::native_prequeue::Claim claim;
    uint32_t finished = 1;
    bool passed;
    explicit FakeLane(bool p) : passed(p) {
        claim.arm(0, 1, true, true);
        for (uint32_t s = 1; s <= 4; ++s) claim.enqueue(s);
    }
    uint32_t done() const { return finished; }
    bool limit(uint32_t n) { return claim.cancel(n); }
    bool drain() {
        if (passed) finished = 2;
        claim.stream_drained();
        return true;
    }
};

/* The release, the limit opened again, the next request queued and a park at once. */
static void released(bool passed, uint32_t goes_on_after) {
    FakeLane lane(passed);
    uint32_t done = 0;
    CHECK(r3::lane_in_use::release(lane, &done) && done == goes_on_after);
    CHECK(lane.claim.resume());
    CHECK(lane.claim.cancel(done));             /* a park with nothing queued since */
    lane.claim.stream_drained();
    CHECK(lane.claim.resume() && lane.claim.enqueue(done + 1));
    CHECK(!lane.claim.enqueue(done + 1));       /* served once */
}

int main() {
    /* One small lane, as every shipped layout has: it stays the main one whatever finishes, and queues what it did before:
     * up to the depth past the last finished, published or not. */
    Choice one;
    for (int i = 0; i < 1000; ++i) CHECK(one.finished(0, 1, 96) == 0);
    for (uint32_t done : {0u, 1u, 108u, 0xfffffffdu})
        for (uint32_t ahead = 1; ahead <= 6; ++ahead)
            for (uint32_t published : {done, done + 1u, done + 9u})
                CHECK(r3::lane_in_use::queue_now(done + ahead, done, 4, one.main == 0, published) == (ahead - 1u < 4u));
    /* A side lane queues what is published and no more. */
    CHECK(!r3::lane_in_use::queue_now(109, 108, 4, false, 108));
    CHECK(r3::lane_in_use::queue_now(109, 108, 4, false, 109));
    CHECK(!r3::lane_in_use::queue_now(113, 108, 4, false, 200));
    released(true, 2);    /* published past the limit: 2 is not queued again */
    released(false, 1);   /* stopped by it: 2 is queued again */
    Choice c;
    CHECK(c.main == 0);
    /* Nothing changes before the window is full. */
    CHECK(c.finished(1, 95, 96) == 0);
    CHECK(c.finished(1, 1, 96) == 1);
    /* The window starts again. */
    CHECK(c.total == 0 && c.seen[1] == 0);
    /* Half is not more than half: the main class stays. */
    c.finished(0, 48, 96);
    CHECK(c.finished(2, 48, 96) == 1);
    /* No class above half: it stays. */
    c.finished(0, 40, 96);
    c.finished(2, 40, 96);
    CHECK(c.finished(3, 16, 96) == 1);
    /* More than half, among three. */
    c.finished(0, 20, 96);
    c.finished(2, 60, 96);
    CHECK(c.finished(3, 16, 96) == 2);
    /* Several completions seen at once may pass the window. */
    CHECK(c.finished(3, 200, 96) == 3);
    /* A class that is none of the small ones changes nothing. */
    CHECK(c.finished(4, 1000, 96) == 3 && c.total == 0);
    return failures ? 1 : 0;
}

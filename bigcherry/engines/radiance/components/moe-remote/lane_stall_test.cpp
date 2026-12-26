#include "lane_stall.h"
#include <cstdio>
#include <cstdlib>
#include <thread>
using namespace r3::lane_stall;
static void check(bool ok, const char* why) { if (!ok) { std::fprintf(stderr, "r3_lane_stall_test: FAILED %s\n", why); std::exit(1); } }
int main() {
    Watch w;
    Seen s;
    check(!w.poll(0, 0, &s) && !w.poll(0, 10000, &s), "an idle lane says nothing");
    /* Normal use: each request is taken and finished between two looks, or within the limit. */
    for (uint32_t n = 1; n < 100; ++n) {
        const uint64_t at = n * 1500ull;
        check(!w.poll(n, at, &s), "a new request is not a stall");
        w.take(n);
        w.set(Stage::Draining);
        check(!w.poll(n, at + 100, &s), "a running request is not a stall");
        w.set(Stage::Waiting);
    }
    /* The thread stays busy after request 3 while the engine asks for 4. */
    Watch a;
    a.take(3);
    a.set(Stage::Collecting);
    check(!a.poll(4, 1000, &s), "first look starts the clock");
    check(!a.poll(4, 1000 + kStallMs - 1, &s), "not before the limit");
    check(a.poll(4, 1000 + kStallMs, &s), "reported at the limit");
    check(s.asked == 4 && s.taken == 3 && s.stage == Stage::Collecting, "numbers and stage");
    check(!a.poll(4, 100000, &s), "reported once");
    /* A request taken and not finished is reported too, and a later one is a new state. */
    a.take(4);
    a.set(Stage::Launched);
    check(!a.poll(4, 200000, &s), "new state restarts the clock");
    check(a.poll(4, 200000 + kStallMs, &s) && s.taken == 4 && s.stage == Stage::Launched, "unfinished request");
    a.set(Stage::Waiting);
    check(!a.poll(4, 300000, &s) && !a.poll(4, 400000, &s), "finished: nothing to say");
    check(!a.poll(5, 500000, &s) && a.poll(5, 500000 + kStallMs, &s) && s.stage == Stage::Waiting, "never taken while waiting");
    /* Two threads look, each with the clock it read before: the older look arrives second and changes nothing. */
    Watch o;
    o.take(1);
    o.set(Stage::Launched);
    check(!o.poll(1, 1001, &s), "first look");
    check(!o.poll(1, 1000, &s), "an older look does not wrap the clock into a report");
    check(!o.poll(2, 999, &s), "nor does its request word restart it");
    check(!o.poll(1, 1001 + kStallMs - 1, &s), "not before the limit");
    check(o.poll(1, 1001 + kStallMs, &s), "reported at the limit");
    /* An older look with an older request word changes neither the state nor the clock. */
    Watch p;
    p.take(1);
    p.set(Stage::Launched);
    check(!p.poll(2, 5000, &s), "first look at request 2");
    check(!p.poll(1, 4000, &s), "an older look is dropped");
    check(p.poll(2, 5000 + kStallMs, &s) && s.asked == 2, "the clock and the request are those of the newer look");
    /* The helper's gate: one look at a time, the next at least kLookMs later, its time read inside. */
    Gate gate;
    uint64_t at = 1000;
    int looks = 0;
    const auto clock = [&] { return at; };
    gate.pass(clock, [&](uint64_t now) {
        ++looks;
        check(now == 1000, "the time of the look");
        at = 1000 + kLookMs;   /* due again, but this look still holds the gate */
        std::thread([&] { gate.pass(clock, [&](uint64_t) { ++looks; }); }).join();
    });
    check(looks == 1, "two threads at once look once");
    at = 1000 + kLookMs - 1;
    gate.pass(clock, [&](uint64_t) { ++looks; });
    check(looks == 1, "not before the next one is due");
    at = 1000 + kLookMs;
    gate.pass(clock, [&](uint64_t now) { ++looks; check(now == 1000 + kLookMs, "the second look's time"); });
    check(looks == 2, "then one more");
    std::puts("r3_lane_stall_test: ok");
    return 0;
}

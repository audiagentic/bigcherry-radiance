#include "worker_stop_cause.h"
#include <csignal>
#include <cstdio>
#include <cstdlib>
using namespace r3::moe_shm;
static void check(bool ok, const char* why) { if (!ok) { std::fprintf(stderr, "r3_worker_stop_cause_test: FAILED %s\n", why); std::exit(1); } }
int main() {
    std::atomic<uint64_t> cause{0};
    check(stop_cause_text(cause.load()).find("none recorded") == 0, "no cause before a stop");
    record_stop_site(cause, "/a/b/worker_lanes.h", 137);
    check(stop_cause_text(cause.load()) == "request_stop at worker_lanes.h:137", "a site names its file and line");
    record_stop_signal(cause, SIGTERM);
    record_stop_site(cause, "/a/b/other.h", 9);
    check(stop_cause_text(cause.load()) == "request_stop at worker_lanes.h:137", "the first cause is kept");
    cause.store(0);
    record_stop_signal(cause, SIGTERM);
    check(stop_cause_text(cause.load()) == "signal 15", "a signal names its number");
    record_stop_site(cause, __FILE__, __LINE__);
    check(stop_cause_text(cause.load()) == "signal 15", "a signal first stays first");
    std::puts("r3_worker_stop_cause_test: ok");
    return 0;
}

#include "worker_stop_cause.h"
#include <csignal>
#include <cstdio>
#include <cstdlib>
using namespace r3::moe_shm;
static void check(bool ok, const char* why) { if (!ok) { std::fprintf(stderr, "r3_worker_stop_cause_test: FAILED %s\n", why); std::exit(1); } }
int main() {
    check(stop_cause_text().find("none recorded") == 0, "no cause before a stop");
    record_stop_site("/a/b/worker_lanes.h", 137);
    check(stop_cause_text() == "request_stop at worker_lanes.h:137", "a site names its file and line");
    record_stop_signal(SIGTERM);
    record_stop_site("/a/b/other.h", 9);
    check(stop_cause_text() == "request_stop at worker_lanes.h:137", "the first cause is kept");
    g_stop_cause.store(0);
    record_stop_signal(SIGTERM);
    check(stop_cause_text() == "signal 15", "a signal names its number");
    record_stop_site(__FILE__, __LINE__);
    check(stop_cause_text() == "signal 15", "a signal first stays first");
    std::puts("r3_worker_stop_cause_test: ok");
    return 0;
}

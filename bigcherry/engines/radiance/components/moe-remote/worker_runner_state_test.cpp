// Two runners in one process keep their settings, card, stop word and stop cause apart (ENG29).
#include "worker_stop.h"
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
using namespace r3_serving;
static void check(bool ok, const char* why) { if (!ok) { std::fprintf(stderr, "r3_worker_runner_state_test: FAILED %s\n", why); std::exit(1); } }
static RunnerContext* on_signal_runner = nullptr;
int main() {
    bc::serving::HelperSettings first, second;
    first.role = "helper0"; second.role = "helper1";
    RunnerContext a(std::move(first), 2), b(std::move(second), 3);
    check(!bound_runner, "a thread starts unbound");
    {
        RunnerBinding outer(a);
        { RunnerBinding inner(b); check(settings().role == "helper1" && runner().device == 3, "the inner binding"); }
        check(settings().role == "helper0" && runner().device == 2, "the outer binding returns");
    }
    check(!bound_runner, "the binding ends with its scope");

    std::atomic<int> ready{0};
    std::string role_a, role_b;
    auto wait = [&](RunnerContext& c, std::string& role) {
        RunnerBinding bound(c);
        role = settings().role;
        ++ready;
        while (!stopping())
            (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&c.stop_word), FUTEX_WAIT_PRIVATE, 0, nullptr, nullptr, 0);
    };
    std::thread ta([&] { wait(a, role_a); }), tb([&] { wait(b, role_b); });
    while (ready != 2) std::this_thread::yield();
    { RunnerBinding bound(a); request_stop("/x/worker_lanes.h", 7); }
    ta.join();
    check(role_a == "helper0" && role_b == "helper1", "each thread reads its own settings");
    check(b.stop_word.load() == 0 && b.stop_cause.load() == 0, "stopping one runner leaves the other running");
    check(r3::moe_shm::stop_cause_text(a.stop_cause.load()) == "request_stop at worker_lanes.h:7", "the first runner's cause");
    on_signal_runner = &b;
    std::signal(SIGTERM, [](int sig) { request_stop_signal(*on_signal_runner, sig); });
    std::raise(SIGTERM);   // this thread is bound to no runner
    tb.join();
    check(r3::moe_shm::stop_cause_text(b.stop_cause.load()) == "signal 15", "the second runner's cause");
    std::puts("r3_worker_runner_state_test: ok");
    return 0;
}

// RankLaunch: each rank's ticket and seal start the kernels of the table its own row init handed over.
#include "rank_launch.h"

#include <cstdio>
#include <cstdlib>

namespace {
int g_calls[4];
int ticket_a(const R3MoeMailboxDevice*, StepTicket, void*) { ++g_calls[0]; return RAD_OK; }
int seal_a(const R3MoeMailboxDevice*, StepTicket, void*) { ++g_calls[1]; return RAD_OK; }
int ticket_b(const R3MoeMailboxDevice*, StepTicket, void*) { ++g_calls[2]; return RAD_OK; }
int seal_b(const R3MoeMailboxDevice*, StepTicket, void*) { ++g_calls[3]; return RAD_OK; }

void check(bool good, const char* name) {
    if (!good) { std::fprintf(stderr, "r3_rank_launch_test: FAIL %s\n", name); std::exit(1); }
}
}  // namespace

int main() {
    const R3MoeMailboxLaunch a{sizeof(R3MoeMailboxLaunch), ticket_a, seal_a};
    const R3MoeMailboxLaunch b{sizeof(R3MoeMailboxLaunch), ticket_b, seal_b};
    RankLaunch rank[2];
    const R3MoeMailboxDevice dev{};
    check(rank[0].ticket(&dev, {}, nullptr) == RAD_E_STATE, "no table yet: ticket refused");
    check(rank[0].seal(&dev, {}, nullptr) == RAD_E_STATE, "no table yet: seal refused");
    check(rank[0].install(&a) == RAD_OK && rank[1].install(&b) == RAD_OK, "a table a rank");
    check(rank[0].ticket(&dev, {}, nullptr) == RAD_OK && g_calls[0] == 1 && g_calls[2] == 0, "rank 0 ticket is its own");
    check(rank[1].seal(&dev, {}, nullptr) == RAD_OK && g_calls[3] == 1 && g_calls[1] == 0, "rank 1 seal is its own");
    check(rank[0].seal(&dev, {}, nullptr) == RAD_OK && g_calls[1] == 1, "rank 0 seal is its own");
    check(rank[1].ticket(&dev, {}, nullptr) == RAD_OK && g_calls[2] == 1, "rank 1 ticket is its own");
    check(rank[0].install(&a) == RAD_OK, "the same table again");
    check(rank[0].install(&b) == RAD_E_STATE, "another library on a rank");
    check(rank[0].ticket(&dev, {}, nullptr) == RAD_OK && g_calls[0] == 2, "the refused table changed nothing");
    R3MoeMailboxLaunch bad = a;
    check(rank[0].install(nullptr) == RAD_E_INVAL, "null");
    bad.struct_size = 8;
    check(rank[0].install(&bad) == RAD_E_INVAL, "wrong size");
    bad = a; bad.ticket = nullptr;
    check(rank[0].install(&bad) == RAD_E_INVAL, "no ticket");
    bad = a; bad.seal = nullptr;
    check(rank[0].install(&bad) == RAD_E_INVAL, "no seal");
    rank[0].reset();
    check(rank[0].ticket(&dev, {}, nullptr) == RAD_E_STATE, "after reset");
    check(rank[0].install(&b) == RAD_OK, "after reset any table");
    std::puts("r3_rank_launch_test: OK");
    return 0;
}

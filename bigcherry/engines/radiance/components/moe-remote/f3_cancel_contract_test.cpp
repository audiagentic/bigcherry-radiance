/* Cancellation at the retained admission/residency ownership boundary.
 * activate() is the residency commit; no native weight-copy commit runs here. */
#include "admission_ledger.h"
#include "worker_residency.h"
#include <cstdio>
#include <cstdlib>
using namespace r3::residency;
static unsigned checks = 0;
static void check(bool ok, const char* name) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", name); std::exit(1); }
}
static void residency() {
    for (unsigned stage = 0; stage < 3; ++stage) {
        Ledger l(1024, 32, 128, 2);
        uint32_t incumbent = UINT32_MAX, incoming = UINT32_MAX;
        check(l.bootstrap(1,128,1,&incumbent) == Result::OK, "incumbent owns active bytes");
        check(l.reserve(2,128,2,true,&incoming) == Result::OK, "reserve separate incoming destination");
        if (stage) {
            check(l.start_copy(incoming) == Result::OK, "start copy");
            check(l.cancel(incoming,false) == Result::INVALID && l.charged() == 256 && l.slots()[incoming].state == State::COPYING, "undrained copy cannot release ownership");
        }
        if (stage == 2) {
            for (unsigned plane=0;plane<4;++plane)
                check(l.plane_complete(incoming,plane) == Result::OK, "complete each plane");
            check(l.ready(incoming) == Result::OK, "all planes ready before commit");
        }
        check(l.cancel(incoming,true) == Result::OK && l.charged() == 128 && l.slots()[incoming].state == State::FREE, "precommit cancellation releases incoming charge once");
        check(l.cancel(incoming,true) == Result::INVALID && l.charged() == 128, "duplicate cancellation cannot release twice");
        check(l.slots()[incumbent].state == State::ACTIVE && l.slots()[incumbent].epoch == 1, "incumbent unchanged by cancellation");
        uint32_t retry=UINT32_MAX;
        check(l.reserve(2,128,2,true,&retry) == Result::OK && retry == incoming && l.start_copy(retry) == Result::OK, "cancelled physical slot and copy capacity reusable");
        for (unsigned plane=0;plane<4;++plane) check(l.plane_complete(retry,plane) == Result::OK, "retry completes planes");
        check(l.ready(retry) == Result::OK && l.activate(retry,2) == Result::OK, "commit incoming residency ownership");
        check(l.cancel(retry,true) == Result::INVALID && l.charged() == 256 && l.slots()[retry].state == State::ACTIVE && l.slots()[retry].epoch == 2, "postcommit cancel cannot free active destination");
        check(l.retire(retry) == Result::OK && l.cancel(retry,true) == Result::INVALID, "retiring destination is not cancellable");
        check(l.reclaim(retry,false) == Result::INVALID && l.charged() == 256, "live readers retain postcommit destination");
        check(l.reclaim(retry,true) == Result::OK && l.charged() == 128 && l.valid(), "reference proof permits reclamation");
    }
}
static void admission() {
    using A = r3::admission::Ledger;
    A l(2); StepTicket a{}, unused{}, retry{};
    check(l.initialize(7,1) && l.try_admit(1,&a)==A::Result::Ok && l.bind(a.ticket_id,1), "bind live parent");
    check(l.try_admit(1,&unused)==A::Result::Ok && l.cancel(unused.ticket_id), "cancel unbound tail");
    check(l.try_admit(1,&retry)==A::Result::Ok && retry.ticket_id==unused.ticket_id && retry.ticket_id%2!=a.ticket_id%2 && l.valid(a,0), "cancelled ID reuse cannot alias live parent ring slot");
    check(l.bind(retry.ticket_id,2) && !l.cancel(retry.ticket_id) && l.stopped() && l.outstanding()==2, "bound admission cancellation faults without releasing tickets");
    A order(2); StepTicket first{}, last{};
    check(order.initialize(7,1) && order.try_admit(1,&first)==A::Result::Ok && order.try_admit(1,&last)==A::Result::Ok, "two unused reservations");
    check(!order.cancel(first.ticket_id) && order.stopped() && order.outstanding()==2, "non-tail cancellation faults without changing ownership");
}
int main() {
    residency(); admission();
    std::printf("PASS cancellation contract (3 precommit stages + admission; %u checks)\n",checks);
}

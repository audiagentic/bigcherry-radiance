/* Delayed host replay of the retained predicates, not native tape execution. */
#include "admission_ledger.h"
#include "consumption_ring.h"
#include "mailbox_completion.h"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using r3::admission::Ledger;
using namespace r3::mailbox_completion;
static unsigned checks = 0;
static void check(bool ok, const char* name) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", name); std::exit(1); }
}
static std::vector<uint32_t> copy(const StepTicket& t) {
    std::vector<uint32_t> words(published_ticket_offset(1, 8) + 4);
    const auto i = published_ticket_offset(1, 8);
    words[i] = uint32_t(t.ticket_id); words[i+1] = uint32_t(t.ticket_id >> 32);
    words[i+2] = t.placement_epoch; words[i+3] = t.generation_slot;
    return words;
}
int main() {
    const char* mutation = std::getenv("F3_MUTATE");
    const bool live = mutation && std::strcmp(mutation, "read-live-cell") == 0;
    check(!mutation || live, "recognized negative control");
    Ledger ledger(2);
    check(ledger.initialize(7, 1), "initialize admission");
    ConsumptionStamp stamps[2]{};
    for (unsigned cycle = 0; cycle < 4; ++cycle) {
        StepTicket a{}, b{};
        check(ledger.try_admit(1, &a) == Ledger::Result::Ok && ledger.bind(a.ticket_id, 2*cycle), "bind older parent");
        check(ledger.try_admit(1, &b) == Ledger::Result::Ok && ledger.bind(b.ticket_id, 2*cycle+1), "bind newer parent");
        r3::consumption::arm(stamps, 2, a);
        r3::consumption::arm(stamps, 2, b);
        auto saved = copy(a);
        StepTicket cell = b; // setter for the next parent already ran
        const auto overwritten = copy(cell);
        StepTicket delayed{};
        check(pass_ticket((live ? overwritten : saved).data(), published_ticket_offset(1,8), &delayed), "decode delayed pass");
        check(delayed.ticket_id == a.ticket_id, "delayed pass retains older immutable ticket");
        Request q{}; q.sequence = 19; q.placement_epoch = a.placement_epoch; q.generation_slot = a.generation_slot;
        check(matches_request(delayed, 19, q), "delayed request identity matches");
        q.placement_epoch++;
        check(!matches_request(delayed, 19, q), "stale request epoch refused");
        q.placement_epoch = a.placement_epoch; q.generation_slot ^= 1u;
        check(!matches_request(delayed, 19, q), "stale request slot refused");
        q.generation_slot = a.generation_slot; q.sequence++;
        check(!matches_request(delayed, 19, q), "stale request sequence refused");
        StepTicket forged = a; forged.placement_epoch++;
        check(!ledger.valid(forged, 0), "admission refuses wrong epoch");
        forged = a; forged.generation_slot ^= 1u;
        check(!ledger.valid(forged, 0) && !ledger.valid(a, 1), "admission refuses wrong generation and rank");
        auto& old = stamps[a.ticket_id % 2];
        auto& young = stamps[b.ticket_id % 2];
        ++old.published_count; ++young.published_count; ++young.consumed_count;
        check(!r3::consumption::seal_ready(old,a), "unconsumed old pass cannot seal");
        check(ledger.host_complete(b.ticket_id), "younger host completion");
        auto prove = [&](const StepTicket& t, uint32_t) {
            // Pure host bookkeeping proof; this deliberately makes no terminal-event claim.
            return r3::consumption::seal_ready(stamps[t.ticket_id % 2], t) ? Ledger::Proof::Proven : Ledger::Proof::Pending;
        };
        check(ledger.poll(prove) && ledger.outstanding() == 2, "younger completion cannot retire older parent");
        ++old.consumed_count;
        check(ledger.host_complete(a.ticket_id) && ledger.poll(prove) && ledger.outstanding() == 0, "both exact host receipts retire in order");
        check(!ledger.valid(a,0), "retired delayed ticket refused");
        StepTicket future = a; future.ticket_id += 2;
        check(!r3::consumption::seal_ready(old, future), "stale sealed ring slot cannot certify new parent");
        r3::consumption::arm(stamps, 2, future);
        check(old.ticket_id == future.ticket_id && old.published_count == 0 && old.consumed_count == 0, "ring reuse resets counters for new identity");
    }
    const StepTicket wide{7,1,{0,0,0},(uint64_t(1)<<40)+17};
    auto words = copy(wide); StepTicket decoded{};
    check(pass_ticket(words.data(),published_ticket_offset(1,8),&decoded) && decoded.ticket_id == wide.ticket_id, "full 64-bit ticket survives pass copy");
    std::printf("PASS delayed ticket contract (4 replay cycles; %u checks)\n",checks);
}

#include "native_prequeue_contract.h"
#include <cstdlib>
#include <cstdint>
#include <limits>

int main() {
    auto check = [](bool ok) { if (!ok) std::abort(); };
    using r3::native_prequeue::Claim;
    using r3::native_prequeue::Prepared;
    using r3::native_prequeue::prepared;
    check(prepared(false, 0) == Prepared::NotUsed);   // every claim refused: the stock path, no fault
    check(prepared(false, 1) == Prepared::On);        // some lane claimed: the refused lanes stay stock
    check(prepared(true, 0) == Prepared::Fault && prepared(true, 2) == Prepared::Fault);
    Claim off;
    check(!off.armed());
    check(!off.enqueue(1));
    check(!off.cancel(0));
    check(!off.release());
    check(!off.arm(1, 0, true, true));
    check(!off.arm(1, 12, false, true));
    check(!off.arm(1, 12, true, false));

    check(off.arm(1, 12, true, true));
    check(!off.arm(1, 12, true, true));
    check(off.matches(1, 12));
    check(!off.matches(0, 12) && !off.matches(1, 13));
    check(off.enqueue(1));
    check(off.enqueue(2));
    check(!off.enqueue(2) && !off.enqueue(1));
    check(!off.cancel(3));
    check(!off.release()); // the native Ctx table and resident generation are still borrowed

    check(off.cancel(1));
    check(off.limit() == 1);
    check(off.may_publish(1) && !off.may_publish(2));
    check(!off.enqueue(3));
    check(!off.resume()); // cancellation is not complete before GPU stream drain
    check(!off.release());
    off.stream_drained();
    check(off.resume());
    check(off.limit() == std::numeric_limits<uint32_t>::max());
    check(off.enqueue(3));
    check(off.cancel(2));
    check(!off.may_publish(3));
    check(!off.release());
    off.stream_drained();
    check(off.release());
    check(!off.matches(1, 12));
    check(!off.enqueue(4));
    check(off.arm(0, 13, true, true));
    check(off.matches(0, 13) && !off.matches(1, 12));
    check(off.enqueue(1)); // Sequence state resets only after prior drain and release.
    off.stream_drained();
    check(off.release());

    // The small-lane worker queues beyond the last published request and,
    // after park/drain, reuses those sequence numbers on the next burst.
    Claim parked;
    check(parked.arm(0, 1, true, true));
    for (uint32_t seq = 1; seq <= 7; ++seq) check(parked.enqueue(seq));
    check(parked.cancel(3));
    check(!parked.enqueue(8));
    check(!parked.resume()); // A reused sequence is forbidden until drained.
    parked.stream_drained();
    check(parked.resume());
    check(parked.enqueue(4)); // Previously queued but never published.
    check(!parked.enqueue(4));
    for (uint32_t seq = 5; seq <= 8; ++seq) check(parked.enqueue(seq));
    check(parked.cancel(6));
    parked.stream_drained();
    check(parked.resume());
    check(parked.enqueue(7)); // Repeat the same park/reopen transition.
    check(parked.cancel(7));
    parked.stream_drained();
    check(parked.release());

    // Live placement: a drained, idle claim retargets to a newer generation; every other state refuses.
    Claim live;
    check(!live.retarget(1, 2, true, true));                  // unarmed
    check(live.arm(0, 5, true, true));
    check(live.enqueue(1) && live.enqueue(2));
    check(!live.retarget(1, 6, true, true));                  // a queued wait is in flight
    live.stream_drained();
    check(!live.retarget(1, 5, true, true));                  // the epoch must advance
    check(!live.retarget(1, 4, true, true));
    check(!live.retarget(1, 6, false, true));                 // unstable generation
    check(!live.retarget(1, 6, true, false));                 // invalid bank
    check(live.matches(0, 5));                                // refusals leave the old generation
    check(live.retarget(1, 6, true, true));
    check(live.matches(1, 6) && !live.matches(0, 5));
    check(live.enqueue(1));                                   // the sequence restarts for the new generation
    check(!live.retarget(0, 7, true, true));                  // not drained again
    live.cancel(0);
    live.stream_drained();
    check(!live.retarget(0, 7, true, true));                  // cancelling: resume first
    check(live.resume());
    check(live.retarget(0, 7, true, true));
    check(live.matches(0, 7) && live.limit() == std::numeric_limits<uint32_t>::max());
    live.stream_drained();
    check(live.release());
    check(!live.retarget(1, 8, true, true));                  // released

    /* RSC56 step B, a release inside a burst: 4 queued, the limit set to 1, but the front of 2 was released before it
     * saw the limit and published. The claim is told of 2, or a later park cannot cancel at 2. */
    Claim ahead;
    check(ahead.arm(0, 1, true, true));
    for (uint32_t s = 1; s <= 4; ++s) check(ahead.enqueue(s));
    check(ahead.cancel(1));
    ahead.stream_drained();
    check(ahead.cancel(2) && !ahead.resume());   // told of 2: drain again before the limit opens
    ahead.stream_drained();
    check(ahead.resume());
    check(ahead.cancel(2));                      // a park at once, nothing queued since
    ahead.stream_drained();
    check(ahead.resume() && ahead.enqueue(3));

    /* A lane that queued nothing since a live move retargeted it is still parked at the ring's published sequence. */
    Claim moved;
    check(moved.arm(0, 1, true, true));
    for (uint32_t s = 1; s <= 100; ++s) check(moved.enqueue(s));
    check(moved.cancel(100));
    moved.stream_drained();
    check(moved.resume());                        // parked and reopened; the move then commits
    check(moved.retarget(1, 2, true, true));
    check(moved.cancel(100));                     // the park before anything was queued for the new generation
    check(!moved.may_publish(101));
    moved.stream_drained();
    check(moved.resume() && moved.enqueue(101));
    check(!moved.cancel(102));                    // something is queued again: the bound holds
}

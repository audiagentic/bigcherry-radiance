/* CONTRACT CHARACTERIZATION only; retained kernels do not call this header: no GPU CAS, races, visibility or device traps.
 * A rejected claim stops processing, modelling the trap decision. Copied-header
 * mutation names below are negative controls, not production feature switches. */
#include "mailbox_route_contract.h"
#include "mailbox_completion.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
using namespace r3::mailbox_route_contract;
static unsigned checks;
static void check(bool ok, const char* name) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", name); std::exit(1); }
}
struct SerialCAS {
    uint32_t cell = 0;
    bool stopped = false;
    bool claim(uint32_t helper) {
        if (stopped) return false;
        const uint32_t previous = cell;
        if (previous == 0) cell = mark_value(helper);
        const bool accepted = first_mark(previous);
        stopped = !accepted;
        return accepted;
    }
};
static bool validate(int32_t token, uint32_t slot, uint16_t weight, unsigned& lookups) {
    if (!route_in_bounds(token, slot, 2, 2)) return false;
    // Only reached after validation: no unsafe access even for a mutated guard.
    ++lookups;
    return weight_matches(weight, 0x3f80);
}
int main() {
    // Isolated obligations run before the serial fixture. The two encoding
    // mutants have distinct first failures; duplicate acceptance has its own.
    check(mark_value(0) != 0u, "characterization: helper tag is nonzero");
    check(mark_value(0) == 1u && mark_value(1) == 2u,
          "characterization: helper tag equals index plus one");
    check(!first_mark(1u), "characterization: nonzero mark rejects duplicate");
    // accept-duplicate: both arrival orders, same and different helper.
    for (uint32_t a = 0; a < 2; ++a) for (uint32_t b = 0; b < 2; ++b) {
        SerialCAS cas;
        check(cas.claim(a), "first claim");
        check(!cas.claim(b), "duplicate refused");
        check(cas.cell == a + 1 && cas.stopped, "first tag retained; stop on rejection");
        check(!cas.claim(1-a) && cas.cell == a+1, "no processing after trap decision");
    }
    // wrong-helper-zero / wrong-helper-plus-two.
    SerialCAS slots[3];
    check(slots[0].claim(0) && slots[1].claim(1), "distinct claims");
    check(slots[0].cell == 1 && slots[1].cell == 2 && slots[2].cell == 0, "helper encoding");
    // remove-negative / widen-token / widen-slot.
    unsigned lookups = 0;
    check(!validate(-1, 0, 0x3f80, lookups) && lookups == 0, "characterization fixture: negative rejected before lookup");
    check(!validate(2, 0, 0x3f80, lookups) && lookups == 0, "characterization fixture: token upper bound");
    check(!validate(0, 2, 0x3f80, lookups) && lookups == 0, "characterization fixture: slot upper bound");
    check(route_in_bounds(0,0,2,2) && route_in_bounds(1,1,2,2), "valid endpoints");
    check(!route_in_bounds(0,0,0,2) && !route_in_bounds(0,0,2,0), "empty geometry");
    // ignore-weight.
    check(validate(1, 1, 0x3f80, lookups), "matching BF16 bits");
    check(!validate(1, 1, 0x3f81, lookups), "characterization: one-bit weight mismatch");
    // ignore-shadow-missing.
    check(Slot{1,-1}.shadow_missing(), "characterization: marked route lacks shadow reference");
    check(!Slot{1,0}.shadow_missing() && !Slot{0,-1}.shadow_missing() &&
          !Slot{0,0}.shadow_missing(), "shadow controls");
    // accept-negative-local. Absence is characterized, not a completeness failure.
    check(!Slot{0,-1}.use_local(), "missing normal source contributes nothing");
    // ignore-remote: marked remote wins even if a local inverse exists.
    check(!Slot{1,0}.use_local(), "remote dominates local");
    // Fixture-only negative control; cannot kill a production launch-order swap.
    const char* mutation = std::getenv("F3_MUTATE");
    check(!mutation || std::strcmp(mutation,"select-before-mark") == 0, "known fixture control");
    Slot ordered{0,0};
    check(ordered.use_local(), "selection before mark sees local");
    const bool early = ordered.use_local();
    ordered.remote = mark_value(0);
    const bool selected = mutation ? early : ordered.use_local();
    check(!selected, "ordered mark suppresses local selection");
    // stale-sequence / stale-epoch / stale-slot: existing identity header
    // guard is evaluated in this fixture before attempting a serial claim.
    StepTicket ticket{};
    ticket.ticket_id = 9; ticket.placement_epoch = 7; ticket.generation_slot = 1;
    r3::moe_shm::Request request{};
    request.sequence = 3; request.placement_epoch = 7; request.generation_slot = 1;
    check(r3::mailbox_completion::matches_request(ticket,3,request), "matching immutable ticket");
    for (unsigned field = 0; field < 3; ++field) {
        auto stale = request;
        if (field == 0) ++stale.sequence;
        if (field == 1) ++stale.placement_epoch;
        if (field == 2) stale.generation_slot = 0;
        SerialCAS cas;
        const bool identity = r3::mailbox_completion::matches_request(ticket,3,stale);
        if (identity) cas.claim(0);
        check(!identity && cas.cell == 0, "stale identity rejected before claim");
    }
    // A valid nonempty shortened route list is accepted: no independent expected
    // route set exists here or in production. This is NOT missing-route rejection.
    SerialCAS remaining;
    check(route_in_bounds(0,0,2,2) && weight_matches(0x3f80,0x3f80) &&
          remaining.claim(0), "omitted expected route remains undetectable");
    std::printf("f3 route contract characterization: %u checks passed\n", checks);
}

/* overlap: VRAM and host each hold an entry once, except for an overlap at the end of VRAM that is next to leave.
 *
 * The overlap is the entries at the front of the VRAM eviction list that already have their host copy, so they leave
 * VRAM at once. It is kept at no less than the scheduler's reserve, the room admissions are promised. Copies are taken
 * from the front onwards whenever the host has a free slot; with none, and the front short, the host-only entries give
 * up room until the rest of the host is its capacity less the overlap.
 *
 * That rest is the permanent part. While it has room an entry leaving VRAM stays. When it is full the entry replaces
 * the one that left VRAM longest ago only if more requests have come back to it; on a tie the older one stays. A
 * conversation leaves its end first, so one that does not fit gives up its end and keeps its start. */
#include "cache_method.h"

#include <algorithm>

namespace bc::kv_cache {
namespace {

class Overlap : public CacheMethod {
public:
    std::string_view name() const override { return "overlap"; }
    bool exclusive() const override { return true; }
    int64_t overlap_target(int64_t reserve_entries) const override { return reserve_entries; }

    void plan_writeback(const WritebackRequest& q, WritebackPlan& plan) override {
        Candidate c;
        if (q.host_free_slots > 0) {
            for (int64_t n = std::min(q.batch_limit, q.host_free_slots); n > 0 && q.waiting->next(&c); --n)
                plan.copy.push_back(c.id);
            return;
        }
        const int64_t target = std::min(q.host_capacity, overlap_target(q.reserve_entries));
        if (q.victim_limit > 0 && q.host_only && q.clean_front < target &&
            q.host_only_entries > q.host_capacity - target && q.host_only->next(&c))
            plan.victims.push_back(c.id);
    }

    /* Clean entries leave in order. At the first without a copy a request that may not lose anything stops: the
     * engine lands copies for it (the bounded flush) and asks again. One that may, takes it. */
    void plan_reclaim(const ReclaimRequest& q, ReclaimPlan& plan) override {
        Candidate c;
        for (int64_t taken = 0; taken < q.entries_needed && q.resident->next(&c); ++taken) {
            if (c.clean) plan.take.push_back({c.id, ReclaimAction::Demote});
            else if (q.may_evict) plan.take.push_back({c.id, ReclaimAction::Evict});
            else break;
        }
    }

    bool admits(const EntryValue& incoming, const EntryValue& incumbent) const override {
        return incoming.reuse > incumbent.reuse;
    }
};


/* Same window and reclaim mechanics. The tier already excluded the arriving
 * row and the most recent live return from its offer. A one-off arriving at a
 * full tier may therefore displace an older return. */
class Conversation final : public Overlap {
public:
    std::string_view name() const override { return "conversation"; }
    bool ranks_conversations() const override { return true; }
    bool admits(const EntryValue&, const EntryValue&) const override { return true; }
};
}  // namespace

std::unique_ptr<CacheMethod> make_overlap() { return std::make_unique<Overlap>(); }

std::unique_ptr<CacheMethod> make_conversation() { return std::make_unique<Conversation>(); }

}  // namespace bc::kv_cache

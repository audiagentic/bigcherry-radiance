/* copy-all: every published entry is copied to the host at once and keeps that copy while it is also in VRAM.
 *
 * With no slot free, a copy is worth making room for only if some host-only entry is worth less than it: the most
 * valuable refused copies are matched with the least valuable host-only entries. One that finds none is not taken,
 * since room for it would cost more than it saves: it would drop a conversation's start to keep its end, or a newer
 * conversation to keep an older one. */
#include "cache_method.h"

#include <algorithm>

namespace bc::kv_cache {
namespace {

class CopyAll final : public CacheMethod {
public:
    std::string_view name() const override { return "copy-all"; }

    void plan_writeback(const WritebackRequest& q, WritebackPlan& plan) override {
        if (q.batch_limit > 0) copies(q, plan);
        if (q.victim_limit > 0) victims(q, plan);
    }

    /* A clean entry leaves VRAM at no cost; an unclean one goes only where the request may lose it. */
    void plan_reclaim(const ReclaimRequest& q, ReclaimPlan& plan) override {
        Candidate c;
        for (int64_t taken = 0; taken < q.entries_needed && q.resident->next(&c);) {
            if (c.clean) plan.take.push_back({c.id, ReclaimAction::Demote});
            else if (q.may_evict) plan.take.push_back({c.id, ReclaimAction::Evict});
            else continue;
            ++taken;
        }
    }

private:
    void copies(const WritebackRequest& q, WritebackPlan& plan) {
        refused_.clear();
        Candidate c;
        for (int64_t seen = 0; seen < q.batch_limit && q.waiting->next(&c); ++seen) {
            if ((int64_t)plan.copy.size() < q.host_free_slots) plan.copy.push_back(c.id);
            else refused_.push_back(c);
        }
        if (refused_.empty()) return;
        std::sort(refused_.begin(), refused_.end(),
                  [](const Candidate& a, const Candidate& b) { return worth_less(b.value, a.value); });
        Candidate victim;
        bool have = q.host_only->next(&victim);
        for (const Candidate& r : refused_) {
            if (have && worth_less(victim.value, r.value)) {
                plan.retry.push_back(r.id);
                have = q.host_only->next(&victim);
            } else {
                plan.hold.push_back(r.id);
            }
        }
    }

    /* One entry for each copy refused, and only one worth less than the copy it makes room for. The wanting list runs
     * most valuable first and the victims least valuable first, so the first pair that fails ends the plan. */
    void victims(const WritebackRequest& q, WritebackPlan& plan) {
        const int64_t want = std::min<int64_t>((int64_t)q.wanting_room->size(), q.victim_limit);
        Candidate victim;
        for (int64_t k = 0; k < want && q.host_only->next(&victim); ++k) {
            if (!worth_less(victim.value, (*q.wanting_room)[(size_t)k])) break;
            plan.victims.push_back(victim.id);
        }
    }

    std::vector<Candidate> refused_;
};

}  // namespace

std::unique_ptr<CacheMethod> make_copy_all() { return std::make_unique<CopyAll>(); }

}  // namespace bc::kv_cache

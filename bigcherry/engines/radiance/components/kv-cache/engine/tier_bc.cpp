/* BigCherry kv-cache component: the IdleTiers members our patch adds (rad0082), defined outside upstream's
 * core/mem/kvtier.cpp, and declared in tier_members.inc (RUM74). */
#include "mem/kvtier.h"

#include "rad_internal.h"

#include <algorithm>
#include <utility>
#include <cstdio>
#include <unordered_map>

namespace rad {

// At bring-up, before the tier is shared. Scheduler changes of reserve use the same policy.
void IdleTiers::configure_window(const bc::kv_cache::Window& window, int64_t paged, int64_t reserve) {
    const int64_t cap = host_capacity();
    if (method().name() == "overlap") {
        method_ = bc::kv_cache::make_overlap(window, cap, paged, cfg_.entry_bytes);
        window_.entries = method_->overlap_target(reserve);
        window_.bytes = window_.entries * cfg_.entry_bytes;
        if (cap && window_.entries == cap)
            RAD_WARN("kv tiers: overlap consumes all host slots, leaving no permanent history");
    }
    RAD_INFO("kv tiers: method=%s%s overlap_entries=%lld overlap_bytes=%lld reclaim_waits=0 reclaim_wait_ms=0",
             std::string(method().name()).c_str(), window.unit == bc::kv_cache::Window::All ? " (overlap-size all)" : "",
             (long long)window_.entries, (long long)window_.bytes);
}


/* Publication order, each record once a request and no more of them than the batch. What the
 * cursor takes off the queue is given back when it goes, in order, unless the tier committed it (a
 * copy started or given up), so a method that decides nothing, or throws, loses nothing. A key can
 * stand in the queue twice (forgotten and published again while it waited): it is one candidate,
 * and is given back at its later place. */
struct IdleTiers::WaitingWalk final : bc::kv_cache::Candidates {
    WaitingWalk(IdleTiers& tiers, int64_t batch) : t(tiers), limit(batch) {}
    IdleTiers& t;
    const int64_t limit;
    std::vector<std::pair<BlockHash, bc::kv_cache::EntryValue>> yielded;
    std::vector<char> committed;                    /* per candidate */
    std::vector<uint32_t> places;                   /* the candidate at each place taken */
    std::unordered_map<BlockHash, uint32_t, BlockHashHash> ids;
    bool next(bc::kv_cache::Candidate* out) override {
        while (!t.wb_q_.empty()) {
            const BlockHash key = t.wb_q_.front();
            auto it = t.recs_.find(key);
            if (it == t.recs_.end() || !t.wants_copy(it->second)) {
                if (it != t.recs_.end()) it->second.queued = false;
                t.wb_q_.pop_front();
                continue;
            }
            const auto known = ids.find(key);
            const bool again = known != ids.end();
            if (!again && (int64_t)yielded.size() >= limit) return false;
            /* Noted before it leaves the queue: whatever fails here leaves it there. */
            places.reserve(places.size() + 1);
            if (!again) {
                yielded.reserve(yielded.size() + 1);
                committed.reserve(committed.size() + 1);
                const uint32_t id = (uint32_t)yielded.size();
                ids.emplace(key, id);
                yielded.push_back({ key, { it->second.used_ns, it->second.depth } });
                committed.push_back(0);
                places.push_back(id);
            } else {
                places.push_back(known->second);
            }
            it->second.queued = false;
            t.wb_q_.pop_front();
            if (again) continue;
            *out = { places.back(), yielded.back().second, false };
            return true;
        }
        return false;
    }
    /* Back to the front, so the oldest is still asked about first. Failing here (no memory) ends
     * the process: the queue is never left half taken. */
    ~WaitingWalk() {
        for (size_t i = places.size(); i-- > 0;) {
            const uint32_t id = places[i];
            if (committed[id]) continue;
            auto it = t.recs_.find(yielded[id].first);
            if (it == t.recs_.end() || it->second.queued) continue;
            t.wb_q_.push_front(yielded[id].first);
            it->second.queued = true;
        }
    }
};

struct IdleTiers::HostWalk final : bc::kv_cache::Candidates {
    explicit HostWalk(IdleTiers& tiers) : t(tiers), at(tiers.host_lru_.begin()) {}
    IdleTiers& t;
    HostLru::iterator at;
    bool saw_pinned = false;                        /* a pinned record was passed over */
    std::vector<BlockHash> yielded;
    std::vector<bc::kv_cache::EntryValue> values;
    /* The host list, least valuable first (LruOrder). It holds host-only records with no job out. */
    bool next(bc::kv_cache::Candidate* out) override {
        while (at != t.host_lru_.end()) {
            const auto rec = t.recs_.find(at->second);
            if (rec == t.recs_.end()) { at = t.host_lru_.erase(at); continue; }
            /* A slot a save is writing out is no victim: its room would not come back yet. */
            if (t.arena_.is_pinned(rec->second.host_slot)) { saw_pinned = true; ++at; continue; }
            *out = { (uint32_t)yielded.size(), { at->first.used_ns, at->first.depth }, true };
            yielded.push_back(at->second);
            values.push_back(out->value);
            ++at;
            return true;
        }
        return false;
    }
};

size_t IdleTiers::place_copies(std::vector<TierJob>& jobs, std::vector<TierJob>* out) {
    /* Host slots for the whole batch as runs, so each run crosses the link as one copy. A copy
     * past where the arena ran out waits. All memory is had before the first slot is taken. */
    const int64_t want = (int64_t)jobs.size();
    std::vector<int32_t> slots;
    slots.reserve((size_t)want);
    out->reserve(out->size() + jobs.size());
    while ((int64_t)slots.size() < want) {
        int32_t got = 0;
        const int32_t s = arena_.alloc_run((int32_t)(want - (int64_t)slots.size()), &got);
        if (s < 0) break;
        for (int32_t k = 0; k < got; ++k) slots.push_back(s + k);
    }
    for (size_t i = 0; i < slots.size(); ++i) {
        jobs[i].host_slot = slots[i];
        Rec& r = recs_.find(jobs[i].key)->second;
        unlist(r);
        r.pending = true;
        out->push_back(std::move(jobs[i]));
    }
    return slots.size();
}

bool IdleTiers::front_waiting(const BlockHash& key, bc::kv_cache::EntryValue* value) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end() || !wants_copy(it->second)) return false;
    if (value) *value = { it->second.used_ns, it->second.depth };
    return true;
}

void IdleTiers::start_copies(const std::vector<BlockHash>& keys, std::vector<TierJob>* out) {
    std::lock_guard lk(mu_);
    std::vector<TierJob> jobs;
    jobs.reserve(keys.size());
    for (const BlockHash& key : keys) {
        TierJob j;
        j.kind = TierJob::Kind::WriteBack;
        j.key = key;
        j.bytes = cfg_.entry_bytes;
        j.blocks = recs_.at(key).blocks;
        jobs.push_back(std::move(j));
    }
    (void)place_copies(jobs, out);
}

bool IdleTiers::release_replica(const BlockHash& key) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    Rec& r = it->second;
    /* Not while a copy is out: the slot is the job's until every rank reports. */
    if (r.doomed || r.pending || r.tier != KVTier::Device || r.host_slot < 0) return false;
    free_host(r);
    return true;
}

bool IdleTiers::has_copy(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    const auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    const Rec& r = it->second;
    return !r.doomed && r.tier == KVTier::Device && (r.host_slot >= 0 || r.pending);
}

int64_t IdleTiers::free_slots() const {
    std::lock_guard lk(mu_);
    return host_on() ? arena_.capacity() - arena_.used_slots() : 0;
}

int64_t IdleTiers::host_capacity() const {
    std::lock_guard lk(mu_);
    return host_on() ? arena_.capacity() : 0;
}

int64_t IdleTiers::host_only_entries() const {
    std::lock_guard lk(mu_);
    return (int64_t)host_lru_.size();
}

bool IdleTiers::host_only(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    const auto it = recs_.find(key);
    return it != recs_.end() && it->second.listed;
}

bool IdleTiers::copy_out(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it != recs_.end() && it->second.pending && it->second.tier == KVTier::Device;
}

/* The owned cache units call these policies. origins.toml tracks the upstream equivalents. */

void IdleTiers::bc_plan_writeback(int64_t max_entries, std::vector<TierJob>* out) {
    if (!host_on() || max_entries <= 0) return;
    std::lock_guard lk(mu_);
    WaitingWalk waiting(*this, max_entries);
    const bool had_room = !bc_room_.empty();
    HostWalk host(*this);
    bc::kv_cache::WritebackRequest q;
    q.batch_limit = max_entries;
    q.host_free_slots = arena_.capacity() - arena_.used_slots();
    q.waiting = &waiting;
    q.host_only = &host;
    plan_.clear();
    method_->plan_writeback(q, plan_);

    /* What became of each candidate. A decision for one the cursor did not yield, or a second one
     * for the same candidate, is ignored; a candidate left undecided waits its turn again. */
    const size_t n = waiting.yielded.size();
    std::vector<char> decided(n, 0);
    std::vector<uint32_t> job_of;
    std::vector<TierJob> jobs;
    job_of.reserve(n);
    jobs.reserve(n);
    for (uint32_t id : plan_.copy) {
        if (id >= n || decided[id]) continue;
        decided[id] = 1;
        const BlockHash& key = waiting.yielded[id].first;
        TierJob j;
        j.kind = TierJob::Kind::WriteBack;
        j.key = key;
        j.bytes = cfg_.entry_bytes;
        j.blocks = recs_.at(key).blocks;
        jobs.push_back(std::move(j));
        job_of.push_back(id);
    }
    bc_room_.reserve(bc_room_.size() + n);
    const size_t placed = place_copies(jobs, out);
    for (size_t i = 0; i < placed; ++i) waiting.committed[job_of[i]] = 1;
    /* A retry asks for a host victim, so it counts only where the arena has no slot left: with
     * one free the candidate just waits. */
    const bool full = arena_.used_slots() >= arena_.capacity();
    for (uint32_t id : plan_.retry)
        if (id < n && !decided[id]) {
            decided[id] = 1;
            if (full) bc_room_.push_back(waiting.yielded[id].second);
        }
    int64_t held = 0;
    const LruOrder less;
    for (uint32_t id : plan_.hold)
        if (id < n && !decided[id]) {
            decided[id] = 1;
            /* Colder host entries exist, but a save pins them: this one waits instead of being given up on. */
            const bc::kv_cache::EntryValue& v = waiting.yielded[id].second;
            if (host.saw_pinned && !method_->exclusive() && !host_lru_.empty() &&
                less(host_lru_.begin()->first, LruKey{ v.used_ns, v.depth }))
                continue;
            waiting.committed[id] = 1;
            ++held;
        }
    /* Room kept across plans (a save pins the victims) is most valuable first again, and no longer than the host list. */
    if (had_room && bc_room_.size() > 1 && !method_->exclusive())
        std::sort(bc_room_.begin(), bc_room_.end(),
                  [](const bc::kv_cache::EntryValue& x, const bc::kv_cache::EntryValue& y) {
                      return bc::kv_cache::worth_less(y, x);
                  });
    if (had_room && bc_room_.size() > host_lru_.size()) bc_room_.resize(host_lru_.size());
    /* Pause write-back polling only once nothing more can make room: room is already queued for plan(), no
     * unpinned host entry is left to drop, or nothing waits (a candidate left undecided waits again). */
    bool waits_again = false;
    for (size_t i = 0; i < n; ++i) waits_again = waits_again || !waiting.committed[i];
    if (n > 0 && q.host_free_slots == 0 &&
        (!bc_room_.empty() || host_lru_.empty() || (wb_q_.empty() && !waits_again) || host.saw_pinned))
        wb_stuck_ = true;
    if (held == 0) return;
    stats_.held_back += held;
    const uint64_t now = rad_mono_ns();
    if (held_back_warned_ns_ == 0 || now - held_back_warned_ns_ >= 60ull * 1000000000ull) {
        held_back_warned_ns_ = now;
        RAD_WARN("kv tiers: %lld entries (%lld tokens of context) got no host copy: the host "
                 "tier (--prefix-cache-mib, %s, %lld tokens) is full and the cache method (%s) "
                 "gave up nothing in it for them. They stay in VRAM only and are prefilled again "
                 "once VRAM gives them up, which it does for a request that needs the room, or "
                 "where a few of them keep the expert loan from most of the pool; a larger "
                 "--prefix-cache-mib holds more. Counted in /sessions moved.held_back",
                 (long long)held, (long long)(held * cfg_.block_tokens),
                 humanb(arena_.cap_bytes()).c_str(),
                 (long long)(arena_.capacity() * cfg_.block_tokens),
                 std::string(method_->name()).c_str());
    }
}

void IdleTiers::bc_plan(int budget, std::vector<TierJob>* out) {
    if (!host_on() || budget <= 0) return;
    std::lock_guard lk(mu_);
    /* Not one drop per refusal until the arena has room: a queued drop frees its slot only when
     * the engine reports it. */
    /* Room is made only for copies that were retried: no more victims than those, each worth
     * strictly less than the one it makes room for. */
    const int64_t limit = std::min<int64_t>(budget, (int64_t)bc_room_.size());
    if (limit == 0) return;
    HostWalk host(*this);
    bc::kv_cache::WritebackRequest q;
    q.victim_limit = limit;
    q.host_free_slots = arena_.capacity() - arena_.used_slots();
    q.host_only = &host;
    q.wanting_room = &bc_room_;
    plan_.clear();
    method_->plan_writeback(q, plan_);
    out->reserve(out->size() + (size_t)limit);
    int64_t dropped = 0;
    for (uint32_t id : plan_.victims) {
        if (dropped >= limit) break;
        if (id >= host.yielded.size() || !bc::kv_cache::worth_less(host.values[id], bc_room_[(size_t)dropped]))
            continue;
        auto ri = recs_.find(host.yielded[id]);
        /* Still host-only with no job out, which also rejects a second decision for it. */
        if (ri == recs_.end() || !ri->second.listed) continue;
        Rec& r = ri->second;
        TierJob j;
        j.kind = TierJob::Kind::DropHost;
        j.key = ri->first;
        j.host_slot = r.host_slot;
        j.bytes = cfg_.entry_bytes;
        unlist(r);
        r.pending = true;
        out->push_back(std::move(j));
        ++dropped;
    }
    /* Colder host entries a save pins are not victims yet: keep the copies still wanting room for the next plan. */
    if (dropped < limit && host.saw_pinned) {
        bc_room_.erase(bc_room_.begin(), bc_room_.begin() + dropped);
    } else {
        bc_room_.clear();
    }
}

#ifdef BC_KV_RANKED_CUTS
void IdleTiers::disown(const std::vector<BlockHash>& chain, size_t from) {
    for (size_t i = from; i < chain.size(); ++i) {
        const auto r = recs_.find(chain[i]);
        if (r != recs_.end() && r->second.owners > 0) --r->second.owners;
    }
}

bool IdleTiers::unrowed(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    const auto it = recs_.find(key);
    return it != recs_.end() && it->second.owners == 0;
}

bool IdleTiers::ranked_victim(const BlockHash* arriving, const std::function<Tail(const BlockHash&)>& of,
                              BlockHash* out) {
    std::lock_guard lk(mu_);
    int64_t arriving_at = -1;
    if (arriving) {
        const auto r = recs_.find(*arriving);
        if (r != recs_.end()) arriving_at = r->second.depth;
    }
    /* Rows that can give nothing now leave the candidates for this decision and go back after it. */
    std::vector<uint64_t> passed;
    bool found = false;
    while (!found) {
        const auto cut = order_.victim(admissions_, (uint64_t)arena_.capacity());
        if (!cut) break;
        Session& s = sessions_.at(cut->id);
        /* Blocks that have gone are cut off the row, as the dead pass would. */
        while (!s.chain.empty() && of(s.chain.back()) == Tail::Gone) {
            disown(s.chain, s.chain.size() - 1);
            s.chain.pop_back();
            s.n_tokens = std::min(s.n_tokens, (int64_t)s.chain.size() * cfg_.block_tokens);
        }
        if (s.chain.empty()) { drop_session(cut->id); continue; }
        const bool own = arriving_at >= 0 && arriving_at < (int64_t)s.chain.size() &&
                         s.chain[(size_t)arriving_at] == *arriving;
        const auto r = recs_.find(s.chain.back());
        if (!own && r != recs_.end() && r->second.listed && !arena_.is_pinned(r->second.host_slot) &&
            of(s.chain.back()) == Tail::Removable) {
            *out = s.chain.back();
            found = true;
            break;
        }
        passed.push_back(cut->id);
        order_.update({ cut->id, s.last_used_ns, s.admitted_at_use, s.returned }, std::nullopt);
    }
    for (uint64_t id : passed) rank(id, sessions_.at(id));
    return found;
}
#endif

}  // namespace rad

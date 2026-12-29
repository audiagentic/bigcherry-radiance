/* BigCherry kv-cache component: the PrefixCache members our patches add (rad0082, rad0083), defined outside
 * upstream's core/mem/prefix.cpp, and declared in prefix_members.inc (RUM74). */
#include "mem/prefix.h"

#include "mem/kvtier.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace rad {

/* The resident list from the end that leaves VRAM first: one pass over it as it was on entry. An
 * entry a live sequence also holds is in use: it moves to the back, stamped, so the list stays in
 * clock order and the next call does not walk the same shared run. */
struct PrefixCache::ResidentWalk final : bc::kv_cache::Candidates {
    PrefixCache& c;
    const std::unordered_set<BlockHash, BlockHashHash>* spare;
    bool demotes;           /* whether a landed host copy lets this request demote */
    bool refused_only;      /* only entries the full host tier refused: no copy is coming for them */
    const uint64_t now = rad_mono_ns();
    std::list<BlockHash>::iterator at;
    int64_t seen;
    std::vector<BlockHash> yielded;
    std::vector<char> clean;
    ResidentWalk(PrefixCache& cache, const std::unordered_set<BlockHash, BlockHashHash>* keep, bool can_demote,
                 bool only_refused = false)
        : c(cache), spare(keep), demotes(can_demote), refused_only(only_refused), at(cache.lru_.begin()), seen((int64_t)cache.lru_.size()) {}
    bool next(bc::kv_cache::Candidate* out) override {
        while (at != c.lru_.end() && seen > 0) {
            --seen;
            const BlockHash h = *at;
            auto m = c.map_.find(h);
            if (m == c.map_.end()) {                       /* not reached: removal takes the place with it */
                if (c.cursor_ == at) ++c.cursor_;
                at = c.lru_.erase(at);
                continue;
            }
            Entry& e = m->second;
            if (spare && spare->count(h)) { ++at; continue; }
            if (c.shared_with_live(e)) {
                auto after = std::next(at);
                c.lru_to_back(e);
                e.used_ns = now;
                at = after;
                continue;
            }
            if (refused_only && !c.tiers_->no_copy_coming(h)) { ++at; continue; }
            ++at;
            *out = { (uint32_t)yielded.size(), { e.used_ns, e.depth }, demotes && c.tiers_->droppable(h) };
            yielded.push_back(h);
            clean.push_back(out->clean);
            return true;
        }
        return false;
    }
};

/* Entries whose host copy has landed since the last pass, and those waiting for a sequence to
 * free their blocks. Held entries and blocks a running sequence also holds wait: dropping would
 * free nothing, and the next lookup would restore a second copy beside the one still in VRAM. */
struct PrefixCache::CleanWalk final : bc::kv_cache::Candidates {
    PrefixCache& c;
    size_t at = 0;
    std::vector<BlockHash> yielded;
    std::vector<char> clean;
    explicit CleanWalk(PrefixCache& cache) : c(cache) {}
    bool next(bc::kv_cache::Candidate* out) override {
        while (at < c.drop_scratch_.size()) {
            const BlockHash h = c.drop_scratch_[at++];
            auto it = c.map_.find(h);
            if (it == c.map_.end()) continue;
            Entry& e = it->second;
            if (!e.in_lru || !c.tiers_->droppable(h)) continue;
            if (c.held_.count(h) > 0 || c.shared_with_live(e)) {
                if (!e.drop_wait) { e.drop_wait = true; c.drop_wait_.push_back(h); }
                continue;
            }
            *out = { (uint32_t)yielded.size(), { e.used_ns, e.depth }, true };
            yielded.push_back(h);
            clean.push_back(1);
            return true;
        }
        return false;
    }
};

/* Resident entries above a group's mark that nothing holds and no host copy is coming for. */
struct PrefixCache::StragglerWalk final : bc::kv_cache::Candidates {
    PrefixCache& c;
    std::list<BlockHash>::iterator at;
    std::vector<BlockHash> yielded;
    std::vector<char> clean;
    explicit StragglerWalk(PrefixCache& cache) : c(cache), at(cache.lru_.begin()) {}
    bool next(bc::kv_cache::Candidate* out) override {
        while (at != c.lru_.end()) {
            const BlockHash h = *at++;
            auto m = c.map_.find(h);
            if (m == c.map_.end()) continue;
            Entry& e = m->second;
            bool above = false;
            for (size_t k = 0; k < c.entry_groups_.size() && k < e.blocks.size(); ++k)
                above = above || e.blocks[k] >= c.strag_mark_[k];
            if (!above || c.held_.count(h) > 0 || c.shared_with_live(e) || !c.tiers_->no_copy_coming(h))
                continue;
            *out = { (uint32_t)yielded.size(), { e.used_ns, e.depth }, false };
            yielded.push_back(h);
            clean.push_back(0);
            return true;
        }
        return false;
    }
};

void PrefixCache::lru_push(const BlockHash& k, Entry& e) const {
    lru_.push_back(k);
    e.lru = std::prev(lru_.end());
    e.in_lru = true;
    e.lru_seq = ++lru_seq_;
    host_unindex(e);
    if (cursor_ == lru_.end()) cursor_ = e.lru;
    surplus_join(k, e);
}

void PrefixCache::surplus_join(const BlockHash& k, Entry& e) const {
    surplus_leave(e);
    if (!tiers_ || !tiers_->exclusive() || !tiers_->has_copy(k)) return;
    surplus_.push_back(k);
    e.surplus = std::prev(surplus_.end());
    e.in_surplus = true;
}

void PrefixCache::surplus_leave(Entry& e) const {
    if (!e.in_surplus) return;
    surplus_.erase(e.surplus);
    e.in_surplus = false;
}

void PrefixCache::lru_leave_front(Entry& e) const {
    if (e.unlisted) return;
    surplus_leave(e);
    if (e.in_front) {
        e.in_front = false;
        --clean_front_;
    } else if (cursor_ == e.lru) {
        ++cursor_;
    }
}

void PrefixCache::lru_remove(Entry& e) const {
    if (e.unlisted) {
        e.unlisted = false;
        --unlisted_;
        e.in_lru = false;
        return;
    }
    lru_leave_front(e);
    lru_.erase(e.lru);
    e.in_lru = false;
}

void PrefixCache::lru_to_back(Entry& e) const {
    if (e.unlisted) return;   /* a follower's hit: it stays off the list until its publisher ends */
    lru_leave_front(e);
    lru_.splice(lru_.end(), lru_, e.lru);
    e.lru_seq = ++lru_seq_;
    if (cursor_ == lru_.end()) cursor_ = e.lru;
    surplus_join(*e.lru, e);
}

int64_t PrefixCache::settle() {
    int64_t n = 0;
    for (size_t i = 0; i < orphans_.size(); ++i) {
        const auto [key, gen] = orphans_[i];
        auto it = map_.find(key);
        if (it == map_.end() || it->second.gen != gen) continue;
        Entry& e = it->second;
        prepare_removal(key);                           /* nothing past here runs out of memory */
        /* No release_block for the dropped entry itself: its recorded ids name blocks the pool has reassigned. */
        if (e.in_lru) lru_remove(e);
        int64_t ck = 0;
        const int64_t gone = remove_subtree(key, nullptr, &ck);
        stats_.ckpt_dead += ck;
        stats_.evictions += gone;
        ++stats_.drop[kDropHost][kDropPressure];
        stats_.subtree += gone - 1;
        n += gone;
        /* A snapshot under the key stays until it is free to retire (remove_subtree); sweep_dead walks the rest. */
        dead_pending_ = true;
    }
    orphans_.clear();
    return n;
}

/* The entry joins the index: tree fields, the map, the eviction list and, where its parent is indexed, the tree.
 * `counted_tokens` is how far this request was counted before. */
PrefixCache::Entry& PrefixCache::bc_new_entry(const std::vector<BlockHash>& hs, int64_t b, Entry e,
                                              int64_t counted_tokens) {
    const BlockHash& h = hs[(size_t)b];
    e.depth = b;
    e.gen = ++gen_;
    const auto ghost = ghost_.find(h);
    if (ghost != ghost_.end()) {
        /* A removed key that is back was asked for again, unless this request is the one that had it. */
        const bool again = (b + 1) * block_size_ > counted_tokens;
        set_reuse(e, aged(ghost->second.reuse, ghost->second.epoch) + (again ? 1u : 0u));
        ghost_.erase(ghost);
    }
    if (orphans_.capacity() - orphans_.size() <= map_.size())
        orphans_.reserve(orphans_.size() + 2 * map_.size() + 16);
    Entry& in = map_.emplace(h, std::move(e)).first->second;
    lru_push(h, in);
    if (b > 0) link(h, in, hs[(size_t)b - 1]);
    return in;
}

void PrefixCache::link(const BlockHash& h, Entry& e, const BlockHash& parent) {
    auto p = map_.find(parent);
    if (p == map_.end() || e.parent.valid()) return;
    if (p->second.n_children < 255) ++p->second.n_children;
    e.parent = parent;
    e.prev_sibling = BlockHash{};
    e.next_sibling = p->second.first_child;
    if (e.next_sibling.valid()) map_.find(e.next_sibling)->second.prev_sibling = h;
    p->second.first_child = h;
    host_move(p->second, false);
}

void PrefixCache::unlink(const BlockHash& h, Entry& e) {
    if (!e.parent.valid()) return;
    if (e.prev_sibling.valid()) {
        auto ps = map_.find(e.prev_sibling);
        if (ps != map_.end()) ps->second.next_sibling = e.next_sibling;
    } else {
        auto p = map_.find(e.parent);
        if (p != map_.end() && p->second.first_child == h) p->second.first_child = e.next_sibling;
    }
    if (e.next_sibling.valid()) {
        auto ns = map_.find(e.next_sibling);
        if (ns != map_.end()) ns->second.prev_sibling = e.prev_sibling;
    }
    const auto up = map_.find(e.parent);
    if (up != map_.end() && !up->second.first_child.valid()) host_move(up->second, true);
    e.parent = e.prev_sibling = e.next_sibling = BlockHash{};
}

void PrefixCache::set_tiers(IdleTiers* t) {
    tiers_ = t;
    if (!t) return;
    t->set_source_sink([this](const BlockHash& k) { release_source(k); });
    if (!t->exclusive()) return;
    /* Room for the removed keys' counts is taken now, not at the first removal. */
    const size_t cap = (size_t)std::max<int64_t>(1, t->host_capacity());
    ghost_ring_.assign(cap, BlockHash{});
    ghost_.clear();
    ghost_.reserve(cap);
    ghost_at_ = 0;
}

void PrefixCache::host_index(const BlockHash& k, Entry& e) {
    if (e.host_left) return;
    e.host_used_ns = e.used_ns;
    e.host_left = ++left_seq_;
    const auto key = host_rank(e);
    (e.first_child.valid() ? host_inner_ : host_leaves_).emplace(key, k);
    if (std::get<0>(key)) expirations_.emplace(std::pair{e.returned_until, e.host_left}, k);
}

void PrefixCache::host_unindex(Entry& e) const {
    if (!e.host_left) return;
    const auto key = host_rank(e);
    if (!host_leaves_.erase(key)) host_inner_.erase(key);
    if (std::get<0>(key)) expirations_.erase({e.returned_until, e.host_left});
    e.host_left = 0;
}

void PrefixCache::host_move(const Entry& e, bool leaf) {
    if (!e.host_left) return;
    auto node = (leaf ? host_inner_ : host_leaves_).extract(host_rank(e));
    if (!node.empty()) (leaf ? host_leaves_ : host_inner_).insert(std::move(node));
}

// Age both ends and their parents, including entries temporarily held by a restore.
void PrefixCache::advance_host_clock() {
    while (!expirations_.empty() && expirations_.begin()->first.first <= uint64_t(admitted_) + 1) {
        const auto it = expirations_.begin();
        const auto& e = map_.at(it->second);
        auto& index = e.first_child.valid() ? host_inner_ : host_leaves_;
        auto node = index.extract(host_rank(e));
        std::get<0>(node.key()) = false;
        index.insert(std::move(node));
        expirations_.erase(it);
    }
    ++admitted_;
}

bool PrefixCache::entry_protected(const BlockHash& k, const Entry& e) const {
    if (held_.count(k) > 0) return true;
    if (e.in_lru && shared_with_live(e)) return true;
    if (reclaim_spare_ && reclaim_spare_->count(k)) return true;
    return handed(k) || reserved(k);
}

#ifdef BC_KV_COUNT_VISITS
thread_local uint64_t bc_descendant_visits = 0;
#endif

bool PrefixCache::descendant_protected(const BlockHash& h) {
    auto it = map_.find(h);
    if (it == map_.end()) return false;
    if (it->second.prot_epoch == prot_epoch_) return true;
    if (it->second.clear_epoch == prot_epoch_) return false;
    walk_.clear();
    for (BlockHash c = it->second.first_child; c.valid(); c = map_.find(c)->second.next_sibling) walk_.push_back(c);
    while (!walk_.empty()) {
        const BlockHash k = walk_.back();
        walk_.pop_back();
#ifdef BC_KV_COUNT_VISITS
        ++bc_descendant_visits;
#endif
        const Entry& e = map_.find(k)->second;
        if (e.prot_epoch == prot_epoch_ || entry_protected(k, e)) {
            /* Its ancestral path is protected for the rest of this epoch. */
            for (BlockHash p = k; p.valid();) {
                auto pe = map_.find(p);
                if (pe == map_.end() || pe->second.prot_epoch == prot_epoch_) break;
                pe->second.prot_epoch = prot_epoch_;
                p = pe->second.parent;
            }
            walk_.clear();
            return true;
        }
        // The memo covers only descendants. Check the child itself before pruning.
        if (e.clear_epoch == prot_epoch_) continue;
        for (BlockHash c = e.first_child; c.valid(); c = map_.find(c)->second.next_sibling) walk_.push_back(c);
    }
    it->second.clear_epoch = prot_epoch_;
    return false;
}

void PrefixCache::prepare_removal(const BlockHash& h) {
    walk_.clear();
    walk_.push_back(h);
    for (size_t i = 0; i < walk_.size(); ++i)
        for (BlockHash c = map_.find(walk_[i])->second.first_child; c.valid(); c = map_.find(c)->second.next_sibling)
            walk_.push_back(c);
    for (const BlockHash& k : walk_) reserve_removal(k, map_.find(k)->second);
    ck_orphans_.reserve(ck_orphans_.size() + walk_.size());
}

/* What drop_entry has to allocate for an entry whose blocks a write-back reads, taken before anything changes. */
void PrefixCache::reserve_removal(const BlockHash& k, const Entry& e) {
    if (!e.in_lru || !tiers_ || !tiers_->copy_out(k)) return;
    std::vector<std::vector<int32_t>>& kept = quarantine_[k];
    kept.reserve(kept.size() + 1);
}

void PrefixCache::drop_entry(const BlockHash& k, Entry& e, int64_t* resident, int64_t* host, int64_t* snapshots) {
    host_unindex(e);
    if (e.in_lru) {
        lru_remove(e);
        /* A write-back still reading these blocks (on any rank): kept until it reports (release_source). */
        if (tiers_ && tiers_->copy_out(k)) quarantine_[k].push_back(std::move(e.blocks));
        else release_blocks(e);
        if (resident) ++*resident;
    }
    if (tiers_) {
        if (host && (tiers_->resident_off_device(k) || tiers_->droppable(k))) ++*host;
        tiers_->forget(k);
    }
    auto ck = ck_by_prefix_.find(k);
    if (ck != ck_by_prefix_.end()) {
        if (handed(k) || reserved(k)) {
            ck->second.dead = true;
            ck->second.valid = false;
            ck_orphans_.push_back(k);
        } else {
            const uint64_t session = ck->second.session;
            retire_ckpt(ck);
            unindex_ckpt(session, k);
            if (snapshots) ++*snapshots;
        }
    }
}

/* A record has one copy out at a time, so when it reports nothing reads any block kept for its key: that includes
 * the blocks of an entry published again and removed again while that copy was out. */
void PrefixCache::release_source(const BlockHash& key) {
    auto q = quarantine_.find(key);
    if (q == quarantine_.end()) return;
    for (const std::vector<int32_t>& blocks : q->second)
        for (size_t k = 0; k < entry_groups_.size() && k < blocks.size(); ++k)
            kv_->release_block(entry_groups_[k], blocks[k]);
    quarantine_.erase(q);
}

void PrefixCache::configure_window(IdleTiers& tier, const bc::kv_cache::Window& window, int64_t tokens) {
    // Mirror the scheduler's initial reserve without changing its pre-trim state.
    int64_t reserve = 0;
    for (size_t i = 0; i < groups_.size(); ++i) {
        const int64_t per = std::max<int64_t>(1, blocks_per_entry(i));
        reserve = std::max(reserve, (kv_->total_blocks(groups_[i]) / 4 + per - 1) / per);
    }
    tier.configure_window(window, block_size_ > 0 ? tokens / block_size_ : 0, reserve);
}

void PrefixCache::note_reserve(int32_t group, int64_t blocks) {
    for (size_t i = 0; i < groups_.size(); ++i)
        if (groups_[i] == group) {
            if (reserve_.size() < groups_.size()) reserve_.assign(groups_.size(), 0);
            reserve_[i] = blocks;
        }
}

int64_t PrefixCache::reserve_entries() const {
    int64_t r = 0;
    for (size_t i = 0; i < reserve_.size() && i < per_.size(); ++i) {
        const int64_t per = per_[i] > 0 ? per_[i] : 1;
        r = std::max(r, (reserve_[i] + per - 1) / per);
    }
    return r;
}

void PrefixCache::abandon(const BlockHash& key) {
    auto it = map_.find(key);
    if (it == map_.end()) {
        if (tiers_) tiers_->forget(key);
        return;
    }
    orphan(key, it->second);
}

int64_t PrefixCache::remove_subtree(const BlockHash& h, int64_t* resident, int64_t* snapshots, int64_t* host) {
    auto root = map_.find(h);
    if (resident) *resident = 0;
    if (snapshots) *snapshots = 0;
    if (host) *host = 0;
    if (root == map_.end()) return 0;
    /* Everything that can run out of memory comes before anything changes. */
    prepare_removal(h);
    unlink(h, root->second);
    for (size_t i = walk_.size(); i-- > 0;) {
        auto it = map_.find(walk_[i]);
        drop_entry(it->first, it->second, resident, host, snapshots);
        map_.erase(it);
    }
    const int64_t n = (int64_t)walk_.size();
    walk_.clear();
    return n;
}

bc::kv_cache::CacheMethod& PrefixCache::method() {
    if (tiers_) return tiers_->method();
    if (!own_method_) own_method_ = bc::kv_cache::make_cache_method({});
    return *own_method_;
}

/* Asks the method about one walk and does what it may: a demotion only of a clean candidate, an
 * eviction only where the request may lose an entry, one decision per candidate and no more than
 * were asked for. Applied after the walk, in the method's order. */
int64_t PrefixCache::reclaim(bc::kv_cache::ReclaimRequest& q, const std::vector<BlockHash>& yielded,
                             const std::vector<char>& clean) {
    reclaim_.clear();
    ++prot_epoch_;
    method().plan_reclaim(q, reclaim_);
    if (tiers_ && tiers_->exclusive() && !yielded.empty() && q.reason != bc::kv_cache::ReclaimReason::Loan)
        tiers_->note_front(clean[0] != 0);
    int64_t done = 0;
    /* Upstream's drop counters name the cause: an allocation is pressure; a loan or a restore makes room (reserve). */
    const int why = q.reason == bc::kv_cache::ReclaimReason::Allocation ? kDropPressure : kDropReserve;
    for (const bc::kv_cache::ReclaimDecision& d : reclaim_.take) {
        if (done >= q.entries_needed) break;
        if (d.id >= yielded.size()) continue;
        const BlockHash h = yielded[d.id];
        bool demote = false;
        switch (d.action) {
        case bc::kv_cache::ReclaimAction::Demote:
            if (!clean[d.id] || !tiers_ || !tiers_->droppable(h)) continue;
            demote = true;
            break;
        case bc::kv_cache::ReclaimAction::Evict:
            if (!q.may_evict) continue;
            break;
        default:        /* not an action: nothing happens to the entry */
            continue;
        }
        auto m = map_.find(h);
        /* Gone (an earlier decision removed its subtree), or already out of VRAM: a second decision for it. */
        if (m == map_.end() || !m->second.in_lru) continue;
        Entry& e = m->second;
        if (demote) {
            int64_t freed = 0;
            if (!admit(h, e, &freed)) {
                done += freed;
                continue;
            }
            /* Host copy landed: the entry leaves VRAM and stays in the index. */
            if (tiers_->exclusive()) host_index(h, e);
            lru_remove(e);
            release_blocks(e);
            tiers_->drop_commit(h);
            ++stats_.drops;
            ++stats_.drop[kDropToHost][why];
            ++done;
            continue;
        }
        /* Lost for good, with its subtree; not while a descendant is held or read by a live sequence. Progress is
         * what actually left VRAM. */
        if (e.first_child.valid() && descendant_protected(h)) {
            ++stats_.evict_blocked;
            continue;
        }
        int64_t freed = 0, ck = 0;
        const int64_t gone = remove_subtree(h, &freed, &ck);
        stats_.ckpt_dead += ck;
        stats_.evictions += gone;
        ++stats_.drop[kDropVram][why];
        stats_.subtree += gone - 1;
        dead_pending_ = true;
        done += freed;
    }
    return done;
}

/* ------------------------------------------------------------------ an exclusive method's host */

int64_t PrefixCache::clean_front() {
    while (tiers_ && cursor_ != lru_.end() && tiers_->droppable(*cursor_)) {
        Entry& e = map_.find(*cursor_)->second;
        surplus_leave(e);
        e.in_front = true;
        ++clean_front_;
        ++cursor_;
    }
    return clean_front_;
}

int64_t PrefixCache::overlap_target() { return method().overlap_target(reserve_entries()); }

/* The front holds fewer clean entries than the method wants, with no slot to copy into and the permanent part over
 * its size: room can be made. */
bool PrefixCache::front_short() {
    const int64_t cap = tiers_->host_capacity(), target = std::min(cap, overlap_target());
    return !demand_restore_ && clean_front_ < target && tiers_->host_only_entries() > cap - target;
}

bool PrefixCache::writeback_waiting() {
    if (!tiers_) return false;
    if (!tiers_->exclusive()) return tiers_->writeback_waiting();
    if (!tiers_->host_on() || !demotable_) return false;
    const int64_t clean = clean_front();
    if (cursor_ == lru_.end() || (demand_ > 0 && clean >= demand_)) return false;
    if (tiers_->free_slots() == 0 && surplus_usable(clean, 0) == 0) return front_short();
    return tiers_->front_waiting(*cursor_, nullptr);
}

int64_t PrefixCache::surplus_usable(int64_t clean, int64_t free) {
    if (surplus_.empty()) return 0;
    /* What the front still lacks, to the demand or else to the overlap, beyond the free slots: a surplus copy given
     * up for any other copy is one more copy when its entry next leaves VRAM. */
    const int64_t goal = demand_ > 0 ? demand_ : std::min(tiers_->host_capacity(), overlap_target());
    return std::clamp<int64_t>(goal - clean - free, 0, (int64_t)surplus_.size());
}

int64_t PrefixCache::free_surplus(const std::vector<BlockHash>& take, int64_t from) {
    int64_t freed = 0;
    for (auto it = surplus_.end(); from + freed < (int64_t)take.size() && it != surplus_.begin();) {
        --it;
        Entry& e = map_.find(*it)->second;
        /* Only for a copy of an entry that leaves VRAM first; the rest of the list is earlier still. */
        if (e.lru_seq <= map_.find(take[(size_t)(from + freed)])->second.lru_seq) break;
        if (tiers_->copy_out(*it)) continue;            /* its slot is the job's until it lands */
        const bool had = tiers_->release_replica(*it);
        it = surplus_.erase(it);                        /* freed, or found with no copy */
        e.in_surplus = false;
        freed += had;
    }
    return freed;
}

/* The entries without a host copy from the cursor on, in the order they will leave VRAM: no more of them than the
 * batch, looking at no more than twice that many places. */
struct PrefixCache::FrontWalk final : bc::kv_cache::Candidates {
    PrefixCache& c;
    std::list<BlockHash>::iterator at;
    const int64_t limit;
    int64_t left;
    std::vector<BlockHash> yielded;
    FrontWalk(PrefixCache& cache, int64_t batch) : c(cache), at(cache.cursor_), limit(batch), left(2 * batch) {}
    bool next(bc::kv_cache::Candidate* out) override {
        while (at != c.lru_.end() && left > 0 && (int64_t)yielded.size() < limit) {
            const BlockHash h = *at++;
            --left;
            bc::kv_cache::EntryValue v;
            if (!c.tiers_->front_waiting(h, &v)) continue;
            *out = { (uint32_t)yielded.size(), v, false };
            yielded.push_back(h);
            return true;
        }
        return false;
    }
};

bool PrefixCache::oldest_host_leaf(BlockHash* key) const {
    for (const auto& [rank, k] : host_leaves_) {
        if (held_.count(k) || (reclaim_spare_ && reclaim_spare_->count(k)) || handed(k) || reserved(k) ||
            !tiers_->host_only(k)) continue;
        *key = k;
        return true;
    }
    return false;
}

/* The oldest host-only leaf, offered once: the next is offered after it has gone. */
struct PrefixCache::HostLeaves final : bc::kv_cache::Candidates {
    PrefixCache& c;
    std::vector<BlockHash> yielded;
    explicit HostLeaves(PrefixCache& cache) : c(cache) {}
    bool next(bc::kv_cache::Candidate* out) override {
        BlockHash h;
#ifdef BC_KV_RANKED_CUTS   /* rad0133 (experiment kv-conversation): a ranking method's victim */
        if (!yielded.empty()) return false;
        if (c.method().ranks_conversations()) {
            if (!c.ranked_leaf(c.cursor_ == c.lru_.end() ? nullptr : &*c.cursor_, &h)) return false;
        } else if (!c.oldest_host_leaf(&h)) return false;
#else
        if (!yielded.empty() || !c.oldest_host_leaf(&h)) return false;
#endif
        *out = { 0, c.value_of(c.map_.find(h)->second), true };
        yielded.push_back(h);
        return true;
    }
};

void PrefixCache::rank_save_rows(SaveSnapshot& snap) const {
    const auto& method = tiers_->method();
    std::unordered_map<uint64_t, bc::kv_cache::EntryValue> rank;
    for (const auto& row : snap.rows) {
        auto& best = rank[row.id];
        // A shared prompt can have been touched by a newer conversation.
        for (auto key = row.chain.rbegin(); key != row.chain.rend(); ++key) {
            const auto it = map_.find(*key);
            if (it == map_.end()) continue;
            best = value_of(it->second);
            break;
        }
    }
    std::sort(snap.rows.begin(), snap.rows.end(), [&](const auto& a, const auto& b) {
        const auto& x = rank.at(a.id);
        const auto& y = rank.at(b.id);
        if (method.saved_before(x, y)) return true;
        if (method.saved_before(y, x)) return false;
        return a.last_age_ns < b.last_age_ns;
    });
}

void PrefixCache::begin_save_copies(const SaveSnapshot& view) {
    save_pending_.clear();
    std::unordered_set<BlockHash, BlockHashHash> keep;
    for (const auto& e : view.ents) {
        keep.insert(e.key);
        if (!e.data) save_pending_.push_back(e.key);
    }
    std::reverse(save_pending_.begin(), save_pending_.end());
    std::vector<BlockHash> drop;
    for (const auto& [key, e] : map_)
        if (!keep.count(key) && (tiers_->host_only(key) || tiers_->has_copy(key))) drop.push_back(key);
    bool released = false;
    for (const auto& h : drop) {
        if (!map_.count(h)) continue;
        if (tiers_->host_only(h)) { tiers_->note_host_drop(); (void)discard(h, nullptr); }
        else if (tiers_->release_replica(h)) { surplus_leave(map_.find(h)->second); released = true; }
    }
    if (released) {
        /* The clean front may hold one of them: count it again. The older entries join the surplus list's front. */
        while (cursor_ != lru_.begin()) {
            --cursor_;
            Entry& e = map_.find(*cursor_)->second;
            e.in_front = false;
            --clean_front_;
            if (!tiers_->has_copy(*cursor_)) continue;
            surplus_.push_front(*cursor_);
            e.surplus = surplus_.begin();
            e.in_surplus = true;
        }
        (void)clean_front();
    }
}

void PrefixCache::plan_save_copies(int64_t max_entries, std::vector<TierJob>* out) {
    const int64_t n = std::min(max_entries, tiers_->free_slots());
    std::vector<BlockHash> take;
    while (!save_pending_.empty() && (int64_t)take.size() < n) {
        const auto h = save_pending_.back();
        save_pending_.pop_back();
        if (tiers_->front_waiting(h, nullptr)) take.push_back(h);
    }
    if (!take.empty()) tiers_->start_copies(take, out);
}

bool PrefixCache::bind_save_copies(SaveSnapshot& view) const {
    std::lock_guard lock(tiers_->mu_);
    bool complete = true;
    for (auto& e : view.ents) {
        auto r = tiers_->recs_.find(e.key);
        e.host_slot = r == tiers_->recs_.end() || r->second.pending || r->second.doomed ? -1 : r->second.host_slot;
        e.data = e.host_slot < 0 ? nullptr : tiers_->arena_.at(e.host_slot);
        if (!e.data) complete = false;
    }
    return complete;
}

void PrefixCache::plan_writeback(int64_t max_entries, std::vector<TierJob>* out, bool beside_decode_only) {
    if (!tiers_) return;
    if (!tiers_->exclusive()) {
        /* Copy-all copies what was published, none of which the front needs yet. */
        if (beside_decode_only && demand_ <= 0) {
            tiers_->note_paced();
            return;
        }
        tiers_->plan_writeback(max_entries, out);
        return;
    }
    if (!tiers_->host_on() || !demotable_ || max_entries <= 0) return;
    int64_t clean = clean_front();
    if (demand_ > 0) max_entries = std::min(max_entries, demand_ - clean);
    else if (beside_decode_only) {
        const int64_t need = std::min(tiers_->host_capacity(), overlap_target()) - clean;
        if (need < max_entries) tiers_->note_paced();
        max_entries = std::min(max_entries, need);
    }
    /* Each pass asks once: either copies are started, or the method names one host-only entry to give up so that a
     * copy has a slot, and is asked again. */
    for (int64_t pass = 0; pass <= max_entries; ++pass) {
        if (max_entries <= 0 || cursor_ == lru_.end()) return;
        FrontWalk front(*this, max_entries);
        HostLeaves leaves(*this);
        bc::kv_cache::WritebackRequest q;
        q.batch_limit = max_entries;
        /* A surplus copy's slot counts as free for what the front still needs (surplus_usable): one is given up for
         * each such copy that finds no free slot. */
        const int64_t free = tiers_->free_slots();
        q.host_free_slots = free + surplus_usable(clean, free);
        q.waiting = &front;
        q.host_only = demand_restore_ ? nullptr : &leaves;
        q.victim_limit = demand_restore_ ? 0 : 1;
        q.clean_front = clean;
        q.reserve_entries = reserve_entries();
        q.host_capacity = tiers_->host_capacity();
        q.host_only_entries = tiers_->host_only_entries();
        plan_.clear();
        method().plan_writeback(q, plan_);
        std::vector<BlockHash> take;
        std::vector<char> used(front.yielded.size(), 0);
        for (const uint32_t id : plan_.copy) {
            if (id >= front.yielded.size() || used[id] || (int64_t)take.size() >= max_entries) continue;
            used[id] = 1;
            take.push_back(front.yielded[id]);
        }
        if (!take.empty()) {
            if ((int64_t)take.size() > free) take.resize((size_t)(free + free_surplus(take, free)));
            if (!take.empty()) tiers_->start_copies(take, out);
            return;
        }
        /* A victim only where it was asked for room: the permanent part over its size. */
        if (plan_.victims.empty() || plan_.victims[0] >= leaves.yielded.size() || !front_short()) return;
        tiers_->note_host_drop();
        (void)discard(leaves.yielded[plan_.victims[0]], nullptr);
    }
}

void PrefixCache::remember(const BlockHash& k, uint32_t reuse) {
    if (ghost_ring_.empty()) return;
    const BlockHash old = ghost_ring_[ghost_at_];
    if (old.valid()) {
        const auto g = ghost_.find(old);
        if (g != ghost_.end() && g->second.at == ghost_at_) ghost_.erase(g);   /* unless remembered again since */
    }
    ghost_[k] = { (uint8_t)std::min<uint32_t>(255, reuse), reuse_epoch(), ghost_at_ };
    ghost_ring_[ghost_at_] = k;
    ghost_at_ = (ghost_at_ + 1) % ghost_ring_.size();
}

int64_t PrefixCache::discard(const BlockHash& k, int64_t* resident) {
    /* Everything that goes with it is remembered. */
    prepare_removal(k);
    for (const BlockHash& gone : walk_) remember(gone, reuse_of(map_.find(gone)->second));
    int64_t ck = 0;
    const int64_t gone = remove_subtree(k, resident, &ck);
    stats_.ckpt_dead += ck;
    stats_.evictions += gone;
    stats_.subtree += gone - 1;
    dead_pending_ = true;
    return gone;
}

/* An exclusive method's host has a permanent part, its capacity less the overlap the method keeps in step with VRAM.
 * An entry leaving VRAM takes a place there freely while there is one; after that the method says whether it replaces
 * the least valuable eligible leaf. A parent must stay while it has children, even if a cancelled
 * restore stamped one of its children later. In that case the eligible leaf gives up its place. */
bool PrefixCache::admit(const BlockHash& k, Entry& e, int64_t* freed) {
    if (!tiers_->exclusive()) return true;
    const int64_t cap = tiers_->host_capacity(), permanent = cap - std::min(cap, overlap_target());
    BlockHash old;
#ifdef BC_KV_RANKED_CUTS   /* rad0133 (experiment kv-conversation) */
    const bool ranks = method().ranks_conversations();
    if (tiers_->host_only_entries() >= permanent &&
        (ranks || (oldest_host_leaf(&old) && old != k))) {
        /* Ranked: an entry others follow may cost its own conversation its end; one at the end may not. */
        if (ranks ? ranked_leaf(e.first_child.valid() ? nullptr : &k, &old)
                  : e.first_child.valid() || method().admits(value_of(e), value_of(map_.find(old)->second))) {
#else
    if (tiers_->host_only_entries() >= permanent &&
        oldest_host_leaf(&old) && old != k) {
        if (e.first_child.valid() || method().admits(value_of(e), value_of(map_.find(old)->second))) {
#endif
            tiers_->note_host_drop();
            (void)discard(old, nullptr);
        } else if (!held_.count(k)) {
            advance_host_clock();  // refused departures also age the protected rows
            (void)discard(k, freed);
            return false;
        }
    }
    advance_host_clock();
#ifdef BC_KV_RANKED_CUTS   /* rad0133 (experiment kv-conversation) */
    tiers_->note_admitted();
#endif
    return true;
}

/* One epoch for each host's worth of admissions. */
uint32_t PrefixCache::reuse_epoch() const {
    return tiers_ ? (uint32_t)(admitted_ / std::max<int64_t>(1, tiers_->host_capacity())) : 0;
}

uint32_t PrefixCache::aged(uint8_t count, uint32_t epoch) const {
    const uint32_t age = reuse_epoch() - epoch;
    return age >= 8 ? 0 : (uint32_t)(count >> age);
}

uint32_t PrefixCache::reuse_of(const Entry& e) const { return aged(e.reuse, e.reuse_epoch); }

void PrefixCache::set_reuse(Entry& e, uint32_t count) {
    e.reuse = (uint8_t)std::min<uint32_t>(255, count);
    e.reuse_epoch = reuse_epoch();
    if (count && tiers_ && tiers_->exclusive())
        e.returned_until = uint64_t(admitted_) + tiers_->host_capacity();
}

void PrefixCache::note_adopted(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm,
                               int64_t from, int64_t upto) {
    if (!enabled_ || (!tiers_ && early_live_.empty()) || block_size_ <= 0) return;
    const int64_t n = std::min<int64_t>(upto, (int64_t)tokens.size()) / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n);
    int64_t early = 0;
    for (int64_t b = std::max<int64_t>(0, from) / block_size_; b < n; ++b) {
        const auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end()) continue;
        if (tiers_) {
            auto& entry = it->second;
            const bool indexed = entry.host_left != 0;
            if (indexed) host_unindex(entry);
            set_reuse(entry, reuse_of(entry) + 1u);
            if (indexed) host_index(hs[(size_t)b], entry);
        }
        if (it->second.early_from != 0) {
            const auto live = early_live_.find(it->second.early_from);
            early += live != early_live_.end() && live->second == it->second.early_epoch;
        }
    }
    if (early > 0) {
        ++stats_.early_admissions;
        stats_.early_adopted_tokens += early * block_size_;
    }
}

int PrefixCache::append_prompt(uint64_t session, const int32_t* tokens, int64_t n_tokens,
                               const std::vector<MMContentKey>& mm,
                               const std::vector<const std::vector<int32_t>*>& tables,
                               int64_t from_tokens, int64_t upto_tokens, const BlockHash& parent,
                               uint64_t parent_gen,
                               Appended* out) {
    *out = Appended{};
    out->indexed = from_tokens;
    out->tail = parent;
    out->tail_gen = parent_gen;
    if (!enabled_ || block_size_ <= 0) return RAD_E_UNSUPPORTED;
    if (from_tokens < 0 || from_tokens % block_size_ != 0 || upto_tokens > n_tokens || tables.size() != groups_.size())
        return RAD_E_INVAL;
    const int64_t from = from_tokens / block_size_, upto = upto_tokens / block_size_;
    if (upto <= from) return RAD_OK;
    for (size_t g = 0; g < tables.size(); ++g)
        if (!tables[g] || (int64_t)tables[g]->size() < upto * per_[g]) return RAD_E_INVAL;
    /* The parent must still be the one this request indexed, in VRAM: one removed (with its subtree,
     * by closure), demoted, or replaced by a new publication of the key ends early publication for
     * the request rather than leave an entry whose parent is elsewhere. */
    if (from > 0) {
        const auto p = map_.find(parent);
        if (p == map_.end() || !p->second.in_lru || p->second.gen != parent_gen || p->second.depth != from - 1)
            return RAD_E_STATE;
    } else if (parent.valid()) {
        return RAD_E_INVAL;
    }
    /* The keys first, so that with recurrent state nothing is indexed below no snapshot. */
    append_keys_.clear();
    BlockHash h = parent;
    for (int64_t b = from; b < upto; ++b) {
        h = chain_block_hash(h, tokens + b * block_size_, (int32_t)block_size_, mm.data(), (int32_t)mm.size(),
                             b * block_size_);
        append_keys_.push_back(h);
    }
    if (has_linear_) {
        const auto ck = ck_by_prefix_.find(h);
        if (ck == ck_by_prefix_.end() || !ck->second.valid || ck->second.dead || ck->second.doomed || ck->second.pos != upto * block_size_)
            return RAD_E_NOTFOUND;
    }
    const uint64_t now = rad_mono_ns();
    Entry* prev = from > 0 ? &map_.find(parent)->second : nullptr;
    BlockHash prev_key = parent;
    for (int64_t b = from; b < upto; ++b) {
        const BlockHash& k = append_keys_[(size_t)(b - from)];
        const int32_t* src = tokens + b * block_size_;
        auto it = map_.find(k);
        if (it != map_.end()) {
            /* Already indexed: kept as it is. Off the card, or not this content and place, it ends the
             * append; the close's insert() handles what follows. */
            if (!it->second.in_lru || it->second.depth != b || !same_tokens(it->second, src)) break;
        } else {
            Entry e;
            e.tokens.assign(src, src + block_size_);
            e.used_ns = now;
            e.depth = b;
            e.gen = ++gen_;
            e.early_from = session;
            auto live = early_live_.find(session);
            if (live == early_live_.end()) live = early_live_.emplace(session, ++early_epoch_).first;
            e.early_epoch = live->second;
            if (orphans_.capacity() - orphans_.size() <= map_.size())
                orphans_.reserve(orphans_.size() + 2 * map_.size() + 16);
            /* Listed as the publisher's first: should anything after this fail, an entry that is not made is
             * skipped when it ends. */
            early_owned_[session].emplace_back(k, e.gen);
            /* The entry takes its blocks only once it is in the index: retain_tables gives back what it took
             * when it cannot take all. Its list of them is made here, so that nothing between here and the entry
             * being whole allocates for it. */
            e.blocks.assign(entry_groups_.size(), -1);
            it = map_.emplace(k, std::move(e)).first;
            if (!retain_tables(tables, b, &it->second.blocks)) { map_.erase(it); break; }
            /* A key that was removed before keeps the count it had, gaining nothing for coming back
             * from its own request. */
            const auto ghost = ghost_.find(k);
            if (ghost != ghost_.end()) {
                set_reuse(it->second, aged(ghost->second.reuse, ghost->second.epoch));
                ghost_.erase(ghost);
            }
            it->second.in_lru = true;
            it->second.unlisted = true;
            ++unlisted_;
            if (prev) {
                if (prev->n_children < 255) ++prev->n_children;
                link(k, it->second, prev_key);
            }
            ++out->added;
            ++stats_.early_published;
        }
        prev = &it->second;
        prev_key = k;
        out->indexed = (b + 1) * block_size_;
        out->tail = k;
        out->tail_gen = it->second.gen;
    }
    return RAD_OK;
}

void PrefixCache::early_join(uint64_t session) noexcept try {
    early_live_.erase(session);
    const auto found = early_owned_.find(session);
    if (found == early_owned_.end()) return;
    const std::vector<std::pair<BlockHash, uint64_t>> mine = std::move(found->second);
    early_owned_.erase(found);
    const uint64_t now = rad_mono_ns();
    /* The tiers first, in chain order as a publication reports it; then the list, deepest first. */
    auto owned = [&](const std::pair<BlockHash, uint64_t>& k) -> Entry* {
        const auto it = map_.find(k.first);
        return it != map_.end() && it->second.unlisted && it->second.gen == k.second ? &it->second : nullptr;
    };
    if (tiers_ && demotable_)
        for (const auto& k : mine)
            if (const Entry* e = owned(k)) tiers_->note_used(k.first, e->blocks, now, e->depth);
    for (auto k = mine.rbegin(); k != mine.rend(); ++k) {
        Entry* e = owned(*k);
        if (!e) continue;
        e->unlisted = false;
        --unlisted_;
        lru_.push_back(k->first);
        e->lru = std::prev(lru_.end());
        e->lru_seq = ++lru_seq_;
        if (cursor_ == lru_.end()) cursor_ = e->lru;
        surplus_join(k->first, *e);
    }
} catch (const std::exception& e) {
    RAD_ERR("kv prefix cache: %s while an early publication ended; stopping, as its entries cannot be left half joined",
            e.what());
    std::terminate();
}

bool PrefixCache::retain_tables(const std::vector<const std::vector<int32_t>*>& tables, int64_t b,
                                std::vector<int32_t>* out) {
    out->assign(entry_groups_.size(), -1);
    size_t k = 0;
    for (size_t g = 0; g < groups_.size(); ++g)
        for (int32_t j = 0; j < per_[g]; ++j, ++k) {
            const int32_t blk = (*tables[g])[(size_t)(b * per_[g] + j)];
            if (kv_->retain_block(groups_[g], blk) >= 0) { (*out)[k] = blk; continue; }
            for (size_t i = 0; i < k; ++i) kv_->release_block(entry_groups_[i], (*out)[i]);
            out->clear();
            return false;
        }
    return true;
}

/* The owned cache units call these policies. origins.toml tracks the upstream equivalents. */

int64_t PrefixCache::bc_evict_lru(int64_t n) {
    /* Allocator pressure: what has no host copy is lost. */
    ResidentWalk walk(*this, nullptr, tiers_ != nullptr);
    bc::kv_cache::ReclaimRequest q;
    q.reason = bc::kv_cache::ReclaimReason::Allocation;
    q.may_evict = true;
    q.entries_needed = n;
    q.resident = &walk;
    return reclaim(q, walk.yielded, walk.clean);
}

int64_t PrefixCache::bc_trim_sparing(int64_t n_entries,
                                  const std::unordered_set<BlockHash, BlockHashHash>* spare,
                                  bc::kv_cache::ReclaimReason reason) {
    /* Tiers attached but off count as no tiers: no copy will ever land, so do not wait for one.
     * With tiers a trim only demotes, waiting for a copy in flight; without them it evicts. */
    const bool demotes = tiers_ && tiers_->host_on() && demotable_;
    ResidentWalk walk(*this, spare, demotes);
    struct Spare {
        PrefixCache& c;
        ~Spare() { c.reclaim_spare_ = nullptr; }
    } unset{ *this };
    reclaim_spare_ = spare;
    bc::kv_cache::ReclaimRequest q;
    q.reason = reason;
    q.may_evict = !demotes;
    q.entries_needed = n_entries;
    q.resident = &walk;
    const int64_t done = reclaim(q, walk.yielded, walk.clean);
    /* A restore never loses an entry's only copy. Any other trim that demoted too few goes on to evict the entries the
     * full host tier refused (no copy is coming for them), still sparing those with a copy queued or in flight. */
    if (!demotes || reason == bc::kv_cache::ReclaimReason::Restore || done >= n_entries) return done;
    ResidentWalk refused(*this, spare, /*can_demote=*/false, /*only_refused=*/true);
    bc::kv_cache::ReclaimRequest more;
    more.reason = reason;
    more.may_evict = true;
    more.entries_needed = n_entries - done;
    more.resident = &refused;
    return done + reclaim(more, refused.yielded, refused.clean);
}

int64_t PrefixCache::bc_drop_clean(int64_t loan_goal) {
    if (!tiers_ || !kv_) return 0;
    drop_scratch_.clear();
    tiers_->take_clean(&drop_scratch_);
    const uint64_t frees = kv_->seq_frees();
    const bool recheck = frees != frees_seen_ || released_;
    if (recheck) {
        frees_seen_ = frees;
        released_ = false;
        for (const BlockHash& h : drop_wait_) {
            auto it = map_.find(h);
            if (it != map_.end()) it->second.drop_wait = false;
        }
        drop_scratch_.insert(drop_scratch_.end(), drop_wait_.begin(), drop_wait_.end());
        drop_wait_.clear();
    }
    int64_t n = 0;
    {
        /* However the request ends -- the method takes some of the candidates, none, or throws --
         * a clean entry still in VRAM is asked about again when a sequence frees blocks. */
        struct Rewait {
            PrefixCache& c;
            ~Rewait() {
                for (const BlockHash& h : c.drop_scratch_) {
                    auto it = c.map_.find(h);
                    if (it == c.map_.end() || !it->second.in_lru || it->second.drop_wait ||
                        !c.tiers_->droppable(h))
                        continue;
                    it->second.drop_wait = true;
                    c.drop_wait_.push_back(h);
                }
            }
        } rewait{ *this };
        CleanWalk walk(*this);
        bc::kv_cache::ReclaimRequest q;
        q.reason = bc::kv_cache::ReclaimReason::Loan;
        q.entries_needed = bc::kv_cache::kEveryEligibleEntry;
        q.resident = &walk;
        n = reclaim(q, walk.yielded, walk.clean);
    }
    return n + drop_stragglers(loan_goal, recheck);
}

int64_t PrefixCache::bc_drop_stragglers(int64_t loan_goal, bool recheck) {
    if (loan_goal <= 0 || !tiers_->host_on()) return 0;
    const size_t ng = entry_groups_.size();
    strag_mark_.assign(2 * ng, 0);
    bool any = false;
    for (size_t k = 0; k < ng; ++k) {
        const int32_t g = entry_groups_[k];
        const int64_t top = kv_->held_top_blocks(g);
        const int64_t mark = !kv_->lendable(g) ? INT64_MAX
                           : std::max(kv_->straggler_mark(g), kv_->live_blocks_at(g, loan_goal));
        strag_mark_[k] = mark;
        strag_mark_[ng + k] = top;
        any = any || top > mark;
    }
    if (!any) return 0;
    const uint64_t now = rad_mono_ns();
    if (!recheck && (strag_mark_ == strag_seen_ || now - strag_ns_ < 1000000000ull)) return 0;
    strag_seen_ = strag_mark_;
    strag_ns_ = now;

    StragglerWalk walk(*this);
    bc::kv_cache::ReclaimRequest q;
    q.reason = bc::kv_cache::ReclaimReason::Loan;
    q.may_evict = true;
    q.entries_needed = bc::kv_cache::kEveryEligibleEntry;
    q.resident = &walk;
    return reclaim(q, walk.yielded, walk.clean);
}

void PrefixCache::bc_clear() {
    for (const auto& kv : map_) reserve_removal(kv.first, kv.second);
    ck_orphans_.reserve(ck_orphans_.size() + ck_by_prefix_.size());
    std::vector<std::pair<uint64_t, BlockHash>> ckpts;
    ckpts.reserve(ck_by_prefix_.size());
    orphans_.clear();
    /* Each entry as remove_subtree takes one: blocks a write-back reads stay until it reports, a snapshot in use
     * dies and is retired when the step ends. */
    int64_t ck_gone = 0;
    for (auto& kv : map_) {
        const int from = kv.second.in_lru ? kDropVram : kDropHost;
        drop_entry(kv.first, kv.second, nullptr, nullptr, &ck_gone);
        ++stats_.evictions;
        ++stats_.drop[from][kDropReset];
    }
    stats_.ckpt_evictions += ck_gone;
    map_.clear();
    lru_.clear();
    surplus_.clear();
    early_live_.clear();
    early_owned_.clear();
    unlisted_ = 0;
    cursor_ = lru_.end();
    clean_front_ = 0;
    ghost_.clear();
    std::fill(ghost_ring_.begin(), ghost_ring_.end(), BlockHash{});
    ghost_at_ = 0;
    expirations_.clear();
    host_leaves_.clear();
    host_inner_.clear();
    drop_wait_.clear();
    dead_roots_.clear();
    dead_root_pos_ = 0;
    dead_root_.reset();
    dead_pending_ = false;

    for (auto& kvp : ck_by_prefix_) {
        if (handed(kvp.first) || reserved(kvp.first)) {
            /* A live step is still reading or saving into this slot: keep the slot alive until
             * the step completes, but doom it so it can never be resurrected on a later publish
             * and is retired as soon as its pin clears (commit/abort or begin_step). */
            kvp.second.doomed = true;
            continue;
        }
        ckpts.emplace_back(kvp.second.session, kvp.first);
    }
    for (const auto& [sess, h] : ckpts) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        retire_ckpt(it);
        ++stats_.ckpt_evictions;
        unindex_ckpt(sess, h);
    }
}

void PrefixCache::bc_drop_offdevice(const BlockHash& key) {
    auto it = map_.find(key);
    if (it == map_.end()) return;
    /* Called under the tiers' lock: recorded only, removed by settle(), which calls back into the tiers. */
    orphan(key, it->second);
}

#ifdef BC_KV_RANKED_CUTS
/* The host entry a ranking method gives up: the oldest leaf standing on no conversation's row, else the deepest
 * block of the conversation ranked lowest. */
bool PrefixCache::ranked_leaf(const BlockHash* arriving, BlockHash* key) {
    if (oldest_host_leaf(key) && tiers_->unrowed(*key) && (!arriving || !(*key == *arriving))) return true;
    return tiers_->ranked_victim(arriving, [&](const BlockHash& h) {
        const auto it = map_.find(h);
        if (it == map_.end()) return IdleTiers::Tail::Gone;
        const Entry& e = it->second;
        return e.in_lru || e.first_child.valid() || held_.count(h) || (reclaim_spare_ && reclaim_spare_->count(h)) ||
                       handed(h) || reserved(h)
                   ? IdleTiers::Tail::Held
                   : IdleTiers::Tail::Removable;
    }, key);
}
#endif

}  // namespace rad

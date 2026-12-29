/* invariants.h -- what must hold between any two operations on the host KV tier and the prefix cache, checked from
 * the outside of both (docs/design/radiance-kv-cache-methods.md, "Invariants"). The trace and contract tests call
 * check() after every step. CacheMethodTestAccess is the friend both classes name; it is defined here once.
 *
 * Kinds, each counted apart so a test can require some and only report others:
 *   slots       every host slot has one owner: a record's own slot or an outstanding write-back job's
 *   jobs        one outstanding job per record, and a record is pending exactly while it has one
 *   index       the cache and the tier agree: an entry out of VRAM has a host record, a host-only record has an entry
 *   quarantine  GPU blocks are kept back only for a key whose copy is still out
 *   leaves      an exclusive method: each entry out of VRAM is indexed once by when it left, among the leaves exactly
 *               while it has no child, and nothing else is
 *   front       an exclusive method: the clean front is a prefix of the eviction list, each of its entries has its
 *               copy, it is counted right and the cursor is the first entry after it; the surplus list holds resident
 *               entries behind the front, each once and flagged, in eviction-list order
 *   closure     the union of VRAM and host entries is prefix-closed: every entry's parent is indexed too, the
 *               parent/child links agree both ways, and no tier drop is left unsettled between operations */
#pragma once

#include "mem/kvtier.h"
#include "mem/prefix.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <algorithm>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace rad {

struct InvariantReport {
    std::map<std::string, int64_t> broken;   /* kind -> violations seen */
    std::string first;                       /* the first violation, for the failure message */
    void add(const char* kind, const std::string& what) {
        if (broken.empty()) first = std::string(kind) + ": " + what;
        ++broken[kind];
    }
    int64_t count(const char* kind) const {
        const auto it = broken.find(kind);
        return it == broken.end() ? 0 : it->second;
    }
    bool clean() const { return broken.empty(); }
};

/* The parent of an entry, when the caller knows it: false for the first block of a chain (or an unknown key). */
using ParentOf = std::function<bool(const BlockHash& key, BlockHash* parent)>;

struct CacheMethodTestAccess {
    static int64_t sweep(PrefixCache& c, const BlockHash& root) {
        c.dead_root_.reset();
        c.dead_roots_.assign(1, root);
        c.dead_root_pos_ = 0;
        // Exercise the recurrent sweep with the fixture's ordinary attention blocks.
        const bool linear = c.has_linear_;
        c.has_linear_ = true;
        const auto removed = c.sweep_dead_budget(0);
        c.has_linear_ = linear;
        return removed;
    }
    static bool interrupt(PrefixCache& c, const BlockHash& root) {
        c.has_linear_ = true;
        c.dead_root_.reset();
        c.dead_roots_.assign(1, root);
        c.dead_root_pos_ = 0;
        c.sweep_dead_budget(1);
        return c.dead_root_.yielded;
    }
    static int64_t finish(PrefixCache& c) {
        const auto removed = c.sweep_dead_budget(0);
        c.has_linear_ = false;
        return removed;
    }
    static void pin(PrefixCache& c, const BlockHash& key) { ++c.held_[key]; }
    static void unpin(PrefixCache& c, const BlockHash& key) { c.held_.erase(key); }
    static void set(IdleTiers& t, std::unique_ptr<bc::kv_cache::CacheMethod> m) { t.method_ = std::move(m); }
    static void set(PrefixCache& c, std::unique_ptr<bc::kv_cache::CacheMethod> m) { c.own_method_ = std::move(m); }

    /* The reuse count as admission reads it, `epochs` of ageing, and the room kept for removed keys. */
    static uint32_t reuse(const PrefixCache& c, const BlockHash& k) { return c.reuse_of(c.map_.at(k)); }
    static void age(PrefixCache& c, const IdleTiers& t, int64_t epochs) { for (int64_t i = epochs * t.host_capacity(); i > 0; --i) c.advance_host_clock(); }
    static size_t ghost_room(const PrefixCache& c) { return c.ghost_ring_.size(); }
    static size_t surplus(const PrefixCache& c) { return c.surplus_.size(); }
    static int64_t unlisted(const PrefixCache& c) { return c.unlisted_; }
    /* Publishers the cache still keeps anything for. */
    static size_t publishers(const PrefixCache& c) { return std::max(c.early_owned_.size(), c.early_live_.size()); }
    static int64_t remove(PrefixCache& c, const BlockHash& h) { return c.remove_subtree(h, nullptr, nullptr, nullptr); }

    static std::string hex(const BlockHash& h) {
        char s[40];
        std::snprintf(s, sizeof s, "%016llx%016llx", (unsigned long long)h.hi, (unsigned long long)h.lo);
        return s;
    }

    /* Slots and jobs of the tier alone. `out` holds every job planned and not yet reported. */
    static void check_tier(const IdleTiers& t, const std::vector<TierJob>& out, InvariantReport* r) {
        std::set<int32_t> slots;
        size_t owned = 0, pending = 0;
        for (const auto& [key, rec] : t.recs_) {
            if (rec.pending) ++pending;
            if (rec.host_slot >= 0) {
                if (!slots.insert(rec.host_slot).second) r->add("slots", "slot shared by records, " + hex(key));
                ++owned;
            }
        }
        std::set<std::pair<uint64_t, uint64_t>> keys;
        for (const TierJob& j : out) {
            if (!keys.insert({ j.key.lo, j.key.hi }).second) r->add("jobs", "two jobs for " + hex(j.key));
            const auto it = t.recs_.find(j.key);
            if (it == t.recs_.end() || !it->second.pending) r->add("jobs", "job for a record not pending, " + hex(j.key));
            /* A write-back's slot belongs to the job until it reports. */
            if (j.kind == TierJob::Kind::WriteBack) {
                if (j.host_slot < 0) r->add("slots", "write-back with no slot, " + hex(j.key));
                else if (!slots.insert(j.host_slot).second) r->add("slots", "job slot also owned, " + hex(j.key));
                ++owned;
            }
        }
        if (pending != out.size())
            r->add("jobs", std::to_string(pending) + " records pending, " + std::to_string(out.size()) + " jobs out");
        if ((int64_t)owned != const_cast<IdleTiers&>(t).arena().used_slots())
            r->add("slots", std::to_string(owned) + " slots owned, arena says " +
                            std::to_string(const_cast<IdleTiers&>(t).arena().used_slots()));
    }

    /* The tier, the cache, and how they agree. `parent` may be empty: closure is then not checked. */
    static InvariantReport check(const IdleTiers& t, const PrefixCache& c, const std::vector<TierJob>& out,
                                 const ParentOf& parent = {}) {
        InvariantReport r;
        check_tier(t, out, &r);
        size_t resident = 0, unlisted = 0;
        for (const auto& [key, e] : c.map_) {
            if (e.in_lru) {
                if (e.unlisted) ++unlisted;
                else ++resident;
                continue;
            }
            /* Out of VRAM: only the host copy holds it, or a promotion is bringing it back. */
            const auto it = t.recs_.find(key);
            if (it == t.recs_.end() || it->second.doomed ||
                !(it->second.tier == KVTier::Host || it->second.pending))
                r.add("index", "entry out of VRAM with no host record, " + hex(key));
        }
        if (resident != c.lru_.size())
            r.add("index", std::to_string(resident) + " resident entries, LRU holds " + std::to_string(c.lru_.size()));
        /* Early entries are off the LRU only while their publisher runs (PrefixCache::early_join). */
        if ((int64_t)unlisted != c.unlisted_)
            r.add("index", std::to_string(unlisted) + " entries off the LRU, " + std::to_string(c.unlisted_) + " counted");
        for (const auto& owned : c.early_owned_)
            if (!c.early_live_.count(owned.first)) r.add("index", "entries owned by a publisher that has ended");
        for (const auto& [key, e] : c.map_)
            if (e.unlisted && !c.early_live_.count(e.early_from))
                r.add("index", "entry off the LRU with no running publisher, " + hex(key));
        if (t.exclusive()) {
            size_t out_of_vram = 0, expiring = 0;
            BlockHash scan{}, indexed{};
            bool have = false;
            std::tuple<bool, uint64_t, int64_t, uint64_t> best{};
            for (const auto& [key, e] : c.map_) {
                if (e.in_lru) {
                    if (e.host_left) r.add("leaves", "resident entry indexed, " + hex(key));
                    continue;
                }
                ++out_of_vram;
                const bool returned = e.returned_until > uint64_t(c.admitted_);
                if (returned) {
                    ++expiring;
                    const auto pending = c.expirations_.find({e.returned_until, e.host_left});
                    if (pending == c.expirations_.end() || pending->second != key)
                        r.add("leaves", "missing expiration " + hex(key));
                }
                // Independently scan the entries, including after random restores and holds.
                if (!e.first_child.valid() && !c.held_.count(key) &&
                    !(c.reclaim_spare_ && c.reclaim_spare_->count(key)) && !c.handed(key) &&
                    !c.reserved(key) && t.host_only(key)) {
                    const auto order = std::tuple{returned, e.used_ns, -int64_t(e.depth), e.host_left};
                    if (!have || order < best) {
                        have = true;
                        best = order;
                        scan = key;
                    }
                }
                const auto& want = e.first_child.valid() ? c.host_inner_ : c.host_leaves_;
                const auto at = want.find(c.host_rank(e));
                if (at == want.end() || at->second != key)
                    r.add("leaves", "entry out of VRAM not where it belongs, " + hex(key));
            }
            if (have != c.oldest_host_leaf(&indexed) || (have && scan != indexed))
                r.add("leaves", "ranked index disagrees with scan");
            if (expiring != c.expirations_.size()) r.add("leaves", "stale expiration");
            if (out_of_vram != c.host_leaves_.size() + c.host_inner_.size())
                r.add("leaves", std::to_string(out_of_vram) + " entries out of VRAM, " +
                                std::to_string(c.host_leaves_.size() + c.host_inner_.size()) + " indexed");
            int64_t front = 0, flagged = 0;
            auto at = c.lru_.begin();
            for (; at != c.lru_.end() && c.map_.count(*at) && c.map_.at(*at).in_front; ++at, ++front)
                if (!t.droppable(*at)) r.add("front", "counted entry without its copy, " + hex(*at));
            for (const auto& [key, e] : c.map_) flagged += e.in_front;
            if (front != c.clean_front_ || flagged != front)
                r.add("front", std::to_string(front) + " at the front, " + std::to_string(flagged) + " flagged, " +
                                   std::to_string(c.clean_front_) + " counted");
            if (at != decltype(at)(c.cursor_)) r.add("front", "the cursor is not the first entry after the front");
            size_t flagged_surplus = 0;
            uint64_t seq = 0;
            for (const auto& [key, e] : c.map_) flagged_surplus += e.in_surplus;
            for (const BlockHash& k : c.surplus_) {
                const auto m = c.map_.find(k);
                if (m == c.map_.end() || !m->second.in_lru || m->second.in_front || !m->second.in_surplus ||
                    *m->second.surplus != k || m->second.lru_seq <= seq)
                    r.add("front", "surplus entry out of place, " + hex(k));
                else seq = m->second.lru_seq;
            }
            if (flagged_surplus != c.surplus_.size())
                r.add("front", std::to_string(c.surplus_.size()) + " surplus entries, " +
                                   std::to_string(flagged_surplus) + " flagged");
        }
        for (const auto& [key, rec] : t.recs_)
            if (rec.tier == KVTier::Host && !rec.doomed && !c.map_.count(key))
                r.add("index", "host record no lookup can find, " + hex(key));
        for (const auto& [key, kept] : c.quarantine_)
            if (!kept.empty() && !t.copy_out(key)) r.add("quarantine", "blocks kept with no copy out, " + hex(key));
        if (c.unsettled()) r.add("closure", std::to_string(c.unsettled()) + " drops not settled");
        for (const auto& [key, e] : c.map_) {
            if (e.parent.valid()) {
                const auto p = c.map_.find(e.parent);
                bool listed = false;
                if (p != c.map_.end())
                    for (BlockHash k = p->second.first_child; k.valid() && !listed; k = c.map_.at(k).next_sibling)
                        listed = k == key;
                if (!listed) r.add("closure", "entry not among its parent's children, " + hex(key));
            }
            for (BlockHash k = e.first_child; k.valid(); k = c.map_.at(k).next_sibling)
                if (!c.map_.count(k) || c.map_.at(k).parent != key) r.add("closure", "child link without parent link, " + hex(k));
        }
        if (parent)
            for (const auto& [key, e] : c.map_) {
                BlockHash p;
                if (parent(key, &p) && !c.map_.count(p))
                    r.add("closure", "entry indexed without its parent, " + hex(key));
            }
        return r;
    }
};

}  // namespace rad

#include "mem/kvtier.h"

#include "rad_internal.h"

#include <algorithm>
#include <utility>
#include <cstdio>
#include <unordered_map>

namespace rad {

const char* kv_tier_name(KVTier t) {
    switch (t) {
        case KVTier::Device: return "device";
        case KVTier::Host:   return "host";
    }
    return "?";
}

/* ------------------------------------------------------------------ IdleTiers */

int IdleTiers::configure(const Config& c) {
    std::lock_guard lk(mu_);
    reset();
    cfg_ = c;
    method_ = bc::kv_cache::make_cache_method(cfg_.method);
    if (!method_) {
        RAD_ERR("kv tiers: unknown cache method '%s' (--kv-cache-method takes: %s)", cfg_.method.c_str(),
                bc::kv_cache::cache_method_list().c_str());
        method_ = bc::kv_cache::make_cache_method({});
        cfg_ = Config{};
        return RAD_E_INVAL;
    }

    if (cfg_.host_cap_bytes > 0 && cfg_.entry_bytes > 0) {
        const int st = arena_.open(cfg_.entry_bytes, cfg_.host_cap_bytes);
        if (st != RAD_OK) {
            RAD_WARN("kv tiers: no pinned host memory for %s, the host tier is off",
                     humanb(cfg_.host_cap_bytes).c_str());
            cfg_.host_cap_bytes = 0;
        }
    } else {
        cfg_.host_cap_bytes = 0;
    }

    char buf[512];
    if (!host_on()) {
        if (cfg_.unified_off)
            report_ = "kv tiers: off (unified memory; KV stays resident in shared RAM; "
                      "set --prefix-cache-save to persist prefixes to disk)";
        else
            report_ = "kv tiers: off (no --prefix-cache-mib); a finished conversation's KV stays in "
                      "VRAM until the cache evicts it";
    } else {
        std::snprintf(buf, sizeof buf,
                      "kv tiers: a finished conversation's KV is copied to host memory at once "
                      "(%s, %lld entries, %lld tokens of context) and its VRAM is given up when "
                      "the expert loan or a request wants it; a full host tier drops its least "
                      "recently used entries, the end of a conversation before its start. One "
                      "entry is %s",
                      humanb(arena_.cap_bytes()).c_str(), (long long)arena_.capacity(),
                      (long long)(arena_.capacity() * cfg_.block_tokens),
                      humanb(cfg_.entry_bytes).c_str());
        report_ = buf;
        report_ += "\nkv tiers: cache method " + std::string(method_->name());
        if (cfg_.ckpt_bytes > 0) {
            std::snprintf(buf, sizeof buf,
                          "\nkv tiers: a session's linear state is saved to host memory -- %lld "
                          "snapshot slot(s) of %s -- and a full store retires the least recently "
                          "used",
                          (long long)cfg_.ckpt_slots, humanb(cfg_.ckpt_bytes).c_str());
            report_ += buf;
        }
    }
    return RAD_OK;
}

void IdleTiers::close() {
    std::lock_guard lk(mu_);
    reset();
}

void IdleTiers::reset() {
    recs_.clear();
    sessions_.clear();
    roots_.clear();
    host_lru_.clear();
    wb_q_.clear();
    clean_q_.clear();
    room_.clear();
    wb_stuck_ = false;
    arena_.close();
    cfg_ = Config{};
    report_.clear();
}

std::string IdleTiers::report() const { return report_; }

void IdleTiers::unlist(Rec& r) {
    if (!r.listed) return;
    host_lru_.erase(r.it);
    r.listed = false;
}

/* Host records only: device records, clean or not, are ordered by the prefix cache's LRU (see the
 * one-record rule in the header). */
/* A use: stamps the record and moves a listed (host) one to the back of its list. */
void IdleTiers::touch(const BlockHash& key, Rec& r, uint64_t now_ns) {
    r.used_ns = now_ns;
    if (r.listed) {
        unlist(r);
        relist(key, r);
    }
}

void IdleTiers::relist(const BlockHash& key, Rec& r) {
    if (r.pending || r.tier == KVTier::Device || r.listed) return;
    const LruKey at = method_->exclusive() ? LruKey{ r.left, 0 } : LruKey{ r.used_ns, r.depth };
    r.it = host_lru_.emplace_hint(host_lru_.end(), at, key);
    r.listed = true;
}

bool IdleTiers::wants_copy(const Rec& r) const {
    if (r.pending || r.doomed || r.wb_fails >= 3) return false;
    return host_on() && r.tier == KVTier::Device && r.host_slot < 0 && !r.blocks.empty();
}

void IdleTiers::queue_copy(const BlockHash& key, Rec& r) {
    if (!wants_copy(r) || method_->exclusive()) return;
    /* A fresh entry worth more than the coldest host entry can make room via plan_writeback,
     * even if it was already queued while the tier was stuck. */
    if (wb_stuck_ && !host_lru_.empty() &&
        LruOrder()(host_lru_.begin()->first, LruKey{ r.used_ns, r.depth }))
        wb_stuck_ = false;
    if (r.queued) return;
    wb_q_.push_back(key);
    r.queued = true;
}

void IdleTiers::give_slot(int32_t slot) {
    if (slot < 0) return;
    arena_.free(slot);
    wb_stuck_ = false;
}

void IdleTiers::free_host(Rec& r) {
    give_slot(r.host_slot);
    r.host_slot = -1;
}

void IdleTiers::queue_clean(const BlockHash& key, Rec& r) {
    if (r.clean_q) return;
    clean_q_.push_back(key);
    r.clean_q = true;
}

/* ------------------------------------------------------------------ the linear half */

void IdleTiers::note_snapshot(const BlockHash& key, int32_t slot, int64_t pos) {
    if (slot < 0) return;
    std::lock_guard lk(mu_);
    Rec& r = recs_[key];
    r.ck_slot = slot;
    r.ck_pos = pos;
}

void IdleTiers::release_snapshot(const BlockHash& key) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    r.ck_slot = -1;
    /* A record that only existed for the snapshot goes with it. note_snapshot creates one
     * mid-request; a request that never publishes (a rebased block table, a cancel before the
     * first whole block) would otherwise leave an unreachable empty record. */
    if (!r.pending && r.tier == KVTier::Device && r.blocks.empty() && r.host_slot < 0)
        recs_.erase(it);
}

/* ------------------------------------------------------------------ the cache's notices */

void IdleTiers::note_used(const BlockHash& key, const std::vector<int32_t>& blocks, uint64_t now_ns,
                          int64_t depth) {
    if (!host_on()) return;
    std::lock_guard lk(mu_);
    Rec& r = recs_[key];
    if (r.pending && r.doomed) {
        r.reborn = true;
        r.reborn_blocks = blocks;
        r.reborn_ns = now_ns;
        r.reborn_depth = depth;
        return;
    }
    if (r.tier == KVTier::Device && !r.pending) r.blocks = blocks;
    /* Before touch, which files a host record under it. */
    r.depth = depth;
    /* For a device record this is a timestamp and a hash insert, cheap enough for the publish
     * path. */
    touch(key, r, now_ns);
    queue_copy(key, r);
}

void IdleTiers::note_hits(const BlockHash* keys, int64_t n, uint64_t now_ns) {
    if (!host_on() || !keys || n <= 0) return;
    std::lock_guard lk(mu_);
    for (int64_t i = 0; i < n; ++i) {
        auto it = recs_.find(keys[i]);
        if (it != recs_.end()) touch(keys[i], it->second, now_ns);
    }
}

void IdleTiers::rebound(const BlockHash& key, const std::vector<int32_t>& blocks, uint64_t now_ns,
                        int64_t depth) {
    if (!host_on()) return;
    std::lock_guard lk(mu_);
    Rec& r = recs_[key];
    if (r.pending) return;
    unlist(r);
    free_host(r);
    r.tier = KVTier::Device;
    r.wb_fails = 0;
    r.blocks = blocks;
    r.used_ns = now_ns;
    r.depth = depth;
    queue_copy(key, r);
}

bool IdleTiers::doomed(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it == recs_.end() || it->second.doomed;
}

IdleTiers::Stats IdleTiers::stats() const {
    std::lock_guard lk(mu_);
    Stats s = stats_;
    /* Derived from the arena, clean copies included, so no separate counter can drift. */
    s.host_bytes = arena_.used_slots() * cfg_.entry_bytes;
    return s;
}

/* A chain whose first block has gone can never be hit (see roots_). Called wherever an entry goes
 * for good: forget(), and the sites here that drop an off-device entry and tell the cache. */
void IdleTiers::drop_rooted(const BlockHash& key) {
    /* Taken out whole, not copied: a removal calls this half way through, so it allocates nothing. */
    const auto ro = roots_.extract(key);
    if (ro.empty()) return;
    for (uint64_t id : ro.mapped()) drop_session(id);
}

void IdleTiers::forget(const BlockHash& key) {
    std::lock_guard lk(mu_);
    drop_rooted(key);
    auto it = recs_.find(key);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    if (r.pending) {
        /* Mid-transfer: erasing now would be a use-after-free. report() cleans up. */
        r.doomed = true;
        r.reborn = false;
        r.reborn_blocks.clear();
        return;
    }
    unlist(r);
    free_host(r);
    recs_.erase(it);
}

KVTier IdleTiers::tier_of(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it == recs_.end() ? KVTier::Device : it->second.tier;
}

bool IdleTiers::resident_off_device(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    return !it->second.pending && it->second.tier != KVTier::Device;
}

/* ------------------------------------------------------------------ copy on idle */

bool IdleTiers::writeback_waiting() const {
    std::lock_guard lk(mu_);
    /* Not while nothing can move: an arena full of copies of entries still in VRAM offers nothing
     * to drop, so wait until a slot is freed or a VRAM copy is given up. */
    if (wb_stuck_ && arena_.full()) return false;
    return !wb_q_.empty() && host_on();
}

bool IdleTiers::starved() const {
    std::lock_guard lk(mu_);
    return !room_.empty();
}

/* The method's write-back cursors. Ids are positions in `yielded`. */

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

void IdleTiers::plan_writeback(int64_t max_entries, std::vector<TierJob>* out) {
    if (!host_on() || max_entries <= 0) return;
    std::lock_guard lk(mu_);
    WaitingWalk waiting(*this, max_entries);
    const bool had_room = !room_.empty();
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
    room_.reserve(room_.size() + n);
    const size_t placed = place_copies(jobs, out);
    for (size_t i = 0; i < placed; ++i) waiting.committed[job_of[i]] = 1;
    /* A retry asks for a host victim, so it counts only where the arena has no slot left: with
     * one free the candidate just waits. */
    const bool full = arena_.used_slots() >= arena_.capacity();
    for (uint32_t id : plan_.retry)
        if (id < n && !decided[id]) {
            decided[id] = 1;
            if (full) room_.push_back(waiting.yielded[id].second);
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
    if (had_room && room_.size() > 1 && !method_->exclusive())
        std::sort(room_.begin(), room_.end(),
                  [](const bc::kv_cache::EntryValue& x, const bc::kv_cache::EntryValue& y) {
                      return bc::kv_cache::worth_less(y, x);
                  });
    if (had_room && room_.size() > host_lru_.size()) room_.resize(host_lru_.size());
    /* Pause write-back polling only once nothing more can make room: room is already queued for plan(), no
     * unpinned host entry is left to drop, or nothing waits (a candidate left undecided waits again). */
    bool waits_again = false;
    for (size_t i = 0; i < n; ++i) waits_again = waits_again || !waiting.committed[i];
    if (n > 0 && q.host_free_slots == 0 &&
        (!room_.empty() || host_lru_.empty() || (wb_q_.empty() && !waits_again) || host.saw_pinned))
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

void IdleTiers::take_clean(std::vector<BlockHash>* out) {
    std::lock_guard lk(mu_);
    for (const BlockHash& k : clean_q_) {
        auto it = recs_.find(k);
        if (it == recs_.end()) continue;
        it->second.clean_q = false;
        out->push_back(k);
    }
    clean_q_.clear();
}

bool IdleTiers::no_copy_coming(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    const Rec& r = it->second;
    if (r.pending || r.doomed || r.tier != KVTier::Device || r.host_slot >= 0) return false;
    /* An exclusive method copies an entry when it comes to the front, so one is always coming. */
    if (method_->exclusive()) return false;
    return !r.queued || (wb_stuck_ && room_.empty() && arena_.full());
}

bool IdleTiers::copy_out(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    return it != recs_.end() && it->second.pending && it->second.tier == KVTier::Device;
}

bool IdleTiers::droppable(const BlockHash& key) const {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    const Rec& r = it->second;
    return !r.pending && !r.doomed && r.tier == KVTier::Device && r.host_slot >= 0;
}

void IdleTiers::drop_commit(const BlockHash& key) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return;
    Rec& r = it->second;
    if (r.tier != KVTier::Device) return;
    r.tier = KVTier::Host;
    r.left = ++left_seq_;
    ++stats_.dropped;
    wb_stuck_ = false;       /* a host record is what a capacity drop takes */
    relist(key, r);
}

/* ------------------------------------------------------------------ capacity and expiry */

void IdleTiers::plan(int budget, std::vector<TierJob>* out) {
    if (!host_on() || budget <= 0) return;
    std::lock_guard lk(mu_);
    /* Not one drop per refusal until the arena has room: a queued drop frees its slot only when
     * the engine reports it. */
    /* Room is made only for copies that were retried: no more victims than those, each worth
     * strictly less than the one it makes room for. */
    const int64_t limit = std::min<int64_t>(budget, (int64_t)room_.size());
    if (limit == 0) return;
    HostWalk host(*this);
    bc::kv_cache::WritebackRequest q;
    q.victim_limit = limit;
    q.host_free_slots = arena_.capacity() - arena_.used_slots();
    q.host_only = &host;
    q.wanting_room = &room_;
    plan_.clear();
    method_->plan_writeback(q, plan_);
    out->reserve(out->size() + (size_t)limit);
    int64_t dropped = 0;
    for (uint32_t id : plan_.victims) {
        if (dropped >= limit) break;
        if (id >= host.yielded.size() || !bc::kv_cache::worth_less(host.values[id], room_[(size_t)dropped]))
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
        room_.erase(room_.begin(), room_.begin() + dropped);
    } else {
        room_.clear();
    }
}

void IdleTiers::expired(uint64_t cutoff_ns, size_t max, std::vector<BlockHash>* out) const {
    std::lock_guard lk(mu_);
    /* The list holds no pending record (relist), so every key here can go now. In leaving order (an exclusive
     * method) the walk still stops at the first record in use since the cutoff: one behind it waits for it. */
    for (auto it = host_lru_.begin(); it != host_lru_.end() && out->size() < max; ++it) {
        const auto r = recs_.find(it->second);
        if (r == recs_.end() || r->second.used_ns >= cutoff_ns) break;
        out->push_back(it->second);
    }
}

bool IdleTiers::plan_promote(const BlockHash& key, TierJob* out) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(key);
    if (it == recs_.end()) return false;
    Rec& r = it->second;
    if (r.pending || r.doomed || r.tier != KVTier::Host) return false;

    *out = TierJob{};
    out->kind = TierJob::Kind::ToDevice;
    out->key = key;
    out->host_slot = r.host_slot;
    out->bytes = cfg_.entry_bytes;
    ++stats_.host_hits;
    unlist(r);
    r.pending = true;
    return true;
}

void IdleTiers::report(const TierJob& job, bool ok, uint64_t now_ns) {
    std::lock_guard lk(mu_);
    auto it = recs_.find(job.key);
    if (it == recs_.end()) {
        /* Only the job names a write-back's slot. */
        if (job.kind == TierJob::Kind::WriteBack) give_slot(job.host_slot);
        return;
    }
    Rec& r = it->second;
    r.pending = false;
    /* An unstarted promotion is not a failure: nothing was tried. */
    if (!ok && (job.kind != TierJob::Kind::ToDevice || job.started)) ++stats_.failures;

    /* A record forgotten mid-transfer is finished off here, before the per-kind handling. */
    if (r.doomed) {
        /* The copy has stopped reading its GPU source on every rank (reports follow the fence). */
        if (job.kind == TierJob::Kind::WriteBack && on_source_) on_source_(job.key);
        /* The job's slot may or may not be the record's: a write-back's slot belongs to the job
         * until it reports. Free each distinct slot once. */
        if (job.host_slot >= 0 && job.host_slot != r.host_slot) give_slot(job.host_slot);
        free_host(r);
        if (r.reborn) {
            r.doomed = false;
            r.reborn = false;
            r.wb_fails = 0;
            r.tier = KVTier::Device;
            r.blocks = std::move(r.reborn_blocks);
            r.reborn_blocks.clear();
            r.depth = r.reborn_depth;
            touch(job.key, r, r.reborn_ns);
            queue_copy(job.key, r);
            return;
        }
        recs_.erase(it);
        return;
    }

    switch (job.kind) {
        case TierJob::Kind::WriteBack: {
            if (job.host_slot >= 0) {
                if (ok && r.tier == KVTier::Device && r.host_slot < 0) {
                    r.host_slot = job.host_slot;
                    r.wb_fails = 0;
                    ++stats_.to_host;
                } else {
                    give_slot(job.host_slot);
                    if (!ok && r.wb_fails < 3) ++r.wb_fails;
                }
            } else if (!ok && r.wb_fails < 3) {
                ++r.wb_fails;
            }
            relist(job.key, r);
            /* Clean now: the cache is asked whether the VRAM copy can go. */
            if (r.tier == KVTier::Device && r.host_slot >= 0) queue_clean(job.key, r);
            /* Retry transient failures up to the cap; persistent failures leave the entry in VRAM. */
            queue_copy(job.key, r);
            return;
        }

        case TierJob::Kind::ToDevice:
            if (ok) {
                r.tier = KVTier::Device;
                r.blocks = job.blocks;
                /* The host copy is kept, so the entry is clean on landing. */
                r.host_slot = job.host_slot;
                /* A request is about to hit it. */
                if (now_ns) r.used_ns = now_ns;
                ++stats_.promoted;
                /* An exclusive method keeps the copy as surplus (PrefixCache::surplus_) until a copy needs its slot. */
                if (!method_->exclusive()) queue_clean(job.key, r);
                return;
            }
            if (!job.started) {
                /* Never started: the reservation ran out first. It stays on the host tier. */
                relist(job.key, r);
                return;
            }
            /* A started promotion that failed may have scattered some layers and not others, so
             * the entry is dropped to force a miss, and the cache is told so it stops naming the
             * blocks. */
            if (job.host_slot >= 0 && job.host_slot != r.host_slot) give_slot(job.host_slot);
            free_host(r);
            recs_.erase(it);
            drop_rooted(job.key);
            if (on_drop_) on_drop_(job.key);
            return;

        case TierJob::Kind::DropHost:
            free_host(r);
            ++stats_.host_drops;
            recs_.erase(it);
            drop_rooted(job.key);
            if (on_drop_) on_drop_(job.key);
            return;
    }
}


/* ------------------------------------------------------------------ the session view */

/* Two chains are the same conversation when one is a prefix of the other: blocks are content
 * addressed, so turn N's chain is turn N-1's plus more. */
static bool chain_extends(const std::vector<BlockHash>& shorter,
                          const std::vector<BlockHash>& longer) {
    if (shorter.size() > longer.size()) return false;
    /* Hashes are chained, so the last block decides; it is compared first, and a chain that
     * diverges anywhere rejects in one compare. */
    if (!shorter.empty() && shorter.back() != longer[shorter.size() - 1]) return false;
    for (size_t i = 0; i + 1 < shorter.size(); ++i) if (shorter[i] != longer[i]) return false;
    return true;
}

void IdleTiers::note_session(uint64_t id, const std::vector<BlockHash>& chain, int64_t n_tokens,
                             uint64_t now_ns, const std::string& label, int32_t lora_slot) {
    if (chain.empty()) return;
    std::lock_guard lk(mu_);

    /* A session is a leaf of the prefix trie. Each turn arrives under a new request id, so the
     * candidates are the sessions sharing this root (at most kRootSessions):
     *
     *   - a chain this one extends is no longer a leaf and is absorbed;
     *   - a chain that extends this one means this is not a leaf either (a preempted request
     *     republishing shorter). Several conversations may extend it, so the most recent one is
     *     touched and no row is added. */
    uint64_t first_seen = 0;
    /* A label persists across later turns that send none. */
    std::string kept_label = label;
    bool absorbed = false;
    std::vector<uint64_t>& at_root = roots_[chain[0]];
    for (size_t i = 0; i < at_root.size();) {
        auto it = sessions_.find(at_root[i]);
        if (it == sessions_.end()) { at_root.erase(at_root.begin() + (long)i); continue; }
        if (!chain_extends(it->second.chain, chain)) { ++i; continue; }
        if (first_seen == 0 || it->second.first_seen_ns < first_seen)
            first_seen = it->second.first_seen_ns;
        if (kept_label.empty()) kept_label = it->second.label;
        sessions_.erase(it);
        at_root.erase(at_root.begin() + (long)i);
        absorbed = true;
    }

    if (!absorbed) {
        Session* newest = nullptr;
        for (uint64_t sid : at_root) {
            auto it = sessions_.find(sid);
            if (it == sessions_.end() || !chain_extends(chain, it->second.chain)) continue;
            if (!newest || it->second.last_used_ns > newest->last_used_ns) newest = &it->second;
        }
        if (newest) {
            newest->last_used_ns = now_ns;
            newest->last_lora_slot = lora_slot;
            if (!label.empty()) newest->label = label;
            return;
        }
    }

    Session& s = sessions_[id];
    s.last_used_ns = now_ns;
    s.last_lora_slot = lora_slot;
    s.n_tokens = n_tokens;
    s.first_seen_ns = first_seen ? first_seen : now_ns;
    s.chain = chain;
    s.label = std::move(kept_label);
    at_root.push_back(id);
    /* Rows under one root are pruned only when the root block goes, and a prompt every request
     * shares never goes, so the list grows by a row per request and each insert walks it under
     * the lock the engine threads take. Past kRootSessions the least recently used row is
     * dropped; a row is bookkeeping, so its blocks stay cached. */
    if (at_root.size() > kRootSessions) {
        uint64_t oldest = 0, oldest_ns = ~uint64_t{0};
        for (uint64_t sid : at_root) {
            auto it = sessions_.find(sid);
            if (it != sessions_.end() && it->second.last_used_ns < oldest_ns) {
                oldest_ns = it->second.last_used_ns;
                oldest = sid;
            }
        }
        if (oldest) drop_session(oldest);
    }
}

void IdleTiers::drop_session(uint64_t id) {
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return;
    if (!it->second.chain.empty()) {
        auto ri = roots_.find(it->second.chain[0]);
        if (ri != roots_.end()) {
            std::vector<uint64_t>& v = ri->second;
            v.erase(std::remove(v.begin(), v.end(), id), v.end());
            if (v.empty()) roots_.erase(ri);
        }
    }
    sessions_.erase(it);
}

void IdleTiers::find_sessions(const std::string& label, uint64_t id,
                              std::vector<SessionChain>* out) const {
    out->clear();
    std::lock_guard lk(mu_);
    for (const auto& kv : sessions_) {
        const bool hit = id != 0 ? kv.first == id : (!label.empty() && kv.second.label == label);
        if (!hit) continue;
        SessionChain c;
        c.id = kv.first;
        c.label = kv.second.label;
        c.chain = kv.second.chain;
        out->push_back(std::move(c));
    }
}

void IdleTiers::session_roots(std::vector<BlockHash>* out) const {
    out->clear();
    std::lock_guard lk(mu_);
    out->reserve(roots_.size());
    for (const auto& kv : roots_) out->push_back(kv.first);
}

void IdleTiers::for_each_session_with_root(
        const BlockHash& root,
        const std::function<void(uint64_t, const std::vector<BlockHash>&)>& f) const {
    std::lock_guard lk(mu_);
    auto ro = roots_.find(root);
    if (ro == roots_.end()) return;
    for (uint64_t sid : ro->second) {
        auto it = sessions_.find(sid);
        if (it != sessions_.end()) f(it->first, it->second.chain);
    }
}

int64_t IdleTiers::shared_prefix_blocks(const std::vector<BlockHash>& chain,
                                        const std::vector<uint64_t>& except) const {
    if (chain.empty()) return 0;
    std::lock_guard lk(mu_);
    auto ro = roots_.find(chain[0]);
    if (ro == roots_.end()) return 0;
    int64_t most = 0;
    for (uint64_t sid : ro->second) {
        if (std::find(except.begin(), except.end(), sid) != except.end()) continue;
        auto it = sessions_.find(sid);
        if (it == sessions_.end()) continue;
        const std::vector<BlockHash>& other = it->second.chain;
        size_t n = 0;
        while (n < chain.size() && n < other.size() && chain[n] == other[n]) ++n;
        if ((int64_t)n > most) most = (int64_t)n;
    }
    return most;
}

void IdleTiers::cut_session(uint64_t id, int64_t keep_blocks, int64_t keep_tokens) {
    std::lock_guard lk(mu_);
    if (keep_blocks <= 0) { drop_session(id); return; }
    auto it = sessions_.find(id);
    if (it == sessions_.end()) return;
    Session& s = it->second;
    if ((int64_t)s.chain.size() <= keep_blocks) return;
    s.chain.resize((size_t)keep_blocks);
    s.n_tokens = keep_tokens;
}

int64_t IdleTiers::session_count() const {
    std::lock_guard lk(mu_);
    return (int64_t)sessions_.size();
}

int64_t IdleTiers::sessions_at_root(const BlockHash& root) const {
    std::lock_guard lk(mu_);
    const auto it = roots_.find(root);
    return it == roots_.end() ? 0 : (int64_t)it->second.size();
}

std::vector<IdleTiers::SessionInfo> IdleTiers::sessions(Occupancy* occ) const {
    /* One slice's hold on the lock (YieldingMutex). */
    struct Slice {
        YieldingMutex& m;
        explicit Slice(YieldingMutex& mu) : m(mu) { m.lock_after_others(); }
        ~Slice() { m.unlock(); }
    };
    /* Records per slice: a few microseconds of hash lookups, the longest an engine thread waits. */
    constexpr size_t kSliceRecords = 64;

    std::vector<SessionInfo> out;
    {
        Slice lk(mu_);
        out.reserve(sessions_.size());
        for (const auto& kv : sessions_) {
            SessionInfo si;
            si.id = kv.first;
            si.model = model_;
            si.n_tokens = kv.second.n_tokens;
            si.first_seen_ns = kv.second.first_seen_ns;
            si.label = kv.second.label;
            si.last_used_ns = kv.second.last_used_ns;
            si.last_lora_slot = kv.second.last_lora_slot;
            si.bytes = (int64_t)kv.second.chain.size() * cfg_.entry_bytes;
            out.push_back(std::move(si));
        }
    }
    /* Distinct snapshots reached by the walk, for Occupancy. The store itself is the engine's and
     * is not read from this thread. One per checkpoint interval, so the set stays small. */
    std::unordered_set<BlockHash, BlockHashHash> host_snaps;
    size_t kept = 0;
    for (size_t k = 0; k < out.size(); ++k) {
        SessionInfo& si = out[k];
        /* The histogram is computed, never stored, since blocks move a few at a time. The session
         * is looked up again each slice: in between it may have been absorbed or dropped, and a
         * row that is gone is left out. */
        bool gone = false;
        for (size_t at = 0;;) {
            Slice lk(mu_);
            const auto it = sessions_.find(si.id);
            if (it == sessions_.end()) { gone = true; break; }
            const std::vector<BlockHash>& chain = it->second.chain;
            const size_t end = std::min(chain.size(), at + kSliceRecords);
            for (; at < end; ++at) {
                const BlockHash& h = chain[at];
                auto ri = recs_.find(h);
                if (ri == recs_.end()) { ++si.on_device; continue; }
                const Rec& rr = ri->second;
                if (rr.pending) si.moving = true;
                switch (rr.tier) {
                    case KVTier::Device: ++si.on_device; break;
                    case KVTier::Host:   ++si.on_host;   break;
                }
                /* Snapshots are in host memory whatever tier the blocks are on. */
                if (rr.ck_slot >= 0) {
                    ++si.snapshots;
                    if (occ) host_snaps.insert(h);
                    if (rr.ck_pos > si.resume_tokens) si.resume_tokens = rr.ck_pos;
                }
            }
            if (at >= chain.size()) break;
        }
        if (gone) continue;
        si.snap_bytes = si.snapshots * cfg_.ckpt_bytes;
        if (kept != k) out[kept] = std::move(si);
        ++kept;
    }
    out.resize(kept);
    std::sort(out.begin(), out.end(),
              [](const SessionInfo& a, const SessionInfo& b) {
                  return a.last_used_ns > b.last_used_ns;
              });
    if (occ) {
        Slice lk(mu_);
        occ->host_bytes = arena_.used_slots() * cfg_.entry_bytes +
                          (int64_t)host_snaps.size() * cfg_.ckpt_bytes;
        /* Block arena plus snapshot store, the same scope as `host_bytes`. */
        occ->host_cap_bytes = (host_on() ? cfg_.host_cap_bytes : 0) +
                              cfg_.ckpt_slots * cfg_.ckpt_bytes;
    }
    return out;
}
}  /* namespace rad */

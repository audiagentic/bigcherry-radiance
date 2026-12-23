/* prefix.cpp -- see prefix.h. */
#include "mem/prefix.h"

#include "mem/kvtier.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace rad {

/* ------------------------------------------------------------------ hashing */
/* A 128-bit chained mix, not a cryptographic hash: every entry stores its block's token ids and
 * compares them on a hit, so a collision is a miss, and the hash only needs to keep buckets short.
 *
 * Four independent lanes fold token pairs in position order. Each lane update is a bijection for
 * a fixed pair, so no lane loses earlier bits before the final compression; splitmix64 then gives
 * the two outputs their avalanche. This keeps the serial dependency to one multiply-rotate step
 * per eight tokens instead of two full splitmix steps per token. */
static inline uint64_t mix64(uint64_t x) { return splitmix64(x); }

static inline uint64_t rotl64(uint64_t x, unsigned r) { return (x << r) | (x >> (64 - r)); }

static inline uint64_t lane_update(uint64_t s, uint64_t w, uint64_t add, uint64_t mul,
                                   unsigned rot) {
    return rotl64((s ^ (w + add)) * mul, rot);
}

std::string BlockHash::str() const { return fmt("%016llx%016llx", (unsigned long long)hi,
                                                (unsigned long long)lo); }

BlockHash chain_block_hash(const BlockHash& parent, const int32_t* toks, int32_t n,
                           const MMContentKey* mm, int32_t n_mm, int64_t block_begin) {
    constexpr uint64_t PHI = 0x9e3779b97f4a7c15ull;
    const uint64_t bb = static_cast<uint64_t>(block_begin);
    const uint64_t z = parent.lo ^ rotl64(parent.hi, 27);
    uint64_t s0 = z + 0x243f6a8885a308d3ull + bb;
    uint64_t s1 = parent.hi + 0x13198a2e03707344ull + (bb << 1);
    uint64_t s2 = rotl64(z, 19) ^
                  (static_cast<uint64_t>(static_cast<uint32_t>(n)) * PHI) ^
                  0xa4093822299f31d0ull;
    uint64_t s3 = rotl64(parent.hi ^ 0x082efa98ec4e6c89ull, 43) +
                  bb * 0xc2b2ae3d27d4eb4full;

    uint64_t salt = 0x452821e638d01377ull;
    uint64_t pair_idx = 0;
    auto fold = [&](uint64_t w) {
        salt += PHI;
        switch (pair_idx++ & 3u) {
            case 0: s0 = lane_update(s0, w, salt, 0xbf58476d1ce4e5b9ull, 23); break;
            case 1: s1 = lane_update(s1, w, salt, 0x94d049bb133111ebull, 41); break;
            case 2: s2 = lane_update(s2, w, salt, 0xff51afd7ed558ccdull, 31); break;
            default: s3 = lane_update(s3, w, salt, 0xc4ceb9fe1a85ec53ull, 53); break;
        }
    };
    auto pack = [&](int32_t i) -> uint64_t {
        const uint64_t lo = static_cast<uint32_t>(toks[i]);
        const uint64_t hi = i + 1 < n ? static_cast<uint32_t>(toks[i + 1]) : 0;
        return lo | (hi << 32);
    };

    int32_t i = 0;
    for (; n - i >= 8; i += 8) {
        salt += PHI;
        s0 = lane_update(s0, pack(i), salt, 0xbf58476d1ce4e5b9ull, 23);
        salt += PHI;
        s1 = lane_update(s1, pack(i + 2), salt, 0x94d049bb133111ebull, 41);
        salt += PHI;
        s2 = lane_update(s2, pack(i + 4), salt, 0xff51afd7ed558ccdull, 31);
        salt += PHI;
        s3 = lane_update(s3, pack(i + 6), salt, 0xc4ceb9fe1a85ec53ull, 53);
        pair_idx += 4;
    }
    for (; i < n; i += 2) fold(pack(i));

    /* Fold in overlapping multimodal spans by content hash plus offsets, so different images
     * behind identical placeholder ids never alias (spec §11). */
    const int64_t lo_pos = block_begin, hi_pos = block_begin + n;
    for (int32_t j = 0; j < n_mm; ++j) {
        const MMContentKey& m = mm[j];
        if (m.tok_end <= lo_pos || m.tok_begin >= hi_pos) continue;
        uint64_t w = m.hash + 0x4d4d000000000000ull;
        w ^= static_cast<uint64_t>(m.tok_begin - lo_pos) * 0xbf58476d1ce4e5b9ull;
        w = rotl64(w, 29);
        w ^= static_cast<uint64_t>(m.tok_end - lo_pos) * 0x94d049bb133111ebull;
        fold(w);
    }

    BlockHash h;
    const uint64_t a = (s0 ^ rotl64(s1, 17)) + (s2 ^ rotl64(s3, 41));
    const uint64_t b = (s3 ^ rotl64(s2, 29)) + (s1 ^ rotl64(s0, 53));
    h.lo = mix64(a ^ bb);
    h.hi = mix64(b ^ (static_cast<uint64_t>(static_cast<uint32_t>(n)) << 32) ^ pair_idx);
    /* Never let a block hash to zero: a zeroed BlockHash is the chain root and must be unique. */
    if (!h.valid()) h.lo = 1;
    return h;
}

/* ------------------------------------------------------------------ retention policies */

void GeometricBackoff::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    keep->clear();
    if (pos.empty()) return;
    const int64_t tip = pos.back();
    std::vector<char> mark(pos.size(), 0);
    mark.back() = 1;                          /* the tip is always kept */
    for (int64_t s = interval_;; s *= 2) {
        const int64_t b = tip / s;
        for (int64_t j = b > 0 ? b - 1 : 0; j <= b; ++j) {
            const auto it = std::lower_bound(pos.begin(), pos.end(), j * s);
            if (it != pos.end() && *it < (j + 1) * s) mark[(size_t)(it - pos.begin())] = 1;
        }
        /* At this scale every position is in bucket 0, and so at every larger one. */
        if (b == 0 || s > INT64_MAX / 4) break;
    }
    for (size_t i = 0; i < pos.size(); ++i) if (mark[i]) keep->push_back(pos[i]);
}

void KeepTipOnly::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    keep->clear();
    if (pos.empty()) return;
    const int64_t tip = pos.back();
    if (floor_ > 0) {
        const auto it = std::upper_bound(pos.begin(), pos.end(), tip - floor_);
        if (it != pos.begin()) keep->push_back(*(it - 1));
    }
    keep->push_back(tip);
}

void KeepAll::select(const std::vector<int64_t>& pos, std::vector<int64_t>* keep) const {
    *keep = pos;
}

/* A session's tip is usually a prompt's tail between two interval checkpoints, so each step also
 * counts the ladder with a tail half an interval on as its tip. */
int64_t CheckpointPolicy::held(int64_t ctx, int64_t interval) const {
    if (interval <= 0 || ctx < interval) return 1;
    std::vector<int64_t> kept, keep;
    size_t most = 0;
    for (int64_t p = interval; p <= ctx; p += interval) {
        kept.push_back(p);
        select(kept, &keep);
        std::sort(keep.begin(), keep.end());
        kept.swap(keep);
        most = std::max(most, kept.size());
        if (p + interval / 2 <= ctx) {
            std::vector<int64_t> tipped = kept;
            tipped.push_back(p + interval / 2);
            select(tipped, &keep);
            most = std::max(most, keep.size());
        }
    }
    return (int64_t)most;
}

int64_t KeepAll::held(int64_t ctx, int64_t interval) const {
    return interval > 0 && ctx >= interval ? ctx / interval : 1;
}

std::unique_ptr<CheckpointPolicy> make_checkpoint_policy(const std::string& name,
                                                         int64_t interval) {
    if (name == "tip-only") return std::make_unique<KeepTipOnly>();
    if (name == "keep-all") return std::make_unique<KeepAll>();
    return std::make_unique<GeometricBackoff>(interval);
}

CheckpointSlots checkpoint_slots_auto(const CheckpointPolicy& policy, int64_t max_seqs,
                                      int64_t ctx, int64_t interval, int64_t slot_bytes,
                                      int64_t share_bytes, int64_t room_bytes) {
    CheckpointSlots c;
    c.per_seq = policy.held(ctx, interval) + 1;
    c.want = checkpoint_slots_want(policy, max_seqs, ctx, interval);
    if (slot_bytes <= 0) return c;
    const int64_t share = std::max<int64_t>(share_bytes, 0) / slot_bytes;
    const int64_t room = std::max<int64_t>(room_bytes, 0) / slot_bytes;
    c.slots = std::min(c.want, std::max(share, std::min(c.want, kCheckpointSlotsFloor)));
    if (c.slots < c.want) c.bound = CheckpointSlots::Bound::Share;
    if (room < c.slots) {
        c.slots = room;
        c.bound = CheckpointSlots::Bound::Room;
    }
    return c;
}

int64_t checkpoint_slots_want(const CheckpointPolicy& policy, int64_t max_seqs, int64_t ctx,
                              int64_t interval) {
    const int64_t per = policy.held(ctx, interval) + 1;
    const int64_t seqs = std::max<int64_t>(max_seqs, 1);
    return seqs > INT64_MAX / per ? INT64_MAX : seqs * per;
}

int64_t host_reserve_for_floor(int64_t need_bytes, int64_t room_bytes, int64_t margin_bytes) {
    if (need_bytes <= 0 || margin_bytes <= 0 || room_bytes >= need_bytes) return margin_bytes;
    /* Whole MiB, the unit --host-headroom-mib takes, and the shortfall rounding up: the reserve
     * gives back at least what the floor asked for, so the store is never a byte short of it. */
    const int64_t mib = (int64_t)1 << 20;
    const int64_t shortfall = (need_bytes - room_bytes + mib - 1) / mib;
    const int64_t margin = margin_bytes / mib;
    const int64_t keep = margin - shortfall;
    return std::min(margin, std::max(kHostReserveFloor / mib, keep)) * mib;
}

/* ------------------------------------------------------------------ configure */

int PrefixCache::configure(const Config& cfg, KVManager* kv, int64_t checkpoint_interval) {
    cursor_ = lru_.end();
    clean_front_ = 0;
    kv_ = kv;
    enabled_ = false;
    has_linear_ = false;
    block_size_ = 0;
    interval_ = 0;
    groups_.clear();
    per_.clear();
    entry_groups_.clear();
    map_.clear(); lru_.clear();
    surplus_.clear();
    ck_by_prefix_.clear(); ck_by_session_.clear(); ck_positions_.clear();
    /* set_policy() may override this afterwards. */
    policy_ = make_checkpoint_policy(cfg.checkpoint_policy, checkpoint_interval);
    policy_->set_floor(drafter_floor_);
    report_.clear();

    if (!kv) return RAD_E_INVAL;
    if (!cfg.prefix_cache) {
        report_ = "prefix cache: disabled by --no-prefix-cache\n";
        return RAD_OK;
    }

    /* Every paged group but a windowed one is cached. An entry covers the lcm of their block
     * sizes and holds lcm / B blocks of a group with B-token blocks, so a hit ends on a block of
     * every group, which adopt() needs. The chunk quantum is a multiple of every paged group's
     * block (core/sched/geometry.cpp), so the lcm divides every checkpoint position. */
    for (const auto& p : kv->plans()) {
        if (p.stateful()) has_linear_ = true;
        if (p.paged() && p.kind != RAD_KV_WINDOW && p.block_size > 0)
            block_size_ = block_size_ > 0 ? std::lcm(block_size_, p.block_size) : p.block_size;
    }
    /* With only windowed groups, nothing is indexed and a hit is a window snapshot alone, keyed
     * on the chain at the first group's block. */
    if (block_size_ == 0) {
        for (const auto& p : kv->plans()) if (p.paged()) { block_size_ = p.block_size; break; }
    }
    if (block_size_ <= 0) {
        report_ = "prefix cache: no paged KV group to cache; disabled\n";
        RAD_WARN("%s", report_.c_str());
        return RAD_OK;
    }
    std::string skipped, split;
    for (const auto& p : kv->plans()) {
        if (!p.paged()) continue;
        /* A window group is not prefix-cached. Its blocks below the window are recycled, adopt()
         * would overfill a table capped at window_blocks, and a hit does not set first_block_pos.
         * A checkpoint slot can carry a trunk's window instead (KVManager::has_window_snapshot);
         * a drafter or a windowed layer without one starts its cache where the hit ended. */
        if (p.kind == RAD_KV_WINDOW) {
            skipped += fmt("  group '%s' is windowed (%lld blocks): not cached%s\n",
                           p.name.c_str(), (long long)p.window_blocks,
                           p.win_snap ? "; a checkpoint slot carries its window" : "");
            continue;
        }
        groups_.push_back(p.index);
        per_.push_back((int32_t)(block_size_ / p.block_size));
        for (int64_t k = 0; k < block_size_ / p.block_size; ++k) entry_groups_.push_back(p.index);
        if (p.block_size != block_size_)
            split += fmt("  group '%s' block %lld: %lld blocks an entry\n", p.name.c_str(),
                         (long long)p.block_size, (long long)(block_size_ / p.block_size));
    }

    /* An entry can be demoted only when the host tier can hold every group in it. A streamed
     * group's rows are its pinned mirror, addressed by the block id the sequence used, so an entry
     * holding one stays in VRAM and is evicted whole (docs/KV-STREAMING.md §4.1). */
    demotable_ = true;
    for (int32_t g : groups_) {
        const KVGroupPlan* p = kv->plan(g);
        if (p && p->streamed()) demotable_ = false;
    }

    interval_ = checkpoint_interval;
    /* A window snapshot is state too: a hit is reusable only at a checkpoint, whose slot carries
     * the window behind it (KVManager::has_window_snapshot). */
    if (kv->has_window_snapshot() && interval_ > 0) has_linear_ = true;
    if (has_linear_) {
        if (interval_ <= 0) {
            RAD_ERR("checkpoint_interval is %lld but the model has linear-attention state, which "
                    "needs a checkpoint for a hit to be usable", (long long)interval_);
            return RAD_E_INVAL;
        }
        if (interval_ % block_size_ != 0) {
            /* A checkpoint is found by the chained hash at its position, which exists only on
             * block boundaries, so an interval off the block grid would never hit. */
            RAD_ERR("the checkpoint interval resolves to %lld (from --checkpoint-interval %lld, "
                    "rounded up to the chunk quantum), which is not a multiple of the cache's "
                    "%lld-token entry, so no checkpoint would ever hit (spec §7.3)",
                    (long long)interval_, (long long)cfg.checkpoint_interval,
                    (long long)block_size_);
            return RAD_E_INVAL;
        }
    }

    enabled_ = true;
    report_ = fmt("prefix cache: %zu paged group(s) in %lld-token entries; checkpoints "
                  "every %lld tokens (%lld slots of %s a rank%s%s, pinned host memory), "
                  "retention '%s'\n",
                  groups_.size(), (long long)block_size_,
                  (long long)(has_linear_ ? interval_ : 0),
                  (long long)kv->checkpoint_slots(), humanb(kv->checkpoint_bytes()).c_str(),
                  kv->checkpoint_dtype() ? ", f32 state as " : "",
                  kv->checkpoint_dtype() ? rad_dtype_name(kv->checkpoint_dtype()) : "",
                  policy_->name());
    report_ += split;
    report_ += skipped;
    if (!demotable_) {
        /* Stated whether or not a host tier is configured. */
        report_ += "  a streamed group is cached, so no entry can be demoted to the host tier: a "
                   "streamed group's rows are its pinned mirror, addressed by block id\n";
    }
    return RAD_OK;
}

void PrefixCache::set_policy(std::unique_ptr<CheckpointPolicy> p) {
    if (p) policy_ = std::move(p);
    if (policy_) policy_->set_floor(drafter_floor_);
}

void PrefixCache::set_drafter_floor(int64_t tokens) {
    drafter_floor_ = tokens > 0 ? tokens : 0;
    if (policy_) policy_->set_floor(drafter_floor_);
}

std::string PrefixCache::report() const { return report_; }

/* ------------------------------------------------------------------ full attention */

std::vector<BlockHash> PrefixCache::chain_all(const std::vector<int32_t>& tokens,
                                              const std::vector<MMContentKey>& mm,
                                              int64_t n_blocks) const {
    std::vector<BlockHash> hs;
    hs.reserve((size_t)n_blocks);
    BlockHash parent;
    for (int64_t b = 0; b < n_blocks; ++b) {
        parent = chain_block_hash(parent, tokens.data() + b * block_size_, (int32_t)block_size_,
                                  mm.data(), (int32_t)mm.size(), b * block_size_);
        hs.push_back(parent);
    }
    return hs;
}

/* A snapshot is on the chain when its key equals the chain hash at its position. Probe the
 * positions that hold snapshots, deepest first, and stop at the first chain match: positions are
 * few (the checkpoint interval's multiples and prompt tails) beside either the snapshot count or
 * a long chain's blocks, and the resumed snapshot is normally at or near the limit. */
std::unordered_map<BlockHash, PrefixCache::Ckpt, BlockHashHash>::iterator
PrefixCache::deepest_ckpt(const std::vector<BlockHash>& hs, int64_t limit) const {
    if (block_size_ <= 0 || limit <= 0 || hs.empty() || ck_positions_.empty())
        return ck_by_prefix_.end();
    const int64_t max_pos = std::min(limit, (int64_t)hs.size() * block_size_);
    for (auto pit = ck_positions_.upper_bound(max_pos); pit != ck_positions_.begin();) {
        --pit;
        const int64_t pos = pit->first;
        if (pos <= 0 || pos % block_size_ != 0) continue;
        auto it = ck_by_prefix_.find(hs[(size_t)(pos / block_size_ - 1)]);
        if (it == ck_by_prefix_.end()) continue;
        const Ckpt& c = it->second;
        if (!c.doomed && c.valid && c.slot >= 0 && c.pos == pos && (!kv_ || kv_->checkpoint_held(c.slot)))
            return it;
    }
    return ck_by_prefix_.end();
}

void PrefixCache::touch(Entry& e, uint64_t now_ns) const {
    if (!e.in_lru) return;
    lru_to_back(e);
    e.used_ns = now_ns;
}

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

void PrefixCache::touch(const BlockHash& h, uint64_t now_ns) const {
    auto it = map_.find(h);
    if (it != map_.end()) touch(it->second, now_ns);
}

CacheHit PrefixCache::lookup(const std::vector<int32_t>& tokens,
                             const std::vector<MMContentKey>& mm,
                             std::vector<std::vector<int32_t>>* blocks_out,
                             const HitCap* cap, uint64_t session) const {
    CacheHit hit;
    if (blocks_out) { blocks_out->assign(groups_.size(), {}); }
    if (!enabled_ || tokens.empty()) return hit;
    ++stats_.lookups;

    const int64_t n_full = (int64_t)tokens.size() / block_size_;
    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    int64_t matched = 0;
    bool departed = false;              /* the prompt goes on where nothing is cached */
    /* Entries are node-stable in the map and lookup inserts nothing, so retain the matched ones:
     * the LRU touch and block copy below would otherwise re-find every block of a long hit. */
    std::vector<Entry*> matched_entries;
    matched_entries.reserve((size_t)std::min<int64_t>(n_full, 256));
    for (; matched < n_full; ++matched) {
        auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end()) { departed = true; break; }
        /* An off-device entry is not a hit: demotion released its blocks and its recorded ids now
         * belong to other sequences. The prefix stops here (also while a promotion is in flight);
         * the caller may promote and look up again (restorable_from). */
        if (!it->second.in_lru) break;
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
        matched_entries.push_back(&it->second);
    }

    if (departed && matched > 0 && matched_entries[(size_t)matched - 1]->n_children >= 2)
        hit.branch_at = (int32_t)(matched * block_size_);

    /* Back a full hit off by one entry so one token remains to compute a logit from. */
    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;

    auto deepest = [&](int64_t limit) { return deepest_ckpt(hs, limit); };
    /* Tokens a hit of `m` blocks lets a sequence skip: all of them, or with recurrent state only
     * up to the deepest checkpoint (Scheduler::admit_one resumes there). */
    auto reusable = [&](int64_t m) -> int64_t {
        if (!has_linear_) return m * block_size_;
        const auto b = deepest(m * block_size_);
        return b == ck_by_prefix_.end() ? 0 : b->second.pos;
    };
    if (cap && matched > cap->tokens / block_size_) {
        const int64_t whole = reusable(matched);
        if (whole > cap->tokens) {
            const int64_t m = cap->tokens > 0 ? cap->tokens / block_size_ : 0;
            const int64_t lost = whole - reusable(m);
            if (lost <= cap->max_give_back) {
                matched = m;
                hit.given_back = (int32_t)lost;
            }
        }
    }

    const uint64_t now = rad_mono_ns();
    /* Deepest first, so the chain's first block is the most recent: under pressure a conversation
     * loses its end before its start, and what is left still hits. */
    for (int64_t b = matched - 1; b >= 0; --b) touch(*matched_entries[(size_t)b], now);
    if (blocks_out)
        for (int64_t b = 0; b < matched; ++b) {
            const Entry& e = *matched_entries[(size_t)b];
            for (size_t k = 0, g = 0; g < groups_.size(); ++g)
                for (int32_t j = 0; j < per_[g]; ++j, ++k)
                    (*blocks_out)[g].push_back(e.blocks[k]);
        }
    /* A hit is a use for the tiers' idle clock too; otherwise a prefix hit every turn, or one just
     * promoted for this lookup, would look idle since its publish. */
    if (tiers_ && matched > 0) tiers_->note_hits(hs.data(), matched, now);
    hit.n_attn_tokens = (int32_t)(matched * block_size_);
    stats_.block_hits += matched;
    stats_.block_misses += n_full - matched;

    /* ---- the split: how far the linear state can be reused ----
     * Recurrent state is reusable only at the deepest snapshot at or below n_attn_tokens; the
     * scheduler resumes there (Scheduler::admit_one) and recomputes the tokens in between. */
    if (!has_linear_) {
        hit.n_linear_tokens = hit.n_attn_tokens;
        return hit;
    }
    const auto best = deepest(hit.n_attn_tokens);
    if (best == ck_by_prefix_.end()) {
        ++stats_.ckpt_misses;
        return hit;
    }
    hit.n_linear_tokens = (int32_t)best->second.pos;
    hit.checkpoint_slot = best->second.slot;
    best->second.used = best->second.resumed = ++clock_;
    best->second.used_ns = now;
    handed_.push_back(best->first);
    ++stats_.ckpt_hits;
    if (session != 0) take_over(session, hs, hit.n_attn_tokens);
    return hit;
}

CacheHit PrefixCache::probe_hit(const std::vector<int32_t>& tokens,
                                const std::vector<MMContentKey>& mm,
                                const HitCap* cap, bool include_host) const {
    CacheHit hit;
    if (!enabled_ || tokens.empty()) return hit;

    const int64_t n_full = (int64_t)tokens.size() / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    int64_t matched = 0;
    bool departed = false;
    const Entry* last_entry = nullptr;
    for (; matched < n_full; ++matched) {
        auto it = map_.find(hs[(size_t)matched]);
        if (it == map_.end()) { departed = true; break; }
        if (!it->second.in_lru) {
            /* A host-only entry is still a hit for a read-only coverage probe: restore() would
             * bring it back before lookup() in admission. Keep it out of the default probe, whose
             * callers act on VRAM-resident chains. */
            if (!include_host || !tiers_ || !tiers_->host_on() ||
                !tiers_->resident_off_device(hs[(size_t)matched]))
                break;
        }
        if (!same_tokens(it->second, tokens.data() + matched * block_size_)) break;
        last_entry = &it->second;
    }

    if (departed && matched > 0 && last_entry && last_entry->n_children >= 2)
        hit.branch_at = (int32_t)(matched * block_size_);

    if (matched * block_size_ >= (int64_t)tokens.size() && matched > 0) --matched;

    auto reusable = [&](int64_t m) -> int64_t {
        if (!has_linear_) return m * block_size_;
        const auto b = deepest_ckpt(hs, m * block_size_);
        return b == ck_by_prefix_.end() ? 0 : b->second.pos;
    };
    if (cap && matched > cap->tokens / block_size_) {
        const int64_t whole = reusable(matched);
        if (whole > cap->tokens) {
            const int64_t m = cap->tokens > 0 ? cap->tokens / block_size_ : 0;
            const int64_t lost = whole - reusable(m);
            if (lost <= cap->max_give_back) {
                matched = m;
                hit.given_back = (int32_t)lost;
            }
        }
    }

    hit.n_attn_tokens = (int32_t)(matched * block_size_);
    if (!has_linear_) {
        hit.n_linear_tokens = hit.n_attn_tokens;
        return hit;
    }
    const auto best = deepest_ckpt(hs, hit.n_attn_tokens);
    if (best == ck_by_prefix_.end()) return hit;
    hit.n_linear_tokens = (int32_t)best->second.pos;
    hit.checkpoint_slot = best->second.slot;
    return hit;
}

bool PrefixCache::retain_entry(const std::vector<std::vector<int32_t>>& bt, int64_t b,
                               std::vector<int32_t>* out) {
    out->assign(entry_groups_.size(), -1);
    size_t k = 0;
    for (size_t g = 0; g < groups_.size(); ++g)
        for (int32_t j = 0; j < per_[g]; ++j, ++k) {
            const int32_t blk = bt[g][(size_t)(b * per_[g] + j)];
            if (kv_->retain_block(groups_[g], blk) >= 0) { (*out)[k] = blk; continue; }
            /* Unwind exactly what was retained: anything else leaks a block or frees one under a
             * live sequence. */
            for (size_t i = 0; i < k; ++i) kv_->release_block(entry_groups_[i], (*out)[i]);
            out->clear();
            return false;
        }
    return true;
}

int PrefixCache::insert(uint64_t session,
                        const std::vector<int32_t>& tokens,
                        const std::vector<MMContentKey>& mm,
                        const std::vector<std::vector<int32_t>>& blocks,
                        int64_t n_tokens, const std::string& label, int32_t lora_slot,
                        int64_t counted_tokens) {
    if (!enabled_) return RAD_OK;
    if (blocks.size() != groups_.size()) return RAD_E_INVAL;
    if (n_tokens > (int64_t)tokens.size()) return RAD_E_INVAL;
    if (!early_owned_.empty() || !early_live_.empty()) early_join(session);

    const int64_t n_full = n_tokens / block_size_;
    if (n_full <= 0) return RAD_OK;
    for (size_t g = 0; g < blocks.size(); ++g)
        if ((int64_t)blocks[g].size() < n_full * per_[g]) return RAD_E_INVAL;

    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    const uint64_t now = rad_mono_ns();
    /* The chain's entries, retained as the loop finds or makes them: map nodes are stable
     * across inserts, so the touch and tier passes below need no second and third find per
     * block of a long publish. */
    std::vector<Entry*> entries;
    entries.reserve((size_t)std::min<int64_t>(n_full, 256));
    for (int64_t b = 0; b < n_full; ++b) {
        const BlockHash& h = hs[(size_t)b];
        auto it = map_.find(h);
        /* With snapshots (recurrent state or a sliding window) an existing entry keeps the bytes
         * it was published with, wherever it is held: a snapshot deeper in the chain was computed
         * from them, and a recompute in another step shape can round the KV differently. The
         * recomputed blocks go with the request's sequence; a later hit restores the tier copy. */
        if (it != map_.end() && (it->second.in_lru || has_linear_)) {
            entries.push_back(&it->second);
            continue;   /* touched below */
        }
        if (it != map_.end()) {
            /* Without snapshots, an off-device entry this request recomputed (a restore that did
             * not fit, or a chain cut short): its blocks become the entry's device copy and the
             * tier copy goes (IdleTiers::rebound). An entry with a promotion in flight is left
             * alone. */
            entries.push_back(&it->second);
            if (!tiers_ || !tiers_->resident_off_device(h)) continue;
            std::vector<int32_t> mine;
            if (!retain_entry(blocks, b, &mine)) return RAD_E_STATE;
            Entry& e = it->second;
            e.blocks = std::move(mine);
            e.used_ns = now;
            lru_push(h, e);
            tiers_->rebound(h, e.blocks, now, b);
            continue;
        }

        Entry e;
        if (!retain_entry(blocks, b, &e.blocks)) return RAD_E_STATE;
        e.tokens.assign(tokens.begin() + b * block_size_,
                        tokens.begin() + (b + 1) * block_size_);
        e.used_ns = now;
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
        auto ins = map_.emplace(h, std::move(e));
        lru_push(h, ins.first->second);
        entries.push_back(&ins.first->second);
        if (b > 0) {
            Entry* p = entries[(size_t)b - 1];
            if (p->n_children < 255) ++p->n_children;
            link(h, ins.first->second, hs[(size_t)b - 1]);
        }
    }
    /* Deepest first, as in lookup: the first block ends most recent. */
    for (int64_t b = n_full - 1; b >= 0; --b) touch(*entries[(size_t)b], now);

    /* The tiers learn the chain only here: insert() is the one call that knows a chain was
     * completed, and the only place every entry's block ids are in hand.
     *
     * The ids come from the map, not from `blocks`. For an entry that already existed the loop
     * above kept the cache's blocks, and `blocks` belongs to a sequence about to be freed; the
     * tiers would copy from blocks reassigned to another sequence. */
    if (tiers_ && demotable_) {
        for (int64_t b = 0; b < n_full; ++b) {
            /* Another request's, still publishing early: the tiers learn it when that one ends (early_join). */
            if (entries[(size_t)b]->unlisted) continue;
            tiers_->note_used(hs[(size_t)b], entries[(size_t)b]->blocks, now, b);
        }
    }
    /* The session index names no blocks, so it is kept with or without a host copy. */
    if (tiers_) tiers_->note_session(session, hs, n_tokens, now, label, lora_slot);

    take_over(session, hs, n_full * block_size_);
    return RAD_OK;
}

/* ------------------------------------------------------------------ a handoff's parcel */

void PrefixCache::absent(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm,
                         int64_t n_entries, std::vector<int64_t>* out) const {
    out->clear();
    if (!enabled_ || block_size_ <= 0) return;
    n_entries = std::min(n_entries, (int64_t)tokens.size() / block_size_);
    if (n_entries <= 0) return;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_entries);
    for (int64_t b = 0; b < n_entries; ++b)
        if (map_.find(hs[(size_t)b]) == map_.end()) out->push_back(b);
}

int64_t PrefixCache::import_entries(const std::vector<int32_t>& tokens,
                                    const std::vector<MMContentKey>& mm,
                                    const std::vector<int64_t>& at,
                                    const std::vector<std::vector<int32_t>>& blocks) {
    auto give_back = [&](const std::vector<int32_t>& ids) {
        if (!kv_) return;
        for (size_t k = 0; k < entry_groups_.size() && k < ids.size(); ++k)
            if (ids[k] >= 0) kv_->release_block(entry_groups_[k], ids[k]);
    };
    auto give_back_all = [&]() {
        for (const auto& ids : blocks) give_back(ids);
    };
    if (!enabled_ || block_size_ <= 0 || at.empty() || at.size() != blocks.size()) {
        give_back_all();
        return 0;
    }
    const int64_t max_entries = (int64_t)tokens.size() / block_size_;
    int64_t max_b = -1;
    for (int64_t b : at) {
        if (b < 0 || b >= max_entries) {
            give_back_all();
            return 0;
        }
        if (b > max_b) max_b = b;
    }
    const int64_t n_chain = max_b + 1;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_chain);
    const uint64_t now = rad_mono_ns();
    int64_t took = 0;
    std::vector<Entry*> made;
    made.reserve(at.size());
    for (size_t i = 0; i < at.size(); ++i) {
        const int64_t b = at[i];
        const std::vector<int32_t>& ids = blocks[i];
        if (ids.empty()) continue;                      /* a job the transfer did not finish */
        bool whole = b >= 0 && b < n_chain && ids.size() == entry_groups_.size();
        for (size_t k = 0; whole && k < ids.size(); ++k) whole = ids[k] >= 0;
        if (!whole || map_.find(hs[(size_t)b]) != map_.end()) { give_back(ids); continue; }
        Entry e;
        e.blocks = ids;
        /* The reservation's reference becomes the cache's, as in rebind(). */
        for (size_t k = 0; k < entry_groups_.size(); ++k)
            kv_->cache_reserved_block(entry_groups_[k], ids[k]);
        e.tokens.assign(tokens.begin() + b * block_size_, tokens.begin() + (b + 1) * block_size_);
        e.used_ns = now;
        lru_.push_back(hs[(size_t)b]);
        e.lru = std::prev(lru_.end());
        e.in_lru = true;
        auto ins = map_.emplace(hs[(size_t)b], std::move(e));
        made.push_back(&ins.first->second);
        if (b > 0) {
            auto p = map_.find(hs[(size_t)b - 1]);
            if (p != map_.end() && p->second.n_children < 255) ++p->second.n_children;
        }
        ++took;
    }
    /* Deepest first, as a publish leaves a chain: its first block ends most recent. */
    for (size_t i = made.size(); i-- > 0;) touch(*made[i], now);
    return took;
}

int64_t PrefixCache::probe(const std::vector<int32_t>& tokens,
                           const std::vector<MMContentKey>& mm, int64_t upto,
                           int64_t* held) const {
    if (held) *held = 0;
    if (!enabled_ || block_size_ <= 0 || tokens.empty()) return 0;
    /* One token is always computed, as in lookup. */
    const int64_t n_full = std::min(upto, (int64_t)tokens.size() - 1) / block_size_;
    if (n_full <= 0) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    int64_t m = 0;
    for (; m < n_full; ++m) {
        auto it = map_.find(hs[(size_t)m]);
        if (it == map_.end() || !same_tokens(it->second, tokens.data() + m * block_size_)) break;
    }
    if (held) *held = m * block_size_;
    if (!has_linear_) return m * block_size_;
    const auto best = deepest_ckpt(hs, m * block_size_);
    return best == ck_by_prefix_.end() ? 0 : best->second.pos;
}

int64_t PrefixCache::evict_for(const std::vector<int32_t>& tokens,
                               const std::vector<MMContentKey>& mm, int64_t n_entries) {
    if (!enabled_ || n_entries <= 0 || block_size_ <= 0) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, (int64_t)tokens.size() / block_size_);
    const uint64_t now = rad_mono_ns();
    /* Deepest first, as a lookup leaves a chain: its first block ends most recent. */
    for (size_t b = hs.size(); b-- > 0;) touch(hs[b], now);
    return evict_lru(n_entries);
}

bool PrefixCache::has_checkpoint(const BlockHash& prefix) const {
    auto it = ck_by_prefix_.find(prefix);
    return it != ck_by_prefix_.end() && it->second.valid && it->second.slot >= 0;
}

BlockHash PrefixCache::prefix_key(const std::vector<int32_t>& tokens,
                                  const std::vector<MMContentKey>& mm, int64_t pos) const {
    BlockHash h{};
    if (block_size_ <= 0 || pos <= 0) return h;
    const int64_t n = std::min(pos, (int64_t)tokens.size()) / block_size_;
    for (int64_t b = 0; b < n; ++b)
        h = chain_block_hash(h, tokens.data() + b * block_size_, (int32_t)block_size_,
                             mm.data(), (int32_t)mm.size(), b * block_size_);
    return h;
}

void PrefixCache::take_over(uint64_t session, const std::vector<BlockHash>& hs,
                            int64_t upto) const {
    if (block_size_ <= 0 || upto <= 0 || hs.empty() || ck_positions_.empty()) return;
    const int64_t max_pos = std::min(upto, (int64_t)hs.size() * block_size_);
    /* Only the snapshot whose key is the chain hash at its position is on this chain; probe the
     * positions that hold snapshots instead of walking every snapshot of every session. */
    for (auto pit = ck_positions_.begin(); pit != ck_positions_.upper_bound(max_pos); ++pit) {
        const int64_t pos = pit->first;
        if (pos <= 0 || pos % block_size_ != 0) continue;
        auto it = ck_by_prefix_.find(hs[(size_t)(pos / block_size_ - 1)]);
        if (it == ck_by_prefix_.end()) continue;
        Ckpt& c = it->second;
        if (c.doomed || c.session == session || c.pos != pos) continue;
        auto old = ck_by_session_.find(c.session);
        if (old != ck_by_session_.end()) {
            old->second.erase(std::remove(old->second.begin(), old->second.end(), it->first),
                              old->second.end());
            if (old->second.empty()) ck_by_session_.erase(old);
        }
        c.session = session;
        ck_by_session_[session].push_back(it->first);
    }
}


/* ------------------------------------------------------------------ idle session tiers */

std::vector<BlockHash> PrefixCache::restorable_from(const std::vector<int32_t>& tokens,
                                                    const std::vector<MMContentKey>& mm,
                                                    int64_t fit, bool* cut,
                                                    std::vector<int64_t>* at_out) const {
    std::vector<BlockHash> out;
    if (cut) *cut = false;
    if (at_out) at_out->clear();   /* BC_RSC26_HOST_TOKENS_AT_DEF */
    if (!enabled_ || !tiers_ || tokens.empty()) return out;

    /* Only blocks a hit can use: one token must remain, so a prompt ending on a block boundary
     * never reuses its last block (lookup backs off by one). */
    const int64_t n_full = ((int64_t)tokens.size() - 1) / block_size_;
    std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);

    /* Walk as lookup does, past where it stopped, and collect every off-device block on the
     * chain, not just the first run. Stopping at the first gap would make the hit length depend on
     * how far the maintenance pass had got; the scheduler chunks the rest of the prefill against
     * that length, and greedy output is tie-level sensitive to the GEMM shapes (§19). Restoring
     * the whole chain makes the hit length a function of the prompt. */
    std::vector<int64_t> at;     /* each entry's block on the chain */
    for (int64_t b = 0; b < n_full; ++b) {
        auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end()) break;
        if (!same_tokens(it->second, tokens.data() + b * block_size_)) break;
        if (!tiers_->resident_off_device(hs[(size_t)b])) continue;
        out.push_back(hs[(size_t)b]);
        at.push_back(b);
    }
    if (out.empty() || (int64_t)out.size() <= fit) {
        if (at_out) *at_out = at;   /* BC_RSC26_HOST_TOKENS_AT_WHOLE */
        return out;
    }

    /* Restored up to `fit`, the hit ends at the first entry left behind. */
    if (cut) *cut = true;
    int64_t keep = std::max<int64_t>(0, fit);
    if (has_linear_) {
        const auto best = deepest_ckpt(hs, at[(size_t)keep] * block_size_);
        const int64_t upto = best == ck_by_prefix_.end() ? 0 : best->second.pos / block_size_;
        keep = std::lower_bound(at.begin(), at.begin() + keep, upto) - at.begin();
    }
    const int64_t dropped = (int64_t)out.size() - keep;
    if (dropped > 0 && dropped * 2 >= (int64_t)out.size()) {
        RAD_WARN("prefix cache: restore of %zu entries cut to %lld: the pool holds %lld of them, "
                 "so the hit ends at token %lld", out.size(), (long long)keep,
                 (long long)std::max<int64_t>(0, fit), (long long)(at[(size_t)keep] * block_size_));
    } else {
        RAD_DEBUG("prefix cache: restore of %zu entries cut to %lld: the pool holds %lld of them, "
                  "and the hit ends at token %lld", out.size(), (long long)keep,
                  (long long)std::max<int64_t>(0, fit), (long long)(at[(size_t)keep] * block_size_));
    }
    out.resize((size_t)keep);
    if (at_out) at_out->assign(at.begin(), at.begin() + keep);   /* BC_RSC26_HOST_TOKENS_AT_CUT */
    return out;
}

int64_t PrefixCache::restore_room() const {
    if (!kv_ || groups_.empty()) return 0;
    int64_t room = INT64_MAX;
    for (size_t i = 0; i < groups_.size(); ++i)
        room = std::min(room, (kv_->total_blocks(groups_[i]) - kv_->held_blocks(groups_[i])) /
                                  std::max<int32_t>(per_[i], 1));
    return std::max<int64_t>(0, room);
}

int64_t PrefixCache::trim_for(const std::vector<int32_t>& tokens,
                              const std::vector<MMContentKey>& mm, int64_t n_entries) {
    /* Without a host tier a trim erases, and making room for a restore must lose nothing. */
    if (!enabled_ || n_entries <= 0 || !tiers_ || !tiers_->host_on()) return 0;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, (int64_t)tokens.size() / block_size_);
    std::unordered_set<BlockHash, BlockHashHash> spare(hs.begin(), hs.end());
    for (const auto& h : held_) spare.insert(h.first);
    return trim_sparing(n_entries, &spare, bc::kv_cache::ReclaimReason::Restore);
}

void PrefixCache::drop_offdevice(const BlockHash& key) {
    auto it = map_.find(key);
    if (it == map_.end()) return;
    /* Called under the tiers' lock: recorded only, removed by settle(), which calls back into the tiers. */
    orphan(key, it->second);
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

void PrefixCache::link(const BlockHash& h, Entry& e, const BlockHash& parent) {
    auto p = map_.find(parent);
    if (p == map_.end() || e.parent.valid()) return;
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
    (e.first_child.valid() ? host_inner_ : host_leaves_).emplace(left_seq_ + 1, k);
    e.host_left = ++left_seq_;
}

void PrefixCache::host_unindex(Entry& e) const {
    if (!e.host_left) return;
    if (!host_leaves_.erase(e.host_left)) host_inner_.erase(e.host_left);
    e.host_left = 0;
}

void PrefixCache::host_move(const Entry& e, bool leaf) {
    if (!e.host_left) return;
    auto node = (leaf ? host_inner_ : host_leaves_).extract(e.host_left);
    if (!node.empty()) (leaf ? host_leaves_ : host_inner_).insert(std::move(node));
}

bool PrefixCache::entry_protected(const BlockHash& k, const Entry& e) const {
    if (held_.count(k) > 0) return true;
    if (e.in_lru && shared_with_live(e)) return true;
    if (reclaim_spare_ && reclaim_spare_->count(k)) return true;
    return handed(k) || reserved(k);
}

bool PrefixCache::descendant_protected(const BlockHash& h) {
    auto it = map_.find(h);
    if (it == map_.end()) return false;
    if (it->second.prot_epoch == prot_epoch_) return true;
    walk_.clear();
    for (BlockHash c = it->second.first_child; c.valid(); c = map_.find(c)->second.next_sibling) walk_.push_back(c);
    while (!walk_.empty()) {
        const BlockHash k = walk_.back();
        walk_.pop_back();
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
        for (BlockHash c = e.first_child; c.valid(); c = map_.find(c)->second.next_sibling) walk_.push_back(c);
    }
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

void PrefixCache::begin_step() {
    handed_.clear();
    reserved_.clear();
    /* Snapshots whose prefix entry was removed while a pass read or wrote them: free to retire now, unless the key
     * was published again (its snapshot belongs to the new entry). */
    for (const BlockHash& k : ck_orphans_) {
        auto ck = ck_by_prefix_.find(k);
        if (ck == ck_by_prefix_.end() || !ck->second.dead) continue;
        const uint64_t session = ck->second.session;
        retire_ckpt(ck);
        unindex_ckpt(session, k);
        ++stats_.ckpt_dead;
    }
    ck_orphans_.clear();
    retire_doomed();
    if (!enabled_ || !has_linear_ || !tiers_ || block_size_ <= 0) return;
    /* Continue an in-flight incremental sweep with a bounded per-step hash budget so the step
     * loop never stalls for seconds on a full host tier. */
    if (dead_root_pos_ < dead_roots_.size()) {
        (void)sweep_dead_budget(kDeadSweepStepBudget);
        return;
    }
    if (dead_pending_) {
        const uint64_t now = rad_mono_ns();
        if (now - dead_swept_ns_ >= dead_interval_ns_) {
            dead_swept_ns_ = now;
            dead_pending_ = false;
            tiers_->session_roots(&dead_roots_);
            dead_root_pos_ = 0;
            dead_pass_freed_ = 0;
            dead_pass_deferred_ = false;
            (void)sweep_dead_budget(kDeadSweepStepBudget);
        }
    }
}

int64_t PrefixCache::sweep_dead() {
    dead_pending_ = false;
    dead_roots_.clear();
    dead_root_pos_ = 0;
    if (!enabled_ || !has_linear_ || !tiers_ || block_size_ <= 0) return 0;
    tiers_->session_roots(&dead_roots_);
    dead_pass_freed_ = 0;
    dead_pass_deferred_ = false;
    return sweep_dead_budget(0);
}

int64_t PrefixCache::sweep_dead_budget(int64_t hash_budget) {
    if (!enabled_ || !has_linear_ || !tiers_ || block_size_ <= 0) {
        dead_roots_.clear();
        dead_root_pos_ = 0;
        return 0;
    }
    int64_t gone = 0;
    int64_t hashes_done = 0;
    while (dead_root_pos_ < dead_roots_.size()) {
        const BlockHash root = dead_roots_[dead_root_pos_++];
        bool root_deferred = false;
        const int64_t freed = sweep_root(root, &hashes_done, &root_deferred);
        gone += freed;
        dead_pass_freed_ += freed;
        if (root_deferred) dead_pass_deferred_ = true;
        if (hash_budget > 0 && hashes_done >= hash_budget) break;
    }
    if (dead_root_pos_ >= dead_roots_.size()) {
        dead_roots_.clear();
        dead_root_pos_ = 0;
        if (dead_pass_deferred_) dead_pending_ = true;
        if (dead_pass_freed_ > 0) dead_interval_ns_ = kDeadSweepMinNs;
        else dead_interval_ns_ = std::min<uint64_t>(dead_interval_ns_ * 2, kDeadSweepMaxNs);
        dead_swept_ns_ = rad_mono_ns();
    }
    return gone;
}

int64_t PrefixCache::sweep_root(const BlockHash& root, int64_t* hashes_done, bool* deferred) {
    /* Because block hashes are prefix-chained from block 0, two sessions can share a block if
     * and only if they share `root`. Sweeping one root group at a time isolates each conversation
     * tree and keeps incremental step work bounded. */
    struct DamagedRow {
        uint64_t id;
        std::vector<BlockHash> chain;
        int64_t reach;
        int64_t resume;
        bool deferred_past_reach = false;
    };
    std::vector<DamagedRow> damaged;
    std::unordered_map<uint64_t, size_t> damaged_need;
    std::unordered_map<BlockHash, unsigned char, BlockHashHash> owners;
    size_t min_resume = SIZE_MAX;
    tiers_->for_each_session_with_root(root, [&](uint64_t id, const std::vector<BlockHash>& chain) {
        if (chain.empty()) return;
        size_t reach = 0;
        while (reach < chain.size() && map_.count(chain[reach])) ++reach;
        if (hashes_done) *hashes_done += static_cast<int64_t>(reach + 1);
        if (reach == chain.size()) {
            auto ck = ck_by_prefix_.find(chain.back());
            if (ck != ck_by_prefix_.end() && ck->second.valid && ck->second.slot >= 0 &&
                ck->second.pos == static_cast<int64_t>(chain.size()) * block_size_)
                return;
        }
        int64_t resume = 0;
        if (!ck_by_prefix_.empty()) {
            for (size_t i = 0; i < reach; ++i) {
                auto ck = ck_by_prefix_.find(chain[i]);
                if (ck != ck_by_prefix_.end() && ck->second.valid && ck->second.slot >= 0 &&
                    ck->second.pos == static_cast<int64_t>(i + 1) * block_size_)
                    resume = static_cast<int64_t>(i + 1);
            }
        }
        for (size_t i = static_cast<size_t>(resume); i < reach; ++i)
            owners.emplace(chain[i], 0);
        min_resume = std::min(min_resume, static_cast<size_t>(resume));
        damaged.push_back({ id, chain, static_cast<int64_t>(reach), resume, false });
        damaged_need.emplace(id, static_cast<size_t>(resume));
    });
    if (damaged.empty()) return 0;
    if (!owners.empty()) {
        tiers_->for_each_session_with_root(root, [&](uint64_t id, const std::vector<BlockHash>& chain) {
            size_t limit = chain.size();
            auto dit = damaged_need.find(id);
            if (dit != damaged_need.end()) limit = dit->second;
            for (size_t i = min_resume; i < limit; ++i) {
                auto it = owners.find(chain[i]);
                if (it != owners.end()) it->second = 1;
            }
            if (hashes_done && limit > min_resume)
                *hashes_done += static_cast<int64_t>(limit - min_resume);
        });
    }

    /* owners[h] states: 0 = unowned, 1 = needed by a session's retained prefix [0, need),
     * 2 = protected only by a damaged row's in-reach pin or past-reach deferral anchor. */
    /* BigCherry RSC30: removing an entry would take its subtree, so one with something in use below it stays. */
    ++prot_epoch_;
    auto entry_pinned = [&](const BlockHash& h, const Entry& e) -> bool {
        return held_.count(h) > 0 || handed(h) || reserved(h) ||
               (e.in_lru && shared_with_live(e)) ||
               (!e.in_lru && !tiers_->resident_off_device(h)) || descendant_protected(h);
    };
    auto mark_prefix = [&](const std::vector<BlockHash>& chain, int64_t last_idx) {
        for (int64_t i = last_idx; i >= static_cast<int64_t>(min_resume); --i) {
            auto it = owners.find(chain[static_cast<size_t>(i)]);
            if (it == owners.end() || it->second > 0) break;
            it->second = 2;
        }
    };

    int64_t gone = 0, ck_gone = 0;
    /* Sub-pass A: retire/reclaim past-reach entries and mark all pinned/anchored prefixes across
     * every damaged row before reclaiming any [resume, reach) blocks so no sibling damaged row
     * can erase a block under another row's pin or drop_rooted a row with a deferred tail. */
    for (DamagedRow& row : damaged) {
        const int64_t n = static_cast<int64_t>(row.chain.size());
        const int64_t reach = row.reach;
        const int64_t resume = row.resume;
        if (!ck_by_prefix_.empty()) {
            for (int64_t i = reach; i < n; ++i) {
                const BlockHash& h = row.chain[static_cast<size_t>(i)];
                auto ck = ck_by_prefix_.find(h);
                if (ck == ck_by_prefix_.end() || !ck->second.valid || ck->second.slot < 0 ||
                    ck->second.pos != (i + 1) * block_size_)
                    continue;
                if (held_.count(h) > 0 || handed(h) || reserved(h) ||
                    kv_->has_sequence(ck->second.session)) {
                    row.deferred_past_reach = true;
                    continue;
                }
                const uint64_t session = ck->second.session;
                retire_ckpt(ck);
                unindex_ckpt(session, h);
                ++ck_gone;
            }
        }
        /* Reclaim any cached blocks strictly past an interior gap (`reach` itself is absent from
         * map_). Because block hashes are chained, no lookup or restore can traverse past `reach`. */
        for (int64_t b = n - 1; b > reach; --b) {
            const BlockHash& h = row.chain[static_cast<size_t>(b)];
            auto it = map_.find(h);
            if (it == map_.end()) continue;
            if (entry_pinned(h, it->second)) {
                row.deferred_past_reach = true;
                continue;
            }
            Entry& e = it->second;
            ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropDead];
            /* BigCherry RSC30: removing an entry takes its subtree (prefix closure). */
            int64_t ck = 0;
            gone += remove_subtree(h, nullptr, &ck);
            ck_gone += ck;
        }
        if (row.deferred_past_reach && reach > 0 && resume == 0) mark_prefix(row.chain, 0);
        for (int64_t b = reach; b > resume;) {
            --b;
            const BlockHash& h = row.chain[static_cast<size_t>(b)];
            auto oit = owners.find(h);
            if (oit != owners.end() && oit->second == 1) break;
            auto it = map_.find(h);
            if (it != map_.end() && entry_pinned(h, it->second)) {
                mark_prefix(row.chain, b);
                break;
            }
        }
    }

    /* Sub-pass B: reclaim unowned, unpinned [resume, reach) blocks and cut/re-arm rows. */
    for (const DamagedRow& row : damaged) {
        const int64_t n = static_cast<int64_t>(row.chain.size());
        const int64_t reach = row.reach;
        const int64_t resume = row.resume;
        bool deferred_in_reach = false;
        for (int64_t b = reach; b > resume;) {
            --b;
            const BlockHash& h = row.chain[static_cast<size_t>(b)];
            auto oit = owners.find(h);
            if (oit != owners.end() && oit->second == 1) break;
            auto it = map_.find(h);
            if (it == map_.end()) continue;
            Entry& e = it->second;
            if (entry_pinned(h, e)) {
                deferred_in_reach = true;
                break;
            }
            if (oit != owners.end() && oit->second > 0) break;
            ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropDead];
            /* BigCherry RSC30: removing an entry takes its subtree (prefix closure). */
            int64_t ck = 0;
            gone += remove_subtree(h, nullptr, &ck);
            ck_gone += ck;
        }
        if (row.deferred_past_reach || deferred_in_reach) {
            if (deferred) *deferred = true;
            else dead_pending_ = true;
        }
        if (!row.deferred_past_reach && !deferred_in_reach && resume < n) {
            tiers_->cut_session(row.id, resume, resume * block_size_);
        }
    }
    stats_.dead += gone;
    stats_.ckpt_dead += ck_gone;
    if (ck_gone > 0) dead_pass_freed_ += ck_gone;
    if (gone || ck_gone)
        RAD_DEBUG("prefix cache: %lld entr%s and %lld snapshot(s) nothing could hit given up",
                  (long long)gone, gone == 1 ? "y" : "ies", (long long)ck_gone);
    return gone;
}

int PrefixCache::rebind(const BlockHash& key, const std::vector<int32_t>& blocks) {
    auto it = map_.find(key);
    if (it == map_.end()) return RAD_E_NOTFOUND;
    if (blocks.size() != entry_groups_.size()) return RAD_E_SHAPE;
    for (int32_t b : blocks) if (b < 0) return RAD_E_INVAL;
    /* The reservation's reference becomes the cache's: KVManager::reserve_block left each block at
     * refcount one with no sequence attached, and the cache's release path frees it from now on.
     * No extra retain. */
    Entry& e = it->second;
    e.blocks = blocks;
    for (size_t k = 0; k < entry_groups_.size(); ++k)
        kv_->cache_reserved_block(entry_groups_[k], blocks[k]);
    if (!e.in_lru) {
        /* A restore is a use: a request is about to hit it. */
        e.used_ns = rad_mono_ns();
        lru_push(key, e);
    }
    return RAD_OK;
}

bool PrefixCache::shared_with_live(const Entry& e) const {
    for (size_t k = 0; k < entry_groups_.size() && k < e.blocks.size(); ++k)
        if (kv_->block_refcount(entry_groups_[k], e.blocks[k]) > 1) return true;
    return false;
}

/* Token ids are compared too, so a hash collision is a miss rather than another conversation's
 * context. */
bool PrefixCache::same_tokens(const Entry& e, const int32_t* src) const {
    return (int64_t)e.tokens.size() == block_size_ &&
           std::memcmp(e.tokens.data(), src, (size_t)block_size_ * sizeof(int32_t)) == 0;
}

void PrefixCache::release_blocks(const Entry& e) {
    for (size_t k = 0; k < entry_groups_.size() && k < e.blocks.size(); ++k)
        kv_->release_block(entry_groups_[k], e.blocks[k]);
}

bc::kv_cache::CacheMethod& PrefixCache::method() {
    if (tiers_) return tiers_->method();
    if (!own_method_) own_method_ = bc::kv_cache::make_cache_method({});
    return *own_method_;
}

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
    /* Passed over: only leaves with a job out or protected just now, as many as there are such. */
    for (const auto& [left, k] : host_leaves_) {
        if (held_.count(k) || (reclaim_spare_ && reclaim_spare_->count(k)) || handed(k) || reserved(k) ||
            !tiers_->host_only(k))                     /* last: it takes the tier's lock */
            continue;
        *key = k;
        return true;
    }
    return false;
}

/* The host-only leaf that left VRAM last, passing over those that would themselves take k's place. One below k never
 * would: an entry is reused at least as often as what follows it. */
bool PrefixCache::newest_host_leaf(const Entry& k, BlockHash* key) {
    for (auto it = host_leaves_.rbegin(); it != host_leaves_.rend(); ++it) {
        const BlockHash& h = it->second;
        if (held_.count(h) || (reclaim_spare_ && reclaim_spare_->count(h)) || handed(h) || reserved(h) ||
            !tiers_->host_only(h) || method().admits(value_of(map_.find(h)->second), value_of(k)))
            continue;
        *key = h;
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
        if (!yielded.empty() || !c.oldest_host_leaf(&h)) return false;
        *out = { 0, c.value_of(c.map_.find(h)->second), true };
        yielded.push_back(h);
        return true;
    }
};

void PrefixCache::plan_save_copies(int64_t max_entries, std::vector<TierJob>* out) {
    if (!tiers_ || !tiers_->exclusive() || !tiers_->host_on() || !demotable_ || max_entries <= 0) return;
    /* Every entry the file could hold, the one to save first at the front. */
    std::vector<std::pair<bc::kv_cache::EntryValue, BlockHash>> all;
    for (const auto& [h, e] : map_)
        if (tiers_->has_copy(h) || tiers_->front_waiting(h, nullptr) || tiers_->host_only(h)) all.emplace_back(value_of(e), h);
    const bc::kv_cache::CacheMethod& m = method();
    std::sort(all.begin(), all.end(), [&m](const auto& a, const auto& b) { return m.saved_before(a.first, b.first); });
    const size_t room = std::min(all.size(), (size_t)tiers_->host_capacity());
    /* What has no place gives up its host copy, from the end: VRAM is not saved either way. */
    bool released = false;
    for (size_t i = all.size(); i-- > room;) {
        const BlockHash& h = all[i].second;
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
    std::vector<BlockHash> take;
    for (size_t i = 0; i < room && (int64_t)take.size() < max_entries; ++i)
        if (map_.count(all[i].second) && tiers_->front_waiting(all[i].second, nullptr)) take.push_back(all[i].second);
    if ((int64_t)take.size() > tiers_->free_slots()) take.resize((size_t)tiers_->free_slots());
    if (!take.empty()) tiers_->start_copies(take, out);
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
 * the oldest host-only leaf, and the loser is removed: an entry others follow stays all the same, and the end that left
 * VRAM last goes for it. */
bool PrefixCache::admit(const BlockHash& k, Entry& e, int64_t* freed) {
    if (!tiers_->exclusive()) return true;
    const int64_t cap = tiers_->host_capacity(), permanent = cap - std::min(cap, overlap_target());
    BlockHash old;
    if (tiers_->host_only_entries() >= permanent &&
        oldest_host_leaf(&old) && old != k) {
        if (method().admits(value_of(e), value_of(map_.find(old)->second))) {
            tiers_->note_host_drop();
            (void)discard(old, nullptr);
        } else if (e.first_child.valid()) {
            /* What follows k is of no use without it, and a chain leaves its end first: k stays and an end goes. */
            if (newest_host_leaf(e, &old)) {
                tiers_->note_host_drop();
                (void)discard(old, nullptr);
            }
        } else if (!held_.count(k)) {
            (void)discard(k, freed);
            return false;
        }
    }
    ++admitted_;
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
        if (tiers_) set_reuse(it->second, reuse_of(it->second) + 1u);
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

int64_t PrefixCache::evict_lru(int64_t n) {
    /* Allocator pressure: what has no host copy is lost. */
    ResidentWalk walk(*this, nullptr, tiers_ != nullptr);
    bc::kv_cache::ReclaimRequest q;
    q.reason = bc::kv_cache::ReclaimReason::Allocation;
    q.may_evict = true;
    q.entries_needed = n;
    q.resident = &walk;
    return reclaim(q, walk.yielded, walk.clean);
}

int64_t PrefixCache::trim(int64_t n_entries) {
    return trim_sparing(n_entries, nullptr, bc::kv_cache::ReclaimReason::Allocation);
}

int64_t PrefixCache::trim_sparing(const std::vector<int32_t>& tokens,
                                  const std::vector<MMContentKey>& mm,
                                  int64_t n_tokens, int64_t n_entries) {
    if (!enabled_ || n_entries <= 0 || block_size_ <= 0) return 0;
    const int64_t lim = std::min<int64_t>(n_tokens, (int64_t)tokens.size());
    const int64_t n_full = lim > 0 ? lim / block_size_ : 0;
    if (n_full <= 0 && held_.empty()) return trim_sparing(n_entries, nullptr, bc::kv_cache::ReclaimReason::Allocation);
    std::unordered_set<BlockHash, BlockHashHash> spare;
    if (n_full > 0) {
        const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
        spare.insert(hs.begin(), hs.end());
    }
    for (const auto& h : held_) spare.insert(h.first);
    return trim_sparing(n_entries, &spare, bc::kv_cache::ReclaimReason::Allocation);
}

int64_t PrefixCache::trim_sparing(int64_t n_entries,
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

int64_t PrefixCache::drop_clean(int64_t loan_goal) {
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

/* drop_clean's second half: resident entries with no host copy coming that are stragglers inside
 * a loan of `loan_goal` tokens. One walk of the resident list, taken only while something is held
 * above a group's mark, and then when a sequence has freed blocks (`recheck`) or the marks have
 * moved since the last walk, a second or more ago. */
int64_t PrefixCache::drop_stragglers(int64_t loan_goal, bool recheck) {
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

/* The KV manager tracks how many cache-held blocks are at refcount one. One group only: the paged
 * groups share a token axis and an entry is blocks_per_entry() blocks in each, so summing groups
 * would multiply the answer. Off-device entries hold no blocks and count for nothing. */
int64_t PrefixCache::unshared_tokens() const {
    if (!kv_ || groups_.empty() || block_size_ <= 0 || per_.empty() || per_[0] <= 0) return 0;
    return kv_->cache_only_blocks(groups_[0]) * (block_size_ / per_[0]);
}

void PrefixCache::clear() {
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
    host_leaves_.clear();
    host_inner_.clear();
    drop_wait_.clear();
    dead_roots_.clear();
    dead_root_pos_ = 0;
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

void PrefixCache::retire_doomed() {
    if (ck_by_prefix_.empty()) return;
    std::vector<std::pair<uint64_t, BlockHash>> doomed;
    for (const auto& kvp : ck_by_prefix_) {
        if (!kvp.second.doomed || handed(kvp.first) || reserved(kvp.first)) continue;
        doomed.emplace_back(kvp.second.session, kvp.first);
    }
    for (const auto& [sess, h] : doomed) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        retire_ckpt(it);
        ++stats_.ckpt_evictions;
        unindex_ckpt(sess, h);
    }
}

int64_t PrefixCache::drop_vram() {
    if (!tiers_ || !tiers_->host_on() || !demotable_) {
        const int64_t n = size();
        clear();
        return n;
    }
    int64_t dropped = 0;
    for (const BlockHash& h : lru_) {
        auto it = map_.find(h);
        if (it == map_.end()) continue;
        Entry& e = it->second;
        e.in_lru = false;
        e.drop_wait = false;
        release_blocks(e);
        if (tiers_->droppable(h)) {
            tiers_->drop_commit(h);
            ++stats_.drops;
            ++stats_.drop[kDropToHost][kDropReset];
        } else {
            tiers_->forget(h);
            map_.erase(it);
            ++stats_.evictions;
            ++stats_.drop[kDropVram][kDropReset];
            dead_pending_ = true;
        }
        ++dropped;
    }
    lru_.clear();
    drop_wait_.clear();
    if (dead_pending_) (void)sweep_dead();
    /* Also retire any unpinned checkpoint whose prefix block is no longer in map_ (e.g. a
     * session whose root block had no host copy and was removed by IdleTiers::forget). */
    std::vector<std::pair<uint64_t, BlockHash>> orphaned;
    for (auto& kvp : ck_by_prefix_) {
        if (map_.count(kvp.first)) continue;
        if (handed(kvp.first) || reserved(kvp.first)) {
            kvp.second.doomed = true;
            continue;
        }
        orphaned.emplace_back(kvp.second.session, kvp.first);
    }
    for (const auto& [sess, h] : orphaned) {
        auto it = ck_by_prefix_.find(h);
        if (it == ck_by_prefix_.end()) continue;
        retire_ckpt(it);
        ++stats_.ckpt_evictions;
        unindex_ckpt(sess, h);
    }
    return dropped;
}

std::vector<BlockHash> PrefixCache::lru_order() const {
    return std::vector<BlockHash>(lru_.begin(), lru_.end());
}

/* ------------------------------------------------------------------ checkpoints */

int64_t PrefixCache::next_checkpoint_after(int64_t pos) const {
    if (interval_ <= 0) return -1;
    if (pos < 0) pos = 0;
    return (pos / interval_ + 1) * interval_;
}

std::vector<int64_t> PrefixCache::checkpoints(uint64_t session) const {
    std::vector<int64_t> out;
    auto it = ck_by_session_.find(session);
    if (it == ck_by_session_.end()) return out;
    for (const BlockHash& h : it->second) {
        auto e = ck_by_prefix_.find(h);
        if (e != ck_by_prefix_.end() && !e->second.doomed) out.push_back(e->second.pos);
    }
    std::sort(out.begin(), out.end());
    return out;
}

int64_t PrefixCache::retain(uint64_t session) {
    auto it = ck_by_session_.find(session);
    if (it == ck_by_session_.end()) return 0;

    std::vector<std::pair<int64_t, BlockHash>> all;
    std::vector<BlockHash> kept;
    for (const BlockHash& h : it->second) {
        auto e = ck_by_prefix_.find(h);
        if (e == ck_by_prefix_.end()) continue;
        all.push_back({e->second.pos, h});
    }
    std::sort(all.begin(), all.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });

    std::vector<int64_t> pos;
    for (const auto& a : all) pos.push_back(a.first);
    std::vector<int64_t> keep;
    policy_->select(pos, &keep);
    /* A policy may return its keep set in any order; the lookup below needs it sorted. */
    std::sort(keep.begin(), keep.end());
    const uint64_t tip_made = all.empty() ? 0 : ck_by_prefix_.find(all.back().second)->second.made;

    int64_t freed = 0;
    for (const auto& a : all) {
        if (std::binary_search(keep.begin(), keep.end(), a.first)) { kept.push_back(a.second); continue; }
        /* Keep one handed out this step or reserved and not yet committed regardless of policy:
         * its admission restores from the slot ahead of the step, or the step's save lands in it. */
        if (handed(a.second) || reserved(a.second)) { kept.push_back(a.second); continue; }
        auto e = ck_by_prefix_.find(a.second);
        if (e == ck_by_prefix_.end()) continue;
        /* Keep slots pinned by an in-progress off-lock prefix-cache save so retention does not
         * drop snapshots whose memory cannot be reclaimed until the write finishes. */
        if (kv_ && kv_->checkpoint_pinned(e->second.slot)) { kept.push_back(a.second); continue; }
        /* And one a lookup resumed from since the session's tip was written. The policy places
         * its ladder from the tip, but a later turn that resumed below the tip has left this
         * chain there (a rewritten last message), and its next turn most likely resumes there
         * again. */
        if (e->second.resumed > tip_made) { kept.push_back(a.second); continue; }
        RAD_DEBUG("prefix cache: snapshot at %lld of session %llu released by retention '%s' "
                  "(unused for %.1f s)", (long long)e->second.pos,
                  (unsigned long long)e->second.session, policy_->name(),
                  idle_s(e->second.used_ns));
        retire_ckpt(e);
        ++freed;
        ++stats_.ckpt_evictions;
        ++stats_.ckpt_retired;
    }
    /* Erase an emptied session. Sessions are request ids, so otherwise the map grows by one key
     * per request that ever checkpointed, and reserve_checkpoint walks every key on each
     * allocation failure. */
    if (kept.empty()) { ck_by_session_.erase(it); return freed; }
    it->second = std::move(kept);
    return freed;
}

int PrefixCache::reserve_checkpoint(uint64_t session, int64_t pos, const BlockHash& prefix,
                                    int32_t* slot_out) {
    if (!enabled_ || !has_linear_) return RAD_E_UNSUPPORTED;
    if (!slot_out) return RAD_E_INVAL;
    /* The key is the chained hash of whole blocks, so `pos` must be on a block boundary. The
     * scheduler places checkpoints on its chunk quantum, a multiple of the block. */
    if (interval_ <= 0 || pos <= 0 || pos % block_size_ != 0) {
        RAD_ERR("checkpoint at %lld is not on a %lld-token block boundary, which the scheduler's "
                "chunk quantum rules out (spec §7.3)",
                (long long)pos, (long long)block_size_);
        return RAD_E_INVAL;
    }
    auto existing = ck_by_prefix_.find(prefix);
    /* A dead one still has its slot until the step ends; the key gets no snapshot until then. */
    if (existing != ck_by_prefix_.end() && existing->second.dead) {
        ++stats_.ckpt_refused;
        return RAD_E_FULL;
    }
    if (existing != ck_by_prefix_.end()) {
        /* Another entry in this step already reserved this prefix, or a reset doomed it while a
         * live step still holds its slot: do not alias or revive the slot until it retires. */
        if (reserved(prefix) || existing->second.doomed) return RAD_E_STATE;
        /* Never overwrite a slot in-place while an off-lock prefix-cache save is reading it. */
        if (kv_->checkpoint_pinned(existing->second.slot)) {
            ++stats_.ckpt_refused;
            return RAD_E_FULL;
        }
        existing->second.used = ++clock_;
        existing->second.used_ns = rad_mono_ns();
        /* Another session's snapshot, this step's save target: retention run by a later
         * reservation in this step places its ladder from THAT session's tip and may not keep
         * this position. Held until the save is committed. */
        reserved_.push_back(prefix);
        *slot_out = existing->second.slot;
        return RAD_OK;
    }

    int32_t slot = -1;
    if (kv_->alloc_checkpoint(&slot) < 0) {
        /* Run retention over every session. Iterate a copy of the keys: retain() erases sessions
         * it empties. */
        std::vector<uint64_t> sessions;
        sessions.reserve(ck_by_session_.size());
        for (const auto& s : ck_by_session_) sessions.push_back(s.first);
        for (uint64_t s : sessions) retain(s);
        if (kv_->alloc_checkpoint(&slot) < 0) {
            /* Evict the least recently used snapshot, where a use is its reservation or a lookup
             * resuming from it, and never one handed out or reserved this step (its admission
             * restores from the slot ahead of the step; the save lands in it after). A tip gets
             * no protection beyond its recency: sessions are request ids, and a client that
             * rewrites its last message leaves one tip per turn that no later turn reaches, while
             * the anchor every turn resumes from is used each turn. */
            const Ckpt* victim = nullptr;
            for (const auto& kvp : ck_by_prefix_) {
                if (handed(kvp.first) || reserved(kvp.first) ||
                    kv_->checkpoint_pinned(kvp.second.slot))
                    continue;
                if (!victim || kvp.second.used < victim->used) victim = &kvp.second;
            }
            if (!victim) {
                ++stats_.ckpt_refused;
                RAD_DEBUG("prefix cache: no snapshot at %lld for session %llu: every one of the "
                          "%lld slots was handed out this step or awaits its save", (long long)pos,
                          (unsigned long long)session, (long long)ck_by_prefix_.size());
                return RAD_E_FULL;
            }
            RAD_DEBUG("prefix cache: store full, snapshot at %lld of session %llu (%s) evicted "
                      "as the least recently used, unused for %.1f s", (long long)victim->pos,
                      (unsigned long long)victim->session,
                      is_tip(*victim) ? "its tip" : "below its tip", idle_s(victim->used_ns));
            const BlockHash vh = victim->prefix;
            const uint64_t vs = victim->session;
            retire_ckpt(ck_by_prefix_.find(vh));
            ++stats_.ckpt_evictions;
            ++stats_.ckpt_lru;
            unindex_ckpt(vs, vh);
            if (kv_->alloc_checkpoint(&slot) < 0) { ++stats_.ckpt_refused; return RAD_E_FULL; }
        }
    }

    Ckpt c;
    c.session = session; c.pos = pos; c.prefix = prefix; c.slot = slot;
    c.used = c.made = ++clock_;
    c.used_ns = rad_mono_ns();
    ck_by_prefix_.emplace(prefix, c);
    ++ck_positions_[pos];
    ck_by_session_[session].push_back(prefix);
    /* A save target until committed: a lookup's take_over may index it under another session
     * before the save, where retention run by a later reservation in this step would weigh it by
     * that session's ladder. */
    reserved_.push_back(prefix);
    *slot_out = slot;
    return RAD_OK;
}

void PrefixCache::commit_checkpoint(const BlockHash& prefix) {
    /* The save has landed: the slot is a snapshot like any other from here. */
    reserved_.erase(std::remove(reserved_.begin(), reserved_.end(), prefix), reserved_.end());
    auto it = ck_by_prefix_.find(prefix);
    if (it == ck_by_prefix_.end()) return;
    /* A clear() or drop_vram() ran while the save was in flight: retire instead of publishing. */
    if (it->second.doomed) {
        if (!handed(prefix)) {
            const uint64_t session = it->second.session;
            retire_ckpt(it);
            ++stats_.ckpt_evictions;
            unindex_ckpt(session, prefix);
        }
        return;
    }
    /* One that lost its slot since the reservation holds nothing to serve, and one whose prefix left the index
     * since holds state for an entry no lookup can reach. */
    if (it->second.slot < 0 || it->second.dead) return;
    it->second.valid = true;
    /* Tell the tiers (for the session view) only now that the slot holds this state. */
    if (tiers_) tiers_->note_snapshot(prefix, it->second.slot, it->second.pos);
}

void PrefixCache::abort_checkpoint(const BlockHash& prefix) {
    reserved_.erase(std::remove(reserved_.begin(), reserved_.end(), prefix), reserved_.end());
    auto it = ck_by_prefix_.find(prefix);
    if (it == ck_by_prefix_.end()) return;
    if (it->second.doomed) {
        if (!handed(prefix)) {
            const uint64_t session = it->second.session;
            retire_ckpt(it);
            ++stats_.ckpt_evictions;
            unindex_ckpt(session, prefix);
        }
        return;
    }
    if (it->second.valid) return;
    const uint64_t session = it->second.session;
    retire_ckpt(it);
    unindex_ckpt(session, prefix);
}


/* ------------------------------------------------------------------ the linear half of a session */

void PrefixCache::retire_ckpt(std::unordered_map<BlockHash, Ckpt, BlockHashHash>::iterator it,
                              bool free_slot) {
    if (it == ck_by_prefix_.end()) return;
    /* The tiers record the slot for the session view and must stop naming it before it is reused. */
    if (tiers_) tiers_->release_snapshot(it->first);
    if (free_slot && it->second.slot >= 0) kv_->free_checkpoint(it->second.slot);
    const auto pit = ck_positions_.find(it->second.pos);
    if (pit != ck_positions_.end() && --pit->second <= 0) ck_positions_.erase(pit);
    ck_by_prefix_.erase(it);
}

void PrefixCache::retire_ckpt_slot(int32_t slot, bool free_slot) {
    if (slot < 0) return;
    for (auto it = ck_by_prefix_.begin(); it != ck_by_prefix_.end(); ) {
        if (it->second.slot == slot) {
            auto cur = it++;
            unindex_ckpt(cur->second.session, cur->first);
            retire_ckpt(cur, free_slot);
        } else {
            ++it;
        }
    }
}

bool PrefixCache::is_tip(const Ckpt& c) const {
    auto s = ck_by_session_.find(c.session);
    if (s == ck_by_session_.end()) return false;
    for (const BlockHash& h : s->second) {
        auto e = ck_by_prefix_.find(h);
        if (e != ck_by_prefix_.end() && e->second.pos > c.pos) return false;
    }
    return true;
}

double PrefixCache::idle_s(uint64_t used_ns) {
    const uint64_t now = rad_mono_ns();
    return now > used_ns ? (double)(now - used_ns) * 1e-9 : 0.0;
}

void PrefixCache::unindex_ckpt(uint64_t session, const BlockHash& key) {
    auto sit = ck_by_session_.find(session);
    if (sit == ck_by_session_.end()) return;
    sit->second.erase(std::remove(sit->second.begin(), sit->second.end(), key), sit->second.end());
    if (sit->second.empty()) ck_by_session_.erase(sit);
}

void PrefixCache::hold(uint64_t req, const std::vector<int32_t>& tokens,
                       const std::vector<MMContentKey>& mm) {
    if (!enabled_ || !tiers_ || tokens.empty() || holds_.count(req)) return;
    const int64_t n_full = ((int64_t)tokens.size() - 1) / block_size_;
    const std::vector<BlockHash> hs = chain_all(tokens, mm, n_full);
    std::vector<BlockHash>& mine = holds_[req];
    for (int64_t b = 0; b < n_full; ++b) {
        auto it = map_.find(hs[(size_t)b]);
        if (it == map_.end()) break;
        if (!same_tokens(it->second, tokens.data() + b * block_size_)) break;
        mine.push_back(hs[(size_t)b]);
        ++held_[hs[(size_t)b]];
    }
}

void PrefixCache::release(uint64_t req) {
    if (!early_owned_.empty() || !early_live_.empty()) early_join(req);
    auto it = holds_.find(req);
    if (it == holds_.end()) return;
    for (const BlockHash& h : it->second) {
        auto k = held_.find(h);
        if (k != held_.end() && --k->second <= 0) held_.erase(k);
    }
    holds_.erase(it);
    released_ = true;
}

/* ------------------------------------------------------------------ expiry */

int64_t PrefixCache::expire(uint64_t now_ns, uint64_t ttl_ns, bool keep_last, bool* stopped) {
    if (stopped) *stopped = false;
    if (!enabled_ || ttl_ns == 0 || now_ns <= ttl_ns) return 0;
    const uint64_t cutoff = now_ns - ttl_ns;
    int64_t n = 0;
    /* The last conversation is the unit to preserve: a lone surviving block is not a usable
     * conversation and cannot be saved. Stop before this entry would leave no session row. */
    auto keep_last_cache = [&](const BlockHash& h) {
        if (!keep_last) return false;
        if (tiers_) {
            const int64_t sessions = tiers_->session_count();
            if (sessions > 0) {
                if (sessions <= 1) return true;
                return sessions - tiers_->sessions_at_root(h) < 1;
            }
        }
        return map_.size() == 1;
    };

    /* ---- in VRAM: the LRU is in clock order, so stop at the first entry kept. A block a running
     * sequence also holds stays allocated; that sequence republishes it when it ends. */
    while (!lru_.empty()) {
        const BlockHash h = lru_.front();
        auto it = map_.find(h);
        if (it == map_.end()) {
            if (cursor_ == lru_.begin()) ++cursor_;
            lru_.pop_front();
            continue;
        }
        Entry& e = it->second;
        if (e.used_ns >= cutoff) break;
        if (keep_last_cache(h)) {
            if (stopped) *stopped = true;
            stats_.expired += n;
            if (n > 0) dead_pending_ = true;
            return n;
        }
        /* The host copy goes with it, and its subtree: an expired entry is not demoted. */
        int64_t ck = 0;
        n += remove_subtree(h, nullptr, &ck);
        ++stats_.drop[kDropVram][kDropTtl];
        stats_.ckpt_expired += ck;
    }

    /* ---- only in host memory: the tiers keep these in clock order too. */
    if (tiers_) {
        std::vector<BlockHash> keys;
        tiers_->expired(cutoff, (size_t)-1, &keys);
        for (const BlockHash& h : keys) {
            auto it = map_.find(h);
            if (it == map_.end()) {
                tiers_->forget(h);
                continue;
            }
            if (it->second.in_lru) {
                tiers_->forget(h);
                continue;
            }
            if (keep_last_cache(h)) {
                if (stopped) *stopped = true;
                stats_.expired += n;
                if (n > 0) dead_pending_ = true;
                return n;
            }
            int64_t ck = 0;
            n += remove_subtree(h, nullptr, &ck);
            ++stats_.drop[kDropHost][kDropTtl];
            stats_.ckpt_expired += ck;
        }
    }

    /* ---- snapshots: skip uncommitted reservations, ones handed out this step and ones a save
     * is pending on. At most --checkpoint-slots of them, so walk the whole index. */
    std::vector<BlockHash> gone;
    for (const auto& kvp : ck_by_prefix_) {
        const Ckpt& c = kvp.second;
        if (!c.valid || handed(kvp.first) || reserved(kvp.first)) continue;
        auto e = map_.find(kvp.first);
        const uint64_t used = std::max(c.used_ns, e == map_.end() ? 0 : e->second.used_ns);
        if (used < cutoff) gone.push_back(kvp.first);
    }
    for (const BlockHash& h : gone) {
        auto it = ck_by_prefix_.find(h);
        const uint64_t session = it->second.session;
        retire_ckpt(it);
        unindex_ckpt(session, h);
    }
    stats_.expired += n;
    stats_.ckpt_expired += (int64_t)gone.size();
    if (n > 0 || !gone.empty()) dead_pending_ = true;
    return n;
}

/* ------------------------------------------------------------------ release on request */

int PrefixCache::release_session(const std::string& label, uint64_t id, int64_t keep_tokens,
                                 SessionRelease* out) {
    if (!out) return RAD_E_INVAL;
    *out = SessionRelease{};
    if (!enabled_ || !tiers_ || block_size_ <= 0) return RAD_E_UNSUPPORTED;
    if (label.empty() && id == 0) return RAD_E_INVAL;
    if (keep_tokens < 0) return RAD_E_INVAL;

    std::vector<IdleTiers::SessionChain> rows;
    tiers_->find_sessions(label, id, &rows);
    if (rows.empty()) return RAD_E_NOTFOUND;
    std::vector<uint64_t> ids;
    for (const IdleTiers::SessionChain& r : rows) ids.push_back(r.id);

    /* A kept token keeps its whole block: the block holding it is what the next turn hits. */
    const int64_t keep_blocks = (keep_tokens + block_size_ - 1) / block_size_;
    int64_t entry_bytes = 0;
    for (int32_t g : entry_groups_) {
        const KVGroupPlan* p = kv_->plan(g);
        if (p) entry_bytes += p->bytes_per_block;
    }

    for (const IdleTiers::SessionChain& row : rows) {
        const int64_t n = (int64_t)row.chain.size();
        const int64_t shared = tiers_->shared_prefix_blocks(row.chain, ids);
        const int64_t floor = std::max(keep_blocks, shared);
        ++out->sessions;
        out->kept_tokens += std::min(keep_blocks, n) * block_size_;
        out->kept_shared += std::max<int64_t>(0, std::min(shared, n) - keep_blocks);

        /* Tip inwards, as expire() and the host tier's pressure do: what is left is still a
         * prefix a lookup reaches. `live_upto` is one past the deepest block a request kept:
         * the row is cut there, not at the kept prefix, so a later release reaches it. */
        int64_t live_upto = 0;
        ++prot_epoch_;
        for (int64_t b = n - 1; b >= floor; --b) {
            const BlockHash& h = row.chain[(size_t)b];
            auto it = map_.find(h);
            if (it != map_.end()) {
                Entry& e = it->second;
                /* A sequence reads it, or a waiting request restored it and holds it against
                 * drop_clean: releasing would free nothing and lose the entry under them. Its
                 * snapshot stays with it; that request most likely resumes from it. Removing an
                 * ancestor would take it along (prefix closure), so the rest of the chain stays
                 * too, as it does for a branch hanging from here that something protects. */
                if (held_.count(h) > 0 || (e.in_lru && shared_with_live(e)) || descendant_protected(h)) {
                    ++out->kept_live;
                    live_upto = b + 1;
                    break;
                }
                ++stats_.drop[e.in_lru ? kDropVram : kDropHost][kDropRelease];
                int64_t freed = 0, ck = 0, host = 0;
                out->entries += remove_subtree(h, &freed, &ck, &host);
                out->device_bytes += freed * entry_bytes;
                out->host_bytes += host * tiers_->entry_bytes();
                out->snapshots += ck;
            }
            auto ck = ck_by_prefix_.find(h);
            if (ck != ck_by_prefix_.end() && ck->second.valid && !handed(h) && !reserved(h)) {
                const uint64_t session = ck->second.session;
                retire_ckpt(ck);
                unindex_ckpt(session, h);
                ++out->snapshots;
            }
        }
        const int64_t cut = std::min(n, std::max(keep_blocks, live_upto));
        tiers_->cut_session(row.id, cut, cut * block_size_);
    }
    out->tokens = out->entries * block_size_;
    stats_.released += out->entries;
    stats_.ckpt_released += out->snapshots;
    if (out->entries > 0 || out->snapshots > 0) dead_pending_ = true;
    return RAD_OK;
}
}  /* namespace rad */

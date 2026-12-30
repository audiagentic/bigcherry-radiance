#pragma once

#include "invariants.h"
#include "mem/ckpt_store.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"
#include "sched/mem_iface.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace bc::kv_cache::test {

using namespace rad;
constexpr int kBlock = 16;
/* Copies a tick may plan, as the engine sizes it at the production config (TierExec::sizes: four staging batches,
 * the batch clamped to its floor of 64 entries at the 27B entry size): 256. */
constexpr int64_t kMaxCopy = 256;
constexpr int32_t G = 1;
inline std::vector<KVGroupInfo> groups(int64_t block_tokens, bool stateful) {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 2;
    k.decl.head_dim = 8;
    k.block_size = block_tokens;
    k.layers = { 0, 1 };
    std::vector<KVGroupInfo> model{KVGroupInfo{}, k};
    if (stateful) {
        KVGroupInfo state;
        state.name = "state";
        state.decl.kind = RAD_KV_LINEAR;
        state.decl.dtype = RAD_F32;
        state.decl.n_head_kv = 1;
        state.decl.state_dim[0] = 8;
        state.decl.state_dim[1] = 8;
        state.layers = {2};
        model.push_back(state);
    }
    return model;
}

struct Step {
    bool visit;            /* a returning conversation, or a competitor */
    int conv;              /* which conversation, or the competitor's id */
    int entries;           /* entries this request publishes: the conversation so far with its new turn, or the competitor */
    int prev;              /* a visit: entries the conversation had published before (its whole previous history) */
};

struct Result {
    int64_t returns = 0, reused = 0, fresh = 0, whole = 0, failed = 0;
    int64_t duplicates = 0, samples = 0, broken = 0, waits = 0;
    int64_t to_host = 0, promoted = 0, host_lost = 0, front_clean = 0, front_unclean = 0, evicted = 0;
    std::vector<int64_t> tick_leave, tick_copy;   /* per tier tick: VRAM entries that left since the last, copies */
    std::vector<double> plan_us, evict_us;        /* the tick's copy plan; each room-making call */
};

/* overlap with another overlap size, for the comparison only: the engine always passes the scheduler's reserve. Both
 * other sizes are engine values, a prefill step (--max-num-batched-tokens) and a tick's copy batch, in entries. */
class SizedOverlap final : public bc::kv_cache::CacheMethod {
public:
    explicit SizedOverlap(int64_t entries) : entries_(entries) {}
    std::string_view name() const override { return "overlap"; }
    bool exclusive() const override { return true; }
    int64_t overlap_target(int64_t) const override { return entries_; }
    void plan_writeback(const bc::kv_cache::WritebackRequest& q, bc::kv_cache::WritebackPlan& plan) override {
        bc::kv_cache::WritebackRequest sized = q;
        sized.reserve_entries = entries_;
        inner_->plan_writeback(sized, plan);
    }
    void plan_reclaim(const bc::kv_cache::ReclaimRequest& q, bc::kv_cache::ReclaimPlan& plan) override {
        inner_->plan_reclaim(q, plan);
    }
    bool admits(const bc::kv_cache::EntryValue& in, const bc::kv_cache::EntryValue& old) const override {
        return inner_->admits(in, old);
    }

private:
    const int64_t entries_;
    const std::unique_ptr<bc::kv_cache::CacheMethod> inner_ = bc::kv_cache::make_overlap();
};

struct RigCapacity {
    int64_t block_tokens = kBlock;
    int64_t max_seqs = 16;
    int64_t interval = 64;
    int64_t snapshot_slots = 0;
    int64_t exact_grid = 0;
    bool stateful = false;
    bool exact_capacity = false;
    std::string checkpoint_policy;
    int64_t entry_bytes = 1024;
    int64_t copy_beside = -1;
};

class Carousel {
public:
    Carousel(const char* method, int gpu, int host, int convs, int each, int64_t step_tokens = 2048,
             int64_t max_copy = kMaxCopy, std::vector<int> lens = {}, int sample = 1, int concurrent = 1,
             bool chunked = false, int reply_ticks = 0, bool pace = false,
             RigCapacity capacity = {})
        : method_(method), convs_(convs), each_(each), max_copy_(max_copy), lens_(std::move(lens)), sample_(sample),
          concurrent_(concurrent), chunked_(chunked), reply_ticks_(reply_ticks), pace_(pace), capacity_(std::move(capacity)) {
        cfg_.vram_weights_mib = 1;
        cfg_.gpu_headroom_mib = 1;
        cfg_.host_pool_mib = 0;
        cfg_.max_seqs = capacity_.max_seqs;
        cfg_.checkpoint_interval = capacity_.interval;
        cfg_.checkpoint_slots = capacity_.snapshot_slots;
        cfg_.checkpoint_policy = capacity_.checkpoint_policy;
        cfg_.prefix_cache = true;
        cfg_.max_tok = step_tokens;
        const int64_t block_bytes = 2 * 2 * 2 * 8 * 2 * capacity_.block_tokens;
        const auto model = groups(capacity_.block_tokens, capacity_.stateful);
        if (capacity_.exact_capacity) {
            if (kv_.plan_groups(model, cfg_) < 0) return;
            const auto tokens = gpu * capacity_.block_tokens;
            const auto fixed = kv_.fixed_bytes();
            const __int128 bytes = (__int128)gpu * block_bytes + fixed;
            if (bytes > std::numeric_limits<int64_t>::max() - (1 << 20)) return;
            const auto max_mib = (((int64_t)bytes + (1 << 20) - 1) >> 20) + 1;
            cfg_.vram_kv_mib = kv_.pool_mib_for_tokens(tokens, max_mib);
            if (cfg_.vram_kv_mib <= 0) return;
            kv_.cap_paged_tokens(tokens);
        } else {
            cfg_.vram_kv_mib = ((int64_t)gpu * block_bytes + (1 << 20) - 1) >> 20;
        }
        if (pools_.configure(cfg_, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0 ||
            kv_.configure(model, cfg_, pools_.kv()) < 0) return;
        if (capacity_.stateful && capacity_.snapshot_slots > 0) {
            const auto bytes = kv_.checkpoint_bytes();
            if (bytes <= 0 || capacity_.snapshot_slots > std::numeric_limits<int64_t>::max() / bytes ||
                checkpoint_store_.open(bytes, bytes * capacity_.snapshot_slots) < 0)
                return;
            kv_.set_checkpoint_store(&checkpoint_store_, 0);
        }
        ok_ = pc_.configure(cfg_, &kv_, cfg_.checkpoint_interval) >= 0;
        IdleTiers::Config c;
        c.host_cap_bytes = (int64_t)host * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = capacity_.block_tokens;
        c.ckpt_bytes = kv_.checkpoint_bytes();
        c.ckpt_slots = capacity_.snapshot_slots;
        const bool by_step = std::strcmp(method_, "ov-step") == 0, by_batch = std::strcmp(method_, "ov-batch") == 0;
        const bool ranked = std::strcmp(method_, "conversation") == 0;
#ifndef BC_KV_RANKED_CUTS
        if (ranked) throw std::runtime_error("conversation requires a build with the ranked-cuts experiment");
#endif
        const bool sized = !by_step && !by_batch && !ranked &&
            std::strcmp(method_, "copy-all") && std::strcmp(method_, "overlap");
        bc::kv_cache::Window window;
        if (sized && !window.parse(method_)) { ok_ = false; return; }
        c.method = window.method(sized || by_step || by_batch || ranked ? "overlap" : method_);
        ok_ = ok_ && tiers_.configure(c) >= 0 && (host == 0 || tiers_.host_on());
        if (ok_ && sized) {
            const int64_t paged = kv_.total_blocks(G);
            // The replay's slots are small test allocations. A MiB window still
            // uses the recorded slot price, whereas a percentage uses their count.
            if (window.unit == bc::kv_cache::Window::MiB && capacity_.entry_bytes != c.entry_bytes)
                CacheMethodTestAccess::set(tiers_, bc::kv_cache::make_overlap(window, host, paged, capacity_.entry_bytes));
            else
                pc_.configure_window(tiers_, window, paged * capacity_.block_tokens);
        }
#ifdef BC_KV_RANKED_CUTS
        if (ok_ && ranked) CacheMethodTestAccess::set(tiers_, bc::kv_cache::make_conversation());
#endif
        if (ok_ && (by_step || by_batch))
            CacheMethodTestAccess::set(tiers_, std::make_unique<SizedOverlap>(
                                                   by_step ? std::max<int64_t>(1, step_tokens / capacity_.block_tokens) : max_copy));
        pc_.set_tiers(&tiers_);
        tiers_.set_drop_sink([this](const BlockHash& h) { pc_.drop_offdevice(h); });
        binding_ = std::make_unique<PCBinding<PrefixCache>>(&pc_);
        binding_->flush_fn = [this]() { return flush(); };
    }
    // Skip alternate issue opportunities to model a copy still pending at the next poll.
    void alternate(bool ahead) { alternate_ = true; ahead_ = ahead; }
    int64_t front() { return pc_.clean_front(); }
    bool ok() const { return ok_; }
    int64_t pool_blocks() { return kv_.total_blocks(G); }
    int64_t host_entries() const { return tiers_.host_capacity(); }

    std::vector<int32_t> prompt(const Step& s) const {
        std::vector<int32_t> t;
        if (s.visit) {
            /* The conversation's stream, so a longer visit extends a shorter one; then half a block that is never
             * published (the reply about to be generated). */
            for (int i = 0; i < s.entries * kBlock; ++i) t.push_back(100000 * (s.conv + 1) + i);
            for (int i = 0; i < kBlock / 2; ++i) t.push_back(7 + i);
        } else {
            for (int i = 0; i < s.entries * kBlock; ++i) t.push_back(50000000 + 100000 * s.conv + i);
        }
        return t;
    }

    struct Admission {
        int64_t cached;
        int64_t resumed;
    };

    std::optional<Admission> admit(uint64_t id, const std::vector<int32_t>& tokens) {
        restore(capacity_.exact_capacity ? id : 0, tokens);
        std::vector<std::vector<int32_t>> found;
        const CacheHit hit = pc_.lookup(tokens, {}, &found, nullptr, capacity_.stateful ? id : 0);
        int64_t resume = capacity_.stateful ? hit.n_linear_tokens : hit.n_attn_tokens;
        if (!capacity_.stateful && capacity_.exact_grid > 0) resume -= resume % capacity_.exact_grid;
        if (kv_.add_sequence(id) != RAD_OK) return std::nullopt;
        if (resume > 0) {
            // A checkpoint or exact grid may end below the longest attention hit.
            auto& blocks = found[0];
            const auto count = (size_t)(resume / capacity_.block_tokens);
            if (count < blocks.size()) blocks.resize(count);
            if (kv_.adopt(id, G, blocks, resume) != RAD_OK) {
                kv_.free_sequence(id);
                return std::nullopt;
            }
            pc_.note_adopted(tokens, {}, 0, resume);
        }
        return Admission{hit.n_attn_tokens, resume};
    }

    bool grow(uint64_t id, int64_t tokens) {
        int st = kv_.ensure(id, tokens);
        while (st == RAD_E_FULL) {
            const int64_t b = capacity_.block_tokens;
            const int64_t want = (tokens + b - 1) / b - (int64_t)kv_.block_table(id, G).size() - kv_.free_blocks(G);
            const auto t0 = std::chrono::steady_clock::now();
            const int64_t got = binding_->evict(std::max<int64_t>(8, want));
            r_.evict_us.push_back(
                std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            st = kv_.ensure(id, tokens);
            if (got <= 0) break;
        }
        return st == RAD_OK;
    }

    bool publish(uint64_t id, const std::vector<int32_t>& tokens, int64_t computed, int64_t counted) {
        return pc_.insert(id, tokens, {}, {kv_.block_table(id, G)}, computed, {}, -1, counted) == RAD_OK;
    }

    void release(uint64_t id) {
        if (kv_.has_sequence(id)) kv_.free_sequence(id);
    }

    void snapshot(uint64_t id, const std::vector<int32_t>& tokens, int64_t at, bool reply = false) {
        const int64_t b = capacity_.block_tokens;
        if (at <= 0 || at % b || (uint64_t)at > tokens.size()) return;
        BlockHash hash;
        for (int64_t pos = 0; pos < at; pos += b)
            hash = chain_block_hash(hash, tokens.data() + pos, b, nullptr, 0, pos);
        int32_t slot = -1;
        const auto reserved = reply ? pc_.reserve_reply_checkpoint(id, at, hash, &slot) :
                                      pc_.reserve_checkpoint(id, at, hash, &slot);
        if (reserved == RAD_OK) committing_.push_back(hash);
    }

    void tick(bool decode_only, int64_t remaining) {
        for (const auto& hash : committing_) pc_.commit_checkpoint(hash);
        committing_.clear();
        step(decode_only, remaining);
        pc_.begin_step();
    }

    void run(const Step& s, bool counted) {
        const std::vector<int32_t> t = prompt(s);
        const uint64_t id = next_id_++;
        const auto hit = admit(id, t);
        bool done = hit.has_value();
        if (done) {
            /* As the scheduler does: room for what the request is short of, until it fits or nothing more can go. */
            const int64_t len = (int64_t)t.size();
            int64_t upto = chunked_ ? std::min<int64_t>(len, hit->resumed + cfg_.max_tok) : len;
            for (;;) {
                done = grow(id, upto);
                if (!done || upto >= len) break;
                step(false, len - upto);
                upto = std::min<int64_t>(len, upto + cfg_.max_tok);
            }
            done = done && publish(id, t, len, hit->resumed);
        }
        /* With `concurrent_` sequences, a request keeps its blocks while the next ones run (the pool they share). */
        if (kv_.has_sequence(id)) {
            if (done && concurrent_ > 1) live_.push_back(id);
            else kv_.free_sequence(id);
        }
        while ((int)live_.size() >= concurrent_ && !live_.empty()) {
            kv_.free_sequence(live_.front());
            live_.erase(live_.begin());
        }
        if (s.visit && counted && !done) ++r_.failed;
        if (s.visit && counted && done) {
            ++r_.returns;
            r_.reused += hit->resumed;
            r_.fresh += (int64_t)t.size() - hit->resumed;
            if (hit->resumed >= s.prev * kBlock) ++r_.whole;   /* the entire previous history */
        }
        step();
        for (int k = 0; k < reply_ticks_; ++k) step(/*decode_only=*/true);
        /* The whole-cache checks every `sample_` requests (every one at the small sizes). */
        if (++reqs_ % sample_ != 0) return;
        check();
    }

    void check() {
        const InvariantReport rep = CacheMethodTestAccess::check(tiers_, pc_, {});
        r_.broken += rep.clean() ? 0 : 1;
        if (!rep.clean() && r_.broken == 1) std::fprintf(stderr, "%s: %s\n", method_, rep.first.c_str());
        ++r_.samples;
        for (int c = 0; c < convs_; ++c)
            for (const BlockHash& h : chain(c)) r_.duplicates += pc_.indexed(h) && tiers_.droppable(h);
    }

    Result result() {
        const IdleTiers::Stats s = tiers_.stats();
        r_.to_host = s.to_host;
        r_.promoted = s.promoted;
        r_.host_lost = s.host_drops;
        r_.front_clean = s.front_clean;
        r_.front_unclean = s.front_unclean;
        r_.evicted = pc_.stats().evictions;
        return r_;
    }

private:
    /* The conversation's chain as far as it has grown (lens_), or its fixed length. */
    const std::vector<BlockHash>& chain(int c) {
        if ((int)chains_.size() <= c) chains_.resize((size_t)c + 1);
        const int n = lens_.empty() ? each_ : lens_[(size_t)c];
        std::vector<BlockHash>& ch = chains_[(size_t)c];
        if ((int)ch.size() < n) {
            const std::vector<int32_t> t = prompt({ true, c, n, 0 });
            ch.clear();
            BlockHash p;
            for (int b = 0; b < n; ++b) {
                p = chain_block_hash(p, t.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
                ch.push_back(p);
            }
        }
        return ch;
    }

    /* The engine's bounded flush (Engine::flush_copies): land what is waiting, batch by batch. */
    bool flush() {
        bool landed = false;
        for (int round = 0; round < 64 && pc_.writeback_waiting(); ++round) {
            std::vector<TierJob> v;
            pc_.plan_writeback(max_copy_, &v);
            if (v.empty()) break;
            for (const TierJob& j : v) tiers_.report(j, true);
            landed = true;
        }
        if (landed) ++r_.waits;     /* a room-making call that had to wait for copies */
        return landed;
    }
    void restore(uint64_t id, const std::vector<int32_t>& t) {
        Request q;
        q.id = id;
        q.prompt = t;
        RestoreResult res{};
        const std::vector<BlockHash> want = binding_->restore_plan(q, 0, false, &res);
        std::vector<TierJob> jobs;
        for (const BlockHash& h : want) {
            TierJob j;
            if (!tiers_.plan_promote(h, &j)) break;
            jobs.push_back(std::move(j));
        }
        std::vector<int32_t> ids;
        const int64_t m = kv_.reserve_blocks(G, (int64_t)jobs.size(), &ids);
        for (size_t i = 0; i < jobs.size(); ++i) {
            TierJob& j = jobs[i];
            j.started = (int64_t)i < m;
            j.blocks.clear();
            if (j.started) j.blocks.push_back(ids[i]);
            tiers_.report(j, j.started, rad_mono_ns());
            if (!j.started) continue;
            if (pc_.rebind(j.key, j.blocks) != RAD_OK) {
                kv_.release_block(G, j.blocks[0]);
                pc_.abandon(j.key);
            }
        }
        pc_.settle();
    }
    /* What the engine does around a step: copies planned and landed, the capacity pass, the reserve trim. */
    void step(bool decode_only = false, int64_t remaining = 0) {
        const int64_t leave = pc_.stats().drops + pc_.stats().evictions, copied = tiers_.stats().to_host;
        r_.tick_leave.push_back(leave - last_leave_);
        r_.tick_copy.push_back(copied - last_copy_);
        last_leave_ = leave;
        last_copy_ = copied;
        std::vector<TierJob> v;
        const auto t0 = std::chrono::steady_clock::now();
        const auto beside = capacity_.copy_beside < 0 ? max_copy_ : std::min(max_copy_, capacity_.copy_beside);
        int64_t limit = decode_only ? beside : bc::kv_cache::prefill_copy_limit(
            beside, max_copy_, capacity_.block_tokens, cfg_.max_tok, remaining);
        if (alternate_) {
            if (remaining && ++polls_ % 2 == 0) limit = 0;
            else limit = ahead_ ? bc::kv_cache::prefill_copy_limit(max_copy_ / 4, max_copy_, capacity_.block_tokens, cfg_.max_tok, remaining)
                                : max_copy_ / 4;
        }
        if (limit && pc_.writeback_waiting()) pc_.plan_writeback(limit, &v, pace_ && decode_only);
        r_.plan_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        for (const TierJob& j : v) tiers_.report(j, true);
        if (tiers_.starved()) {
            v.clear();
            tiers_.plan(8, &v);
            for (const TierJob& j : v) tiers_.report(j, true);
            pc_.settle();
        }
        const int64_t total = kv_.total_blocks(G), reserve = total / 4;
        pc_.note_reserve(G, reserve);
        const int64_t short_by = reserve - (total - kv_.held_blocks(G));
        if (short_by > 0) {
            const auto t0 = std::chrono::steady_clock::now();
            (void)pc_.trim(short_by);
            r_.evict_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
    }

    const char* method_;
    int convs_, each_;
    int64_t max_copy_;
    std::vector<int> lens_;
    int sample_;
    int concurrent_;
    bool chunked_;
    int reply_ticks_;
    bool pace_;
    RigCapacity capacity_;
    bool alternate_ = false, ahead_ = false;
    int polls_ = 0;
    int64_t last_leave_ = 0, last_copy_ = 0;
    std::vector<uint64_t> live_;
    int64_t reqs_ = 0;
    bool ok_ = false;
    Config cfg_;
    Pools pools_;
    CheckpointStore checkpoint_store_;
    KVManager kv_;
    PrefixCache pc_;
    IdleTiers tiers_;
    std::unique_ptr<PCBinding<PrefixCache>> binding_;
    std::vector<std::vector<BlockHash>> chains_;
    std::vector<BlockHash> committing_;
    uint64_t next_id_ = 1;
    Result r_;
};

}  // namespace bc::kv_cache::test

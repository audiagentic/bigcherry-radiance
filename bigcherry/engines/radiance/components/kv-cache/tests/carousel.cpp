/* carousel.cpp -- the retention comparison the cache methods are judged on, card-free (RSC30).
 *
 *   bc_kv_cache_carousel [gpu host conversations entries-each cycles [carousel|zipf|hot [grow [seed]]]]
 *   bc_kv_cache_carousel production SCALE [HOST WS PATTERN [TICKS [SEED [pace]]]]   the grid at 1/SCALE, or one
 *                                     cell of it; TICKS more tier ticks after each request (its reply's decode-only
 *                                     steps), SEED the schedule's (0); `pace`: no copy the front does not need beside
 *                                     a decode-only step (PrefixCache::plan_writeback)
 *
 * A fixed set of conversations is visited, cycle after cycle, each visit its whole history plus a short new turn, with
 * a fresh competitor prompt between visits. The working set is larger than the host tier alone and fits VRAM and host
 * together only without duplicates, which is where a method that keeps host memory for capacity should reuse more.
 * Every request goes the engine's way: restore through PCBinding::restore_plan, the promotions reported and rebound,
 * the drops settled, a lookup, room made through PCBinding::evict, the publish, then the step's tier work (copies
 * planned and landed, the capacity pass, the scheduler's reserve trim).
 *
 * The schedule is generated before the run and is the same for every method, and no fault is injected. Per method it
 * reports reused tokens on returning visits, fresh prefill tokens, visits that reused their whole history, copies to
 * host and back, host entries given up, the room-making calls that had to wait for copies, how often the entry next to
 * leave VRAM had its copy, and duplicate host entries. The invariants (invariants.h) are checked as it runs. Two
 * oracles with no engine in the way, LRU and Belady, bound what the same capacity could reuse.
 *
 * overlap keeps the scheduler's reserve as its overlap. ov-step and ov-batch are the same method with a prefill step or
 * a copy batch as the size; they exist only here. */
#include "invariants.h"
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
#include <list>
#include <set>
#include <unordered_map>
#include <vector>

using namespace rad;

namespace {
constexpr int kBlock = 16;
/* Copies a tick may plan, as the engine sizes it at the production config (TierExec::sizes: four staging batches,
 * the batch clamped to its floor of 64 entries at the 27B entry size): 256. */
constexpr int64_t kMaxCopy = 256;
constexpr int32_t G = 1;
/* Tier ticks after each request's own, standing for the decode steps of its reply (production TICKS): copies the
 * engine makes between requests. */
int g_reply_ticks = 0;
uint64_t g_seed = 0;      /* production SEED */
bool g_pace = false;      /* production `pace` */

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 2;
    k.decl.head_dim = 8;
    k.block_size = kBlock;
    k.layers = { 0, 1 };
    return { KVGroupInfo{}, k };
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

class Carousel {
public:
    Carousel(const char* method, int gpu, int host, int convs, int each, int64_t step_tokens = 2048,
             int64_t max_copy = kMaxCopy, std::vector<int> lens = {}, int sample = 1, int concurrent = 1,
             bool chunked = false)
        : method_(method), convs_(convs), each_(each), max_copy_(max_copy), lens_(std::move(lens)), sample_(sample),
          concurrent_(concurrent), chunked_(chunked) {
        cfg_.vram_weights_mib = 1;
        cfg_.gpu_headroom_mib = 1;
        cfg_.host_pool_mib = 0;
        cfg_.max_seqs = 16;
        cfg_.checkpoint_interval = 64;
        cfg_.checkpoint_slots = 0;
        cfg_.prefix_cache = true;
        cfg_.max_tok = step_tokens;
        const int64_t block_bytes = 2 * 2 * 2 * 8 * 2 * kBlock;   /* layers x k,v x heads x dim x bf16 x tokens */
        cfg_.vram_kv_mib = ((int64_t)gpu * block_bytes + (1 << 20) - 1) >> 20;
        ok_ = pools_.configure(cfg_, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) >= 0 &&
              kv_.configure(groups(), cfg_, pools_.kv()) >= 0 &&
              pc_.configure(cfg_, &kv_, cfg_.checkpoint_interval) >= 0;
        IdleTiers::Config c;
        c.host_cap_bytes = (int64_t)host * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        const bool by_step = std::strcmp(method_, "ov-step") == 0, by_batch = std::strcmp(method_, "ov-batch") == 0;
        const bool sized = !by_step && !by_batch && std::strcmp(method_, "copy-all") && std::strcmp(method_, "overlap");
        bc::kv_cache::Window window;
        if (sized && !window.parse(method_)) { ok_ = false; return; }
        c.method = window.method(sized || by_step || by_batch ? "overlap" : method_);
        ok_ = ok_ && tiers_.configure(c) >= 0 && tiers_.host_on();
        if (ok_ && sized) pc_.configure_window(tiers_, window, kv_.total_blocks(G) * kBlock);
        if (ok_ && (by_step || by_batch))
            CacheMethodTestAccess::set(tiers_, std::make_unique<SizedOverlap>(
                                                   by_step ? std::max<int64_t>(1, step_tokens / kBlock) : max_copy));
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

    void run(const Step& s, bool counted) {
        const std::vector<int32_t> t = prompt(s);
        restore(t);
        std::vector<std::vector<int32_t>> found;
        const CacheHit hit = pc_.lookup(t, {}, &found);
        const uint64_t id = next_id_++;
        /* Admitted and published, or not: reuse counts only for a request that completed. */
        bool done = kv_.add_sequence(id) == RAD_OK;
        if (done && hit.n_attn_tokens > 0 && kv_.adopt(id, G, found[0], hit.n_attn_tokens) != RAD_OK) done = false;
        if (done && hit.n_attn_tokens > 0) pc_.note_adopted(t, {}, 0, hit.n_attn_tokens);
        if (done) {
            /* As the scheduler does: room for what the request is short of, until it fits or nothing more can go. With
             * `chunked_`, the prompt is admitted a step (--max-num-batched-tokens) at a time with a tier tick between
             * steps, as the engine prefills it; otherwise all at once. */
            const int64_t len = (int64_t)t.size();
            int64_t upto = chunked_ ? std::min<int64_t>(len, hit.n_attn_tokens + cfg_.max_tok) : len;
            int st = RAD_OK;
            for (;;) {
                st = kv_.ensure(id, upto);
                while (st == RAD_E_FULL) {
                    const int64_t want = (upto + kBlock - 1) / kBlock - (int64_t)kv_.block_table(id, G).size() -
                                         kv_.free_blocks(G);
                    const auto t0 = std::chrono::steady_clock::now();
                    const int64_t got = binding_->evict(std::max<int64_t>(8, want));
                    r_.evict_us.push_back(
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
                    st = kv_.ensure(id, upto);
                    if (got <= 0) break;
                }
                if (st != RAD_OK || upto >= len) break;
                step(false, len - upto);
                upto = std::min<int64_t>(len, upto + cfg_.max_tok);
            }
            done = st == RAD_OK && pc_.insert(id, t, {}, { kv_.block_table(id, G) }, (int64_t)t.size(), {}, -1,
                                              hit.n_attn_tokens) == RAD_OK;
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
            r_.reused += hit.n_attn_tokens;
            r_.fresh += (int64_t)t.size() - hit.n_attn_tokens;
            if (hit.n_attn_tokens >= s.prev * kBlock) ++r_.whole;   /* the entire previous history */
        }
        step();
        for (int k = 0; k < g_reply_ticks; ++k) step(/*decode_only=*/true);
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
    void restore(const std::vector<int32_t>& t) {
        Request q;
        q.id = next_id_;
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
        int64_t limit = max_copy_;
        if (alternate_) {
            if (remaining && ++polls_ % 2 == 0) limit = 0;
            else limit = ahead_ ? bc::kv_cache::prefill_copy_limit(max_copy_ / 4, max_copy_, kBlock, cfg_.max_tok, remaining)
                                : max_copy_ / 4;
        }
        if (limit && pc_.writeback_waiting()) pc_.plan_writeback(limit, &v, g_pace && decode_only);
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
    bool alternate_ = false, ahead_ = false;
    int polls_ = 0;
    int64_t last_leave_ = 0, last_copy_ = 0;
    std::vector<uint64_t> live_;
    int64_t reqs_ = 0;
    bool ok_ = false;
    Config cfg_;
    Pools pools_;
    KVManager kv_;
    PrefixCache pc_;
    IdleTiers tiers_;
    std::unique_ptr<PCBinding<PrefixCache>> binding_;
    std::vector<std::vector<BlockHash>> chains_;
    uint64_t next_id_ = 1;
    Result r_;
};

struct Random {
    uint64_t x;
    uint64_t next() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }
    int between(int lo, int hi) { return lo + (int)(next() % (uint64_t)(hi - lo + 1)); }
};
}  // namespace

/* Upper bounds on the same schedule, with no engine in the way: an entry is a (conversation, block) or a competitor
 * block; a request reuses the prefix of its chain that is held anywhere. LRU: VRAM and host as one disjoint list,
 * VRAM the most recent part, an entry copied to the host exactly when it leaves VRAM and brought back when hit.
 * Belady: the same combined capacity, giving up the entry used again furthest in the future (prefix closure
 * ignored, so this bounds it from above). */
struct Oracle {
    int64_t returns = 0, reused = 0, fresh = 0, whole = 0, copies = 0, restores = 0, lost = 0;
};

Oracle oracle(const std::vector<Step>& schedule, int convs, int each, int64_t vram, int64_t host, bool belady) {
    auto keys = [&](const Step& s) {
        std::vector<uint64_t> k;
        const int n = s.entries;
        for (int b = 0; b < n; ++b)
            k.push_back(s.visit ? ((uint64_t)s.conv << 20) | (uint64_t)b
                                : (1ull << 40) | ((uint64_t)s.conv << 20) | (uint64_t)b);
        return k;
    };
    Oracle o;
    std::unordered_map<uint64_t, std::vector<size_t>> uses;   /* request indices, latest last */
    for (size_t i = schedule.size(); i-- > 0;)
        for (uint64_t k : keys(schedule[i])) uses[k].push_back(i);
    std::list<uint64_t> lv, lh;                                /* LRU: front most recent */
    std::unordered_map<uint64_t, std::pair<bool, std::list<uint64_t>::iterator>> at;   /* in VRAM?, place */
    std::set<std::pair<size_t, uint64_t>> by_next;              /* Belady: (next use, key) */
    std::unordered_map<uint64_t, size_t> next_of;
    const size_t never = (size_t)-1;
    for (size_t i = 0; i < schedule.size(); ++i) {
        const Step& s = schedule[i];
        const std::vector<uint64_t> k = keys(s);
        int64_t hit = 0;
        while (hit < (int64_t)k.size() && (belady ? next_of.count(k[(size_t)hit]) : at.count(k[(size_t)hit]))) ++hit;
        if (s.visit && i >= (size_t)(2 * convs)) {
            ++o.returns;
            o.reused += hit * kBlock;
            o.fresh += (int64_t)k.size() * kBlock + kBlock / 2 - hit * kBlock;
            if (hit >= s.prev) ++o.whole;
        }
        for (uint64_t key : k) {
            std::vector<size_t>& u = uses[key];
            if (!u.empty() && u.back() == i) u.pop_back();
        }
        if (belady) {
            for (uint64_t key : k) {
                auto n = next_of.find(key);
                if (n != next_of.end()) by_next.erase({ n->second, key });
                const size_t nx = uses[key].empty() ? never : uses[key].back();
                next_of[key] = nx;
                by_next.insert({ nx, key });
            }
            while ((int64_t)by_next.size() > vram + host) {
                auto last = std::prev(by_next.end());
                next_of.erase(last->second);
                by_next.erase(last);
                ++o.lost;
            }
            continue;
        }
        /* Deepest first to the front, so the chain's first block ends most recent (as the engine stamps it). */
        for (size_t b = k.size(); b-- > 0;) {
            auto a = at.find(k[b]);
            if (a != at.end()) {
                if (!a->second.first) ++o.restores;
                (a->second.first ? lv : lh).erase(a->second.second);
            }
            lv.push_front(k[b]);
            at[k[b]] = { true, lv.begin() };
        }
        while ((int64_t)lv.size() > vram) {
            const uint64_t key = lv.back();
            lv.pop_back();
            lh.push_front(key);
            at[key] = { false, lh.begin() };
            ++o.copies;
        }
        while ((int64_t)lh.size() > host) {
            at.erase(lh.back());
            lh.pop_back();
            ++o.lost;
        }
    }
    return o;
}

/* Which conversation returns. carousel: every one in a fixed order. zipf: conversation k with weight 1/(k+1).
 * hot: a fifth of them take four visits in five, the rest share the remainder evenly. The first cycle visits each
 * once in order (the fill) whatever the pattern; the pattern has its own generator, apart from the competitors'. */
std::vector<int> returns_of(const char* pattern, int convs, int visits, uint64_t seed) {
    std::vector<int> v;
    Random rng{ 0x9e3779b97f4a7c15ull ^ (seed * 0x2545f4914f6cdd1dull) };
    std::vector<double> w((size_t)convs);
    const int hot = std::max(1, convs / 5);
    for (int c = 0; c < convs; ++c)
        w[(size_t)c] = std::strcmp(pattern, "zipf") == 0 ? 1.0 / (c + 1)
                     : std::strcmp(pattern, "hot") == 0   ? (c < hot ? 0.8 / hot : 0.2 / (convs - hot))
                                                          : 1.0;
    double sum = 0;
    for (double x : w) sum += x;
    for (int i = 0; i < visits; ++i) {
        if (std::strcmp(pattern, "carousel") == 0) {
            v.push_back(i % convs);
            continue;
        }
        double r = (double)(rng.next() >> 11) / (double)(1ull << 53) * sum;
        int c = 0;
        while (c + 1 < convs && r >= w[(size_t)c]) r -= w[(size_t)c++];
        v.push_back(c);
    }
    return v;
}

constexpr const char* kMethods[] = { "copy-all", "overlap", "ov-step", "ov-batch",
                                  "auto", "reserve", "responsive", "3x reserve", "10% kv", "2048mib", "all" };

std::vector<Step> schedule_of(const char* pattern, const std::vector<int>& first, int grow, int cycles, int cmin,
                              int cmax, uint64_t seed) {
    const int convs = (int)first.size();
    Random rng{ 0x2545f4914f6cdd1dull ^ (seed * 0x9e3779b97f4a7c15ull) };
    const std::vector<int> back = returns_of(pattern, convs, (cycles - 1) * convs, seed);
    std::vector<int> length((size_t)convs, 0);
    std::vector<Step> schedule;
    for (int i = 0; i < cycles * convs; ++i) {
        const int c = i < convs ? i : back[(size_t)(i - convs)];
        const int prev = length[(size_t)c];
        length[(size_t)c] = prev == 0 ? first[(size_t)c] : prev + grow;
        schedule.push_back({ true, c, length[(size_t)c], prev });
        schedule.push_back({ false, i, rng.between(cmin, cmax), 0 });
    }
    return schedule;
}

template <class T>
T quantile(std::vector<T> x, double q) {
    if (x.empty()) return T{};
    std::sort(x.begin(), x.end());
    return x[std::min(x.size() - 1, (size_t)(q * (double)x.size()))];
}

void header() {
    std::printf("%-12s %10s %10s %11s %6s %8s %7s %8s %6s %13s %8s %7s %7s\n", "", "reused", "fresh", "whole",
                "failed", "to_host", "back", "hostlost", "waits", "front ok/not", "dup", "wall s", "evicted");
}

void oracles(const std::vector<Step>& schedule, int convs, int64_t vram, int64_t host) {
    for (const bool belady : { false, true }) {
        const Oracle o = oracle(schedule, convs, 0, vram, host, belady);
        std::printf("%-12s %10lld %10lld %5lld/%-5lld %6s %8s %7s %8lld\n", belady ? "oracle:bel" : "oracle:lru",
                    (long long)o.reused, (long long)o.fresh, (long long)o.whole, (long long)o.returns, "-",
                    belady ? "-" : std::to_string(o.copies).c_str(),
                    belady ? "-" : std::to_string(o.restores).c_str(), (long long)o.lost);
    }
}

/* One method over one schedule; `lens` are the conversations' final lengths, `each` the longest. */
void measure(const char* method, const std::vector<Step>& schedule, int gpu, int host, const std::vector<int>& lens,
             int64_t step, int64_t max_copy, int sample, int concurrent, bool chunked, int* bad) {
    const int convs = (int)lens.size();
    const auto t0 = std::chrono::steady_clock::now();
    Carousel c(method, gpu, host, convs, 0, step, max_copy, lens, sample, concurrent, chunked);
    if (!c.ok()) {
        std::fprintf(stderr, "%s: setup failed\n", method);
        ++*bad;
        return;
    }
    for (size_t i = 0; i < schedule.size(); ++i) c.run(schedule[i], i >= (size_t)(2 * convs));
    c.check();
    const Result r = c.result();
    std::printf("%-12s %10lld %10lld %5lld/%-5lld %6lld %8lld %7lld %8lld %6lld %6lld/%-6lld %8lld %7.1f %7lld%s\n", method,
                (long long)r.reused, (long long)r.fresh, (long long)r.whole, (long long)r.returns, (long long)r.failed,
                (long long)r.to_host, (long long)r.promoted, (long long)r.host_lost, (long long)r.waits,
                (long long)r.front_clean, (long long)r.front_unclean,
                (long long)(r.samples ? r.duplicates / r.samples : 0),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), (long long)r.evicted,
                r.broken ? "  INVARIANT BROKEN" : "");
    std::printf("  per tick: entries leaving VRAM median %lld p99 %lld max %lld, copies median %lld p99 %lld (cap %lld); "
                "copy plan us median %.1f p99 %.1f; room-making us median %.1f p99 %.1f\n",
                (long long)quantile(r.tick_leave, 0.5), (long long)quantile(r.tick_leave, 0.99),
                (long long)quantile(r.tick_leave, 1.0), (long long)quantile(r.tick_copy, 0.5),
                (long long)quantile(r.tick_copy, 0.99), (long long)max_copy, quantile(r.plan_us, 0.5),
                quantile(r.plan_us, 0.99), quantile(r.evict_us, 0.5), quantile(r.evict_us, 0.99));
    std::fflush(stdout);
    *bad += r.broken > 0;
}

/* `grow`: each visit adds that many entries to its conversation (turns accumulate); 0: the history stays as it is. */
void compare(int gpu, int host, int convs, int each, int cycles, int* bad, const char* pattern, int grow,
             uint64_t seed = 0) {
    const std::vector<int> first((size_t)convs, each);
    const std::vector<Step> schedule = schedule_of(pattern, first, grow, cycles, 4, 24, seed);
    std::vector<int> lens((size_t)convs, 0);
    for (const Step& s : schedule)
        if (s.visit) lens[(size_t)s.conv] = s.entries;
    std::printf("\ngpu %d entries (cache part %d after the scheduler's quarter), host %d, working set %d (%d x %d%s), "
                "%d cycles, returns %s, seed %llu\n", gpu, gpu - gpu / 4, host, convs * each, convs, each,
                grow ? (", +" + std::to_string(grow) + " a visit").c_str() : "", cycles, pattern,
                (unsigned long long)seed);
    header();
    oracles(schedule, convs, gpu - gpu / 4, host);
    for (const char* method : kMethods)
        measure(method, schedule, gpu, host, lens, 2048, kMaxCopy, 1, 1, false, bad);
}

/* Production geometry, layouts/radiance/production/qwen27b-tp3-long-q8.yaml: about 942K tokens of KV (58,880 entries; the
 * scheduler keeps a quarter free), max-model-len 262,144, 8 sequences, a 2,048-token step, 256 copies a tick; a host
 * tier of 131,072 entries (auto: every session at full context, ~98 GiB) or a smaller 65,536 / 32,768. Conversations
 * of 2k / 4k / 8k / 16k entries (32K-262K tokens), growing by a 1K-token turn a visit; competitors of 1K-16K tokens;
 * 8 sequences hold their blocks at once; as many conversations as make the working set 1.5x and 3x host + VRAM.
 * Every size is divided by `scale`, so the ratios stay the same. */
void production(int scale, int* bad, int only_host, double only_ws, const char* only_pattern) {
    const int gpu = 58880 / scale, usable = gpu - gpu / 4;
    const int64_t step = std::max<int64_t>(kBlock, 2048 / scale), max_copy = std::max<int64_t>(1, 256 / scale);
    const int sizes[] = { 2048 / scale, 4096 / scale, 8192 / scale, 16384 / scale };
    const int grow = std::max(1, 64 / scale), cmin = std::max(1, 64 / scale), cmax = std::max(2, 1024 / scale);
    const int mean = (sizes[0] + sizes[1] + sizes[2] + sizes[3]) / 4, cycles = 4;
    std::printf("production geometry / %d: gpu %d entries (%d usable), step %lld tokens, %lld copies a tick, 8 sequences, "
                "conversations %d/%d/%d/%d entries +%d a visit, competitors %d-%d entries, %d cycles, %d more ticks after each request, seed %llu%s\n", scale, gpu,
                usable, (long long)step, (long long)max_copy, sizes[0], sizes[1], sizes[2], sizes[3], grow, cmin, cmax,
                cycles, g_reply_ticks, (unsigned long long)g_seed,
                g_pace ? ", paced beside decode-only steps" : "");
    for (const int host_full : { 131072, 65536, 32768 })
        for (const double ws : only_ws > 0 ? std::vector<double>{ only_ws } : std::vector<double>{ 1.5, 3.0 })
            for (const char* pattern : { "carousel", "zipf", "hot" }) {
                if (only_host && host_full != only_host) continue;
                if (only_pattern && std::strcmp(pattern, only_pattern) != 0) continue;
                const int host = host_full / scale;
                const int convs = (int)((ws * (host + gpu) + mean - 1) / mean);
                std::vector<int> first;
                for (int c = 0; c < convs; ++c) first.push_back(sizes[c % 4]);
                const std::vector<Step> schedule = schedule_of(pattern, first, grow, cycles, cmin, cmax, g_seed);
                std::vector<int> lens((size_t)convs, 0);
                for (const Step& s : schedule)
                    if (s.visit) lens[(size_t)s.conv] = s.entries;
                int64_t ws_entries = 0;
                for (const int n : lens) ws_entries += n;
                std::printf("\nhost %d entries, working set %lld entries in %d conversations (%.1fx host+gpu), "
                            "returns %s\n", host, (long long)ws_entries, convs, (double)ws_entries / (host + gpu),
                            pattern);
                header();
                oracles(schedule, convs, usable, host);
                const int sample = std::max<int>(1, (int)schedule.size() / 40);
                for (const char* method : kMethods)
                    measure(method, schedule, gpu, host, lens, step, max_copy, sample, 8, true, bad);
            }
}

int main(int argc, char** argv) {
    int bad = 0;
    if (argc == 2 && std::strcmp(argv[1], "recent") == 0) {
        // Q27B's 40 files and 18 returns, rounded to 38,400 tokens a file.
        constexpr int blocks = 2400;
        Carousel c("overlap", 32768, 49152, 40, blocks, 2048, 256, {}, 5, 1, true);
        if (!c.ok()) return 1;
        auto visit = [&](int file, bool repeat) {
            const auto before = c.result().reused;
            c.run({true, file, blocks, repeat ? blocks : 0}, repeat);
            const auto hit = c.result().reused - before;
            if (repeat) std::printf("file %d reused %lld\n", file, (long long)hit);
            return hit;
        };
        for (int i = 0; i < 40; ++i) {
            if (i == 20) for (int j = 3; j <= 5; ++j) visit(j, true);
            visit(i, false);
            if (i >= 6 && i <= 8) visit(i, true);
        }
        for (int first : {39, 14, 24, 2})
            for (int i = first; i > first - 3; --i) {
                const auto hit = visit(i, true);
                if (hit != ((first == 39 || first == 24) ? blocks * kBlock : 0)) ++bad;
            }
        c.check();
        const auto r = c.result();
        std::printf("failed %lld broken %lld waits %lld\n", (long long)r.failed, (long long)r.broken, (long long)r.waits);
        return bad || r.failed || r.broken || r.waits;
    }
    if (argc == 2 && std::strcmp(argv[1], "lookahead") == 0) {
        using bc::kv_cache::prefill_copy_limit;
        if (prefill_copy_limit(294, 1176, 4, 2048, 0) != 294 ||
            prefill_copy_limit(294, 1176, 4, 2048, 1201) != 301 ||
            prefill_copy_limit(294, 1176, 4, 2048, 32768) != 1176 ||
            prefill_copy_limit(294, 700, 4, 2048, 32768) != 700) return 1;
        Result baseline;
        for (bool ahead : {false, true}) {
            // Preserve entry counts and staging capacity. The host fake has no recurrent snapshots.
            Carousel c("overlap", 131072, 226082, 28, 9500, 512 * kBlock, 1176, {}, 28, 1, true);
            if (!c.ok()) return 1;
            c.alternate(ahead);
            int64_t first = 0;
            for (int i = 0; i < 28; ++i) {
                c.run({true, i, 9500, 0}, false);
                if (i == 0) first = c.front();
                if (ahead && i == 9 && c.front() <= first) return 1;
                std::printf("ahead=%d fill=%d clean=%lld waits=%lld\n", ahead, i + 1, (long long)c.front(), (long long)c.result().waits);
            }
            for (int i : {0, 4, 8, 12, 16, 20, 24, 27}) c.run({true, i, 9500, 9500}, true);
            c.check();
            const auto r = c.result();
            std::printf("ahead=%d reused=%lld waits=%lld broken=%lld failed=%lld\n", ahead, (long long)r.reused,
                        (long long)r.waits, (long long)r.broken, (long long)r.failed);
            if (r.broken || r.failed || r.returns != 8) return 1;
            if (!ahead) baseline = r;
            else if (r.waits >= baseline.waits || r.reused != baseline.reused) return 1;
        }
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "production") == 0) {
        g_reply_ticks = argc > 6 ? std::max(0, std::atoi(argv[6])) : 0;
        g_seed = argc > 7 ? (uint64_t)std::atoll(argv[7]) : 0;
        g_pace = argc > 8 && std::strcmp(argv[8], "pace") == 0;
        production(argc > 2 ? std::atoi(argv[2]) : 1, &bad, argc > 3 ? std::atoi(argv[3]) : 0,
                   argc > 4 ? std::atof(argv[4]) : 0, argc > 5 ? argv[5] : nullptr);
        return bad ? 1 : 0;
    }
    if (argc > 5) {
        compare(std::atoi(argv[1]), std::atoi(argv[2]), std::atoi(argv[3]), std::atoi(argv[4]), std::atoi(argv[5]),
                &bad, argc > 6 ? argv[6] : "carousel", argc > 7 ? std::atoi(argv[7]) : 0,
                argc > 8 ? (uint64_t)std::atoll(argv[8]) : 0);
    } else {
        for (const int grow : { 0, 2 })
            for (const char* pattern : { "carousel", "zipf", "hot" })
                for (const int host : { 512, 1024, 2048 })
                    for (const auto& [convs, each] : { std::pair{ 16, 64 }, std::pair{ 22, 64 }, std::pair{ 30, 48 } })
                        compare(512, host, convs, each, 6, &bad, pattern, grow);
    }
    std::printf("\nreused/fresh: prompt tokens over returning visits (the first cycle fills); whole: visits reusing their "
                "entire previous history; failed: returns not admitted (not counted in reused/fresh); to_host/back: "
                "entries copied out / restored; hostlost: host entries the tier gave up (oracles: entries lost); waits: "
                "room-making calls that waited for copies; front ok/not: reclaims whose first entry had / had not its "
                "copy; dup: copies of resident entries, averaged over the samples; evicted: VRAM entries the cache removed "
                "rather than demoted; ov-step, ov-batch: overlap with a prefill step, or a tick's copy batch, as its "
                "size instead of the scheduler's reserve\n");
    return bad ? 1 : 0;
}

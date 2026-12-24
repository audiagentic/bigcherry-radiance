/* cost_bench.cpp -- step-thread CPU cost of the host KV tier at about a million cache entries, card-free.
 *
 *   bc_kv_cache_cost_bench [method] [ticks]        method: copy-all (default) or overlap; with rad0133 composed,
 *                                                  also conversation (here and in `steps`)
 *   bc_kv_cache_cost_bench held [entries]          overlap's admission with the oldest host-only leaves protected
 *   bc_kv_cache_cost_bench append                  early publication (--prefix-cache-early-publish): one checkpoint's
 *                                                  append (4,096 tokens) at prompt depths of 4K, 64K and 262K
 *   bc_kv_cache_cost_bench steps METHOD POOL HOST [TURNS [QUIET]]   the reuse workload's shape (conversations of 64
 *                                                  shared and 192 own entries, twice the pool) at POOL and HOST
 *                                                  entries: each turn a conversation returns and grows, then QUIET
 *                                                  (64) decode steps publish nothing. The tier tick of a decode step
 *                                                  is timed apart, with how often it planned and copied
 *
 * The cache is filled with deep chains (64 conversations of 8,192 entries) and wide trees (16 shared heads of 64
 * entries with 128 branches of 192 entries each), about 860,000 entries in a pool a little larger and a host tier half
 * its size. Each tick then does what the engine's step does around the tier: one conversation goes on by a turn of 16
 * entries (making room the way the engine does when the pool is full), the write-back plan and its landing, the
 * capacity pass, and a trim. Each phase is timed per tick, and heap allocations are counted; "tier tick" is the
 * write-back plan with its landing, the capacity pass and the settle together. */
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"
#include "sched/mem_iface.h"
#ifdef BC_KV_RANKED_CUTS
#include "invariants.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string>
#include <vector>

static std::atomic<uint64_t> g_allocs{ 0 };
void* operator new(std::size_t n) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace rad;

namespace {
constexpr int kBlock = 16;
constexpr int32_t G = 1;

/* The tier with `c`'s method, or the unregistered conversation method put in its place. */
int configure_tier(IdleTiers& tiers, IdleTiers::Config c) {
#ifdef BC_KV_RANKED_CUTS
    if (c.method == "conversation") {
        c.method = "overlap";
        const int rc = tiers.configure(c);
        if (rc >= 0) CacheMethodTestAccess::set(tiers, bc::kv_cache::make_conversation());
        return rc;
    }
#endif
    return tiers.configure(c);
}

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 1;
    k.decl.head_dim = 2;
    k.block_size = kBlock;
    k.layers = { 0 };
    return { KVGroupInfo{}, k };
}

struct Phase {
    const char* name;
    std::vector<double> us;
    std::vector<uint64_t> allocs;
    void add(double t, uint64_t a) { us.push_back(t); allocs.push_back(a); }
    void print() {
        if (us.empty()) return;
        std::vector<double> s = us;
        std::sort(s.begin(), s.end());
        std::vector<uint64_t> a = allocs;
        std::sort(a.begin(), a.end());
        std::printf("  %-14s median %9.1f us  p99 %9.1f us  max %9.1f us  allocs median %6llu max %8llu\n", name,
                    s[s.size() / 2], s[std::min(s.size() - 1, s.size() * 99 / 100)], s.back(),
                    (unsigned long long)a[a.size() / 2], (unsigned long long)a.back());
    }
};

template <class F> void timed(Phase& p, F&& f) {
    const uint64_t a0 = g_allocs.load(std::memory_order_relaxed);
    const auto t0 = std::chrono::steady_clock::now();
    f();
    const auto t1 = std::chrono::steady_clock::now();
    p.add(std::chrono::duration<double, std::micro>(t1 - t0).count(), g_allocs.load(std::memory_order_relaxed) - a0);
}

/* Conversation `c` up to `blocks` entries: tokens depend on (head, branch, position), so a longer prompt extends a
 * shorter one and branches share their head. */
std::vector<int32_t> tokens_of(int head, int branch, int head_blocks, int blocks) {
    std::vector<int32_t> t((size_t)blocks * kBlock);
    for (int i = 0; i < blocks * kBlock; ++i) {
        const int b = i / kBlock;
        t[(size_t)i] = b < head_blocks ? 1000000 * (head + 1) + i : 1000000 * (head + 1) + 7919 * (branch + 1) + i;
    }
    return t;
}

/* The admission of one entry leaving VRAM to a full host walks past every older host-only leaf that is protected.
 * `n` one-entry conversations fill the host's permanent part, then the oldest S of them are held, as waiting
 * requests hold their chains, and newcomers leave VRAM one at a time. S = n is every leaf protected: no incumbent,
 * and the whole set walked. */
int held_leaves(int n) {
    constexpr int kOverlap = 64, kProbes = 41;
    std::printf("admission past protected host-only leaves: %d host-only leaves, %d probes each\n", n, kProbes);
    for (const int held : { 0, 64, 1024, 16384, n }) {
        Config cfg;
        cfg.max_seqs = 4;
        cfg.prefix_cache = true;
        cfg.checkpoint_interval = 0;
        cfg.checkpoint_slots = 0;
        cfg.host_pool_mib = 0;
        cfg.vram_weights_mib = 1;
        cfg.gpu_headroom_mib = 1;
        cfg.vram_kv_mib = 4;
        Pools pools;
        KVManager kv;
        PrefixCache pc;
        IdleTiers tiers;
        if (pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0 ||
            kv.configure(groups(), cfg, pools.kv()) < 0 || pc.configure(cfg, &kv, 0) < 0)
            return 2;
        IdleTiers::Config c;
        c.entry_bytes = 64;
        c.host_cap_bytes = (int64_t)(n + kOverlap) * c.entry_bytes;
        c.block_tokens = kBlock;
        c.method = "overlap";
        if (tiers.configure(c) < 0 || !tiers.host_on()) return 2;
        pc.set_tiers(&tiers);
        tiers.set_drop_sink([&pc](const BlockHash& h) { pc.drop_offdevice(h); });
        pc.note_reserve(G, kOverlap);
        std::vector<TierJob> jobs;
        auto tick = [&] {
            jobs.clear();
            if (pc.writeback_waiting()) pc.plan_writeback(256, &jobs);
            for (const TierJob& j : jobs) tiers.report(j, true);
        };
        auto publish = [&](int i) {
            const std::vector<int32_t> t = tokens_of(i, 0, 0, 1);
            const uint64_t id = (uint64_t)i + 1;
            if (kv.add_sequence(id) != RAD_OK || kv.ensure(id, kBlock) != RAD_OK) return false;
            pc.insert(id, t, {}, { kv.block_table(id, G) }, kBlock);
            kv.free_sequence(id);
            return true;
        };
        int next = 0;
        for (; next < n; ++next) {
            if (!publish(next)) return 2;
            tick();
            (void)pc.trim(1);
        }
        for (int i = 0; i < held; ++i) {
            std::vector<int32_t> t = tokens_of(i, 0, 0, 1);
            t.push_back(0);                            /* hold() takes the blocks before the last token */
            pc.hold(1000000000ull + (uint64_t)i, t, {});
        }
        Phase p{ "admit one", {}, {} };
        const int64_t evicted = pc.stats().evictions, indexed = pc.size();
        for (int k = 0; k < kProbes; ++k, ++next) {
            if (!publish(next)) return 2;
            tick();
            timed(p, [&] { (void)pc.trim(1); });
        }
        std::printf("  held %d: host-only %lld, removed %lld, indexed %lld -> %lld\n", held,
                    (long long)tiers.host_only_entries(), (long long)(pc.stats().evictions - evicted),
                    (long long)indexed, (long long)pc.size());
        p.print();
        if (held >= n) break;
    }
    return 0;
}
/* One request prefilling a 262K-token prompt publishes early at every 4,096 tokens (PrefixCache::append_prompt): the
 * cost of each append, which should follow the 256 new entries and not the depth. */
int early_appends() {
    constexpr int64_t kTokens = 262144, kStep = 4096;
    Config cfg;
    cfg.max_seqs = 4;
    cfg.prefix_cache = true;
    cfg.checkpoint_interval = 0;
    cfg.checkpoint_slots = 0;
    cfg.host_pool_mib = 0;
    cfg.vram_weights_mib = 1;
    cfg.gpu_headroom_mib = 1;
    cfg.vram_kv_mib = (kTokens / kBlock + 1024) * (2 * 1 * 2 * 2 * kBlock) / (1 << 20) + 1;
    Pools pools;
    KVManager kv;
    PrefixCache pc;
    if (pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0 ||
        kv.configure(groups(), cfg, pools.kv()) < 0 || pc.configure(cfg, &kv, 0) < 0)
        return 2;
    const std::vector<int32_t> t = tokens_of(7, 0, 0, (int)(kTokens / kBlock));
    if (kv.add_sequence(1) != RAD_OK || kv.ensure(1, kTokens) != RAD_OK) return 2;
    const std::vector<const std::vector<int32_t>*> tables = { &kv.block_table(1, G) };
    PrefixCache::Appended had;
    std::printf("early appends of %lld tokens up to %lld\n", (long long)kStep, (long long)kTokens);
    for (int64_t at = 0; at < kTokens; at += kStep) {
        PrefixCache::Appended got;
        const uint64_t a0 = g_allocs.load(std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = pc.append_prompt(1, t.data(), kTokens, {}, tables, at, at + kStep, had.tail, had.tail_gen, &got);
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (rc != RAD_OK || got.indexed != at + kStep) return 3;
        if (at + kStep == 4096 || at + kStep == 65536 || at + kStep == kTokens)
            std::printf("  at %7lld tokens: %7.1f us, %llu allocations, %lld entries made\n", (long long)(at + kStep),
                        us, (unsigned long long)(g_allocs.load(std::memory_order_relaxed) - a0), (long long)got.added);
        had = got;
    }
    return 0;
}

/* The decode steps of a served workload: between turns the tier tick runs once a step with nothing published. */
int decode_steps(const char* method, int64_t pool, int64_t host, int turns, int quiet) {
    constexpr int kHead = 64, kOwn = 192, kTurn = 32;
    Config cfg;
    cfg.max_seqs = 8;
    cfg.prefix_cache = true;
    cfg.checkpoint_interval = 0;
    cfg.checkpoint_slots = 0;
    cfg.host_pool_mib = 0;
    cfg.vram_weights_mib = 1;
    cfg.gpu_headroom_mib = 1;
    /* Blocks of 4 KiB (one head of 64 bf16, k and v), so the pool comes within 256 entries of POOL. */
    std::vector<KVGroupInfo> gs = groups();
    gs[1].decl.head_dim = 64;
    const int64_t block_bytes = 2 * 1 * 64 * 2 * kBlock;
    cfg.vram_kv_mib = std::max<int64_t>(1, (pool * block_bytes + (1 << 19)) / (1 << 20));
    Pools pools;
    KVManager kv;
    PrefixCache pc;
    IdleTiers tiers;
    if (pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0 ||
        kv.configure(gs, cfg, pools.kv()) < 0 || pc.configure(cfg, &kv, 0) < 0)
        return 2;
    /* The working set twice the pool the cache got. */
    const int convs = (int)((2 * kv.total_blocks(G) - kHead) / kOwn + 1);
    IdleTiers::Config c;
    c.entry_bytes = 64;
    c.host_cap_bytes = host * c.entry_bytes;
    c.block_tokens = kBlock;
    c.method = method;
    if (configure_tier(tiers, c) < 0 || !tiers.host_on()) return 2;
    pc.set_tiers(&tiers);
    tiers.set_drop_sink([&pc](const BlockHash& h) { pc.drop_offdevice(h); });
    const int64_t reserve = kv.total_blocks(G) / 4;
    pc.note_reserve(G, reserve);
    std::vector<TierJob> jobs;
    int64_t waiting = 0, planned = 0, copied = 0;
    auto copy_tick = [&] {
        jobs.clear();
        if (pc.writeback_waiting()) {
            ++waiting;
            pc.plan_writeback(256, &jobs);
            planned += !jobs.empty();
            copied += (int64_t)jobs.size();
        }
        for (const TierJob& j : jobs) tiers.report(j, true);
    };
    PCBinding<PrefixCache> binding(&pc);
    binding.flush_fn = [&] {
        bool landed = false;
        for (int round = 0; round < 64; ++round) {
            const int64_t before = copied;
            copy_tick();
            if (copied == before) break;
            landed = true;
        }
        return landed;
    };
    auto tier_tick = [&] {
        copy_tick();
        if (tiers.starved()) {
            jobs.clear();
            tiers.plan(64, &jobs);
            for (const TierJob& j : jobs) tiers.report(j, true);
            pc.settle();
        }
        const int64_t short_by = reserve - (kv.total_blocks(G) - kv.held_blocks(G));
        if (short_by > 0) (void)pc.trim(short_by);
    };
    std::vector<int> length((size_t)convs, kHead + kOwn);
    uint64_t next_id = 1;
    auto turn = [&](int conv) {
        const std::vector<int32_t> t = tokens_of(2000, conv, kHead, length[(size_t)conv]);
        std::vector<std::vector<int32_t>> found;
        const CacheHit hit = pc.lookup(t, {}, &found);
        const uint64_t id = next_id++;
        if (kv.add_sequence(id) != RAD_OK) return;
        if (hit.n_attn_tokens > 0) (void)kv.adopt(id, G, found[0], hit.n_attn_tokens);
        int st = kv.ensure(id, (int64_t)t.size());
        for (int tries = 0; st == RAD_E_FULL && tries < 64; ++tries) {
            (void)binding.evict(64);
            st = kv.ensure(id, (int64_t)t.size());
        }
        if (st == RAD_OK) pc.insert(id, t, {}, { kv.block_table(id, G) }, (int64_t)t.size());
        kv.free_sequence(id);
    };
    for (int k = 0; k < convs; ++k) { turn(k); tier_tick(); }
    std::printf("steps %s: pool %lld entries, host %lld, %d conversations (%lld entries), %d turns of %d quiet steps\n",
                method, (long long)kv.total_blocks(G), (long long)tiers.arena().capacity(), convs,
                (long long)convs * (kHead + kOwn), turns, quiet);
    Phase busy{ "turn tick" }, calm{ "decode tick" };
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    const int64_t w0 = waiting, p0 = planned, c0 = copied;
    int64_t calm_waiting = 0, calm_planned = 0, calm_copied = 0;
    for (int t = 0; t < turns; ++t) {
        rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
        const int conv = (int)(rng % (uint64_t)convs);
        length[(size_t)conv] += kTurn;
        turn(conv);
        timed(busy, tier_tick);
        for (int q = 0; q < quiet; ++q) {
            const int64_t w = waiting, p = planned, cp = copied;
            timed(calm, tier_tick);
            calm_waiting += waiting - w;
            calm_planned += planned - p;
            calm_copied += copied - cp;
        }
    }
    const int64_t steps = (int64_t)turns * quiet;
    std::printf("  decode steps %lld: writeback_waiting true %lld, planned a copy %lld, entries copied %lld; "
                "all ticks: waiting %lld, planned %lld, copied %lld; to_host %lld, front clean %lld not %lld\n",
                (long long)steps, (long long)calm_waiting, (long long)calm_planned, (long long)calm_copied,
                (long long)(waiting - w0), (long long)(planned - p0), (long long)(copied - c0),
                (long long)tiers.stats().to_host, (long long)tiers.stats().front_clean,
                (long long)tiers.stats().front_unclean);
    busy.print();
    calm.print();
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "held") return held_leaves(argc > 2 ? std::atoi(argv[2]) : 430000);
    if (argc > 1 && std::string(argv[1]) == "append") return early_appends();
    if (argc > 4 && std::string(argv[1]) == "steps")
        return decode_steps(argv[2], std::atoll(argv[3]), std::atoll(argv[4]), argc > 5 ? std::atoi(argv[5]) : 400,
                            argc > 6 ? std::atoi(argv[6]) : 64);
    const char* method = argc > 1 ? argv[1] : "copy-all";
    const int ticks = argc > 2 ? std::atoi(argv[2]) : 400;
    struct Conv { int head, branch, head_blocks, blocks; };
    std::vector<Conv> convs;
    for (int c = 0; c < 64; ++c) convs.push_back({ c, 0, 8192, 8192 });                 /* deep */
    for (int h = 0; h < 16; ++h)
        for (int b = 0; b < 128; ++b) convs.push_back({ 1000 + h, b, 64, 64 + 192 });   /* wide */
    int64_t entries = 0;
    for (const Conv& c : convs) entries += c.blocks;
    entries -= 16 * 127 * 64;   /* shared heads counted once */

    Config cfg;
    cfg.max_seqs = 64;
    cfg.prefix_cache = true;
    cfg.checkpoint_interval = 0;
    cfg.checkpoint_slots = 0;
    cfg.host_pool_mib = 0;
    cfg.vram_weights_mib = 1;
    cfg.gpu_headroom_mib = 1;
    const int64_t block_bytes = 2 * 1 * 2 * 2 * kBlock;   /* k and v, one head of two bf16, 16 tokens, one layer */
    cfg.vram_kv_mib = (int64_t)((entries + entries / 16 + 4096) * block_bytes) / (1 << 20) + 1;
    Pools pools;
    KVManager kv;
    PrefixCache pc;
    IdleTiers tiers;
    if (pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0 ||
        kv.configure(groups(), cfg, pools.kv()) < 0 || pc.configure(cfg, &kv, 0) < 0) {
        std::fprintf(stderr, "setup failed\n");
        return 2;
    }
    IdleTiers::Config c;
    c.entry_bytes = 64;
    c.host_cap_bytes = (entries / 2) * c.entry_bytes;
    c.block_tokens = kBlock;
    c.method = method;
    if (configure_tier(tiers, c) < 0 || !tiers.host_on()) {
        std::fprintf(stderr, "tier setup failed\n");
        return 2;
    }
    pc.set_tiers(&tiers);
    tiers.set_drop_sink([&pc](const BlockHash& h) { pc.drop_offdevice(h); });
    std::printf("method %s: %lld entries planned, pool %lld blocks, host %lld slots\n", method, (long long)entries,
                (long long)kv.total_blocks(G), (long long)tiers.arena().capacity());

    std::vector<TierJob> jobs;
    uint64_t next_id = 1;
    int64_t lost = 0;
    auto copy_tick = [&] {
        jobs.clear();
        if (pc.writeback_waiting()) pc.plan_writeback(256, &jobs);
        for (const TierJob& j : jobs) tiers.report(j, true);
        return !jobs.empty();
    };
    /* Room as the engine's binding makes it, with the engine's flush behind it. */
    PCBinding<PrefixCache> binding(&pc);
    binding.flush_fn = [&] {
        bool landed = false;
        for (int round = 0; round < 64 && copy_tick(); ++round) landed = true;
        return landed;
    };
    auto make_room = [&](int64_t n) {
        const int64_t before = pc.stats().evictions;
        (void)binding.evict(n);
        lost += pc.stats().evictions - before;   /* entries removed making room */
    };
    auto publish = [&](const Conv& cv, int blocks) {
        const std::vector<int32_t> t = tokens_of(cv.head, cv.branch, cv.head_blocks, blocks);
        const uint64_t id = next_id++;
        if (kv.add_sequence(id) != RAD_OK) return;
        int st = kv.ensure(id, (int64_t)t.size());
        for (int tries = 0; st == RAD_E_FULL && tries < 64; ++tries) {
            make_room(64);
            st = kv.ensure(id, (int64_t)t.size());
        }
        const std::string label = cv.head < 64 ? "deep-" + std::to_string(cv.head) : std::string();
        if (st == RAD_OK) pc.insert(id, t, {}, { kv.block_table(id, G) }, (int64_t)t.size(), label);
        kv.free_sequence(id);
    };

    const auto f0 = std::chrono::steady_clock::now();
    for (const Conv& cv : convs) publish(cv, cv.blocks);
    std::printf("filled: %lld entries indexed, %lld resident, %.1f s\n", (long long)pc.size(),
                (long long)pc.resident(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count());

    Phase pub{ "publish+room" }, tick{ "tier tick" }, wb{ "write-back" }, cap{ "capacity" }, set{ "settle" }, trim{ "reserve trim" },
        evict{ "evict(16)" }, rel{ "release" };
    std::vector<int64_t> free_blocks;
    int64_t trims = 0, trims_short = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    auto below = [&](uint64_t n) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng % n; };
    for (int t = 0; t < ticks; ++t) {
        Conv& cv = convs[(size_t)below(convs.size())];
        cv.blocks += 16;
        timed(pub, [&] { publish(cv, cv.blocks); });
        timed(tick, [&] {
            timed(wb, [&] { (void)copy_tick(); });
            timed(cap, [&] {
                if (!tiers.starved()) return;
                jobs.clear();
                tiers.plan(64, &jobs);
                for (const TierJob& j : jobs) tiers.report(j, true);
            });
            timed(set, [&] { pc.settle(); });
        });
        free_blocks.push_back(kv.free_blocks(G));
        /* The scheduler's reserve trim (Scheduler::trim_prefix_cache): a quarter of the pool kept free. */
        timed(trim, [&] {
            const int64_t total = kv.total_blocks(G), reserve = total / 4;
            pc.note_reserve(G, reserve);
            const int64_t short_by = reserve - (total - kv.held_blocks(G));
            if (short_by <= 0) return;
            ++trims;
            const int64_t got = pc.trim(short_by);
            if (got < short_by) ++trims_short;
        });
        timed(evict, [&] { make_room(16); });
    }
    /* Removing a whole deep conversation (a release), which is a subtree removal after closure. */
    int64_t released = 0;
    for (int k = 0; k < 8; ++k) {
        SessionRelease out;
        timed(rel, [&] { (void)pc.release_session("deep-" + std::to_string(k), 0, 0, &out); });
        released += out.entries;
    }
    std::printf("after %d ticks: %lld entries indexed, %lld resident, to_host %lld, host_drops %lld\n", ticks,
                (long long)pc.size(), (long long)pc.resident(), (long long)tiers.stats().to_host,
                (long long)tiers.stats().host_drops);
    std::printf("  evictions %lld (with an ancestor %lld, refused for a protected descendant %lld), demoted %lld\n",
                (long long)pc.stats().evictions, (long long)pc.stats().subtree, (long long)pc.stats().evict_blocked,
                (long long)pc.stats().drops);
    std::sort(free_blocks.begin(), free_blocks.end());
    std::printf("  free blocks before the trim: median %lld, min %lld; front clean %lld, not %lld\n",
                (long long)free_blocks[free_blocks.size() / 2], (long long)free_blocks.front(),
                (long long)tiers.stats().front_clean, (long long)tiers.stats().front_unclean);
    std::printf("  entries lost with no host copy while making room: %lld; reserve trims %lld, of them short %lld\n",
                (long long)lost, (long long)trims, (long long)trims_short);
    for (Phase* p : { &pub, &tick, &wb, &cap, &set, &trim, &evict }) p->print();
    std::printf("  release of a deep conversation, %lld entries over 8:\n", (long long)released);
    rel.print();
    return 0;
}

/* contract_test.cpp -- what the tier does with a method that answers wrongly. A scripted method is put in place of the
 * compiled one and asks for everything the mechanism must refuse: ids it was never given, one entry twice, more copies
 * than slots, drops nobody needs, the loss of an only copy where that is not allowed, a value that is no action, and an
 * exception in the middle of a plan. After every step each host slot has one owner and each record at most one job.
 * Then the mechanism's own rules (prefix closure, a write-back's source blocks) and the overlap method's. */
#include "invariants.h"
#include "save_view.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "rad_internal.h"
#include "sched/mem_iface.h"

#include <unistd.h>
#include <sys/wait.h>
#include <sys/resource.h>
#include <csignal>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <new>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
int g_failed = 0, g_checks = 0;
const char* g_case = "";
#define CHECK(x)                                                                                  \
    do {                                                                                          \
        ++g_checks;                                                                               \
        if (!(x)) {                                                                               \
            ++g_failed;                                                                           \
            std::fprintf(stderr, "FAIL [%s] %s:%d %s\n", g_case, __FILE__, __LINE__, #x);         \
        }                                                                                         \
    } while (0)
}  // namespace

namespace kvc = bc::kv_cache;

namespace rad {
extern thread_local uint64_t bc_descendant_visits;
/* Slot ownership and one job per record (invariants.h), as test checks. */
void owners_of(const IdleTiers& t, const std::vector<TierJob>& out) {
    InvariantReport r;
    CacheMethodTestAccess::check_tier(t, out, &r);
    CHECK(r.clean());
    if (!r.clean()) std::fprintf(stderr, "  %s\n", r.first.c_str());
}
}  // namespace rad

/* Allocation failure, injected: with g_fail_after at n, the n-th allocation from then on fails, once. */
static long g_fail_after = -1;
void* operator new(std::size_t n) {
    if (g_fail_after >= 0 && g_fail_after-- == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using namespace rad;

namespace {
std::vector<kvc::Candidate> drain(kvc::Candidates* c) {
    std::vector<kvc::Candidate> v;
    kvc::Candidate x;
    while (c && c->next(&x)) v.push_back(x);
    return v;
}

struct Scripted final : kvc::CacheMethod {
    std::function<void(const kvc::WritebackRequest&, kvc::WritebackPlan&)> writeback;
    std::function<void(const kvc::ReclaimRequest&, kvc::ReclaimPlan&)> reclaim;
    bool is_exclusive = false;
    std::string_view name() const override { return "scripted"; }
    bool exclusive() const override { return is_exclusive; }
    void plan_writeback(const kvc::WritebackRequest& q, kvc::WritebackPlan& p) override {
        if (writeback) writeback(q, p);
    }
    void plan_reclaim(const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) override {
        if (reclaim) reclaim(q, p);
    }
};

Scripted* script(IdleTiers& t) {
    auto m = std::make_unique<Scripted>();
    Scripted* p = m.get();
    CacheMethodTestAccess::set(t, std::move(m));
    return p;
}
void copy_all(IdleTiers& t) { CacheMethodTestAccess::set(t, kvc::make_copy_all()); }

constexpr int kBlock = 16;

BlockHash key_of(int i) {
    std::vector<int32_t> tokens(kBlock, 100 + i);
    return chain_block_hash(BlockHash{}, tokens.data(), kBlock, nullptr, 0, 0);
}

struct Tier {
    IdleTiers t;
    std::vector<TierJob> out;      /* planned, not reported */
    explicit Tier(int slots) {
        IdleTiers::Config c;
        c.host_cap_bytes = slots * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        CHECK(t.configure(c) == 0 && t.host_on() && t.arena().capacity() == slots);
    }
    void publish(int i, uint64_t at) { t.note_used(key_of(i), { i }, at); }
    std::vector<TierJob> copy(int64_t batch) {
        std::vector<TierJob> v;
        t.plan_writeback(batch, &v);
        out.insert(out.end(), v.begin(), v.end());
        owners();
        return v;
    }
    std::vector<TierJob> room(int budget) {
        std::vector<TierJob> v;
        t.plan(budget, &v);
        out.insert(out.end(), v.begin(), v.end());
        owners();
        return v;
    }
    void land() {
        while (!out.empty()) {
            const TierJob j = out.front();
            out.erase(out.begin());
            t.report(j, true);
            owners();
        }
    }
    void owners() { owners_of(t, out); }
    /* `i` in the host tier only. */
    void host_only(int i, uint64_t at) {
        publish(i, at);
        copy_all(t);
        CHECK(copy(1).size() == 1);
        land();
        t.drop_commit(key_of(i));
        owners();
    }
};

bool is(const std::vector<TierJob>& v, std::initializer_list<int> keys) {
    if (v.size() != keys.size()) return false;
    size_t i = 0;
    for (int k : keys)
        if (!(v[i++].key == key_of(k))) return false;
    return true;
}

/* Candidates the tier did not commit are still there, in publication order. */
void still_waiting(Tier& x, std::initializer_list<int> keys) {
    copy_all(x.t);
    CHECK(is(x.copy(64), keys));
}

void writeback_decisions() {
    g_case = "ids never yielded";
    {
        Tier x(4);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto&, auto& p) {
            p.copy = { 0, 1, 99 };
            p.retry = { 2 };
            p.hold = { 0, 7 };
        };
        CHECK(x.copy(8).empty());
        CHECK(x.t.stats().held_back == 0);
        still_waiting(x, { 0, 1, 2 });
    }
    g_case = "one id repeated";
    {
        Tier x(4);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            drain(q.waiting);
            p.copy = { 0, 0, 0, 1 };
        };
        CHECK(is(x.copy(8), { 0, 1 }));
        still_waiting(x, { 2 });
    }
    g_case = "copy, retry and hold for one entry";
    {
        Tier x(4);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            drain(q.waiting);
            p.copy = { 0 };
            p.retry = { 0, 1 };
            p.hold = { 0, 1, 2, 2 };
        };
        CHECK(is(x.copy(8), { 0 }));
        CHECK(x.t.stats().held_back == 1);
        still_waiting(x, { 1 });
    }
    g_case = "more candidates asked for than the batch";
    {
        Tier x(8);
        for (int i = 0; i < 5; ++i) x.publish(i, 10 + i);
        size_t seen = 0;
        script(x.t)->writeback = [&seen](const auto& q, auto&) {
            seen = drain(q.waiting).size() + drain(q.waiting).size();
        };
        CHECK(x.copy(2).empty());
        CHECK(seen == 2);
        still_waiting(x, { 0, 1, 2, 3, 4 });
    }
    g_case = "more copies than free slots";
    {
        Tier x(4);
        for (int i = 0; i < 6; ++i) x.publish(i, 10 + i);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            for (const auto& c : drain(q.waiting)) p.copy.push_back(c.id);
        };
        CHECK(is(x.copy(16), { 0, 1, 2, 3 }));
        CHECK(x.t.arena().used_slots() == 4);
        x.land();
        CHECK(x.t.writeback_waiting() || x.t.stats().to_host == 4);
    }
    g_case = "forgotten and published again while waiting";
    {
        Tier x(8);
        x.publish(0, 10);
        x.publish(1, 11);
        x.t.forget(key_of(0));
        x.publish(0, 12);
        x.publish(2, 13);
        x.t.forget(key_of(0));
        x.publish(0, 14);
        std::vector<kvc::Candidate> got;
        script(x.t)->writeback = [&got](const auto& q, auto& p) {
            got = drain(q.waiting);
            for (const auto& c : got) p.copy.push_back(c.id);
        };
        const std::vector<TierJob> v = x.copy(8);
        CHECK(got.size() == 3);
        CHECK(v.size() == 3);
        x.land();
        CHECK(x.t.arena().used_slots() == 3);
        copy_all(x.t);
        CHECK(x.copy(8).empty());
    }
    g_case = "published again while its copy is out";
    {
        Tier x(8);
        x.publish(0, 10);
        copy_all(x.t);
        CHECK(is(x.copy(8), { 0 }));
        x.t.forget(key_of(0));
        x.publish(0, 11);
        x.publish(1, 12);
        CHECK(is(x.copy(8), { 1 }));       /* one job a record: 0 waits for its first to report */
        x.t.forget(key_of(0));             /* again, before that report */
        x.publish(0, 13);
        CHECK(x.copy(8).empty());
        x.land();
        still_waiting(x, { 0 });
        x.land();
        CHECK(x.t.arena().used_slots() == 2);
    }
    g_case = "forgotten while its copy is out";
    {
        Tier x(8);
        x.publish(0, 10);
        copy_all(x.t);
        CHECK(x.copy(8).size() == 1);
        x.t.forget(key_of(0));
        x.land();
        CHECK(x.t.arena().used_slots() == 0);
        CHECK(x.copy(8).empty());
    }
    g_case = "the method throws in the middle of a plan";
    {
        Tier x(8);
        for (int i = 0; i < 3; ++i) x.publish(i, 10 + i);
        x.t.forget(key_of(1));
        x.publish(1, 20);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            for (const auto& c : drain(q.waiting)) p.copy.push_back(c.id);
            throw std::runtime_error("scripted");
        };
        bool threw = false;
        std::vector<TierJob> v;
        try {
            x.t.plan_writeback(8, &v);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw && v.empty());
        CHECK(x.t.writeback_waiting());
        x.owners();
        still_waiting(x, { 0, 2, 1 });
    }
}

void victims() {
    g_case = "a pinned cold slot defers the copy instead of dropping a warmer victim";
    {
        Tier x(2);
        copy_all(x.t);
        x.publish(0, 10);
        auto cold = x.copy(1);
        CHECK(cold.size() == 1);
        x.land();
        x.t.drop_commit(key_of(0));
        x.host_only(1, 30);
        CHECK(x.t.arena().pin(cold.at(0).host_slot));
        x.publish(2, 20);
        CHECK(x.copy(1).empty());
        CHECK(x.room(1).empty());
        CHECK(x.t.stats().held_back == 0);
        (void)x.t.arena().unpin(cold.at(0).host_slot);
        CHECK(x.copy(1).empty());
        CHECK(is(x.room(1), {0}));
        x.land();
        CHECK(is(x.copy(1), {2}));
        x.land();
    }
    g_case = "victims nobody needs";
    {
        Tier x(2);
        x.host_only(0, 10);
        x.host_only(1, 11);
        script(x.t)->writeback = [](const auto& q, auto& p) {
            drain(q.host_only);
            p.victims = { 0, 1 };
        };
        CHECK(x.room(8).empty());
    }
    g_case = "a retry with a free slot is no demand";
    {
        Tier x(3);
        x.host_only(0, 10);
        x.publish(5, 50);
        Scripted* s = script(x.t);
        s->writeback = [](const auto& q, auto& p) {
            if (q.waiting) { drain(q.waiting); p.retry = { 0 }; return; }
            drain(q.host_only);
            p.victims = { 0 };
        };
        CHECK(x.copy(8).empty());
        CHECK(x.room(8).empty());
    }
    g_case = "more victims than refusals";
    {
        Tier x(3);
        for (int i = 0; i < 3; ++i) x.host_only(i, 10 + i);
        x.publish(5, 50);
        int64_t limit = -1;
        Scripted* s = script(x.t);
        s->writeback = [&limit](const auto& q, auto& p) {
            if (q.waiting) { drain(q.waiting); p.retry = { 0, 0, 9 }; return; }
            limit = q.victim_limit;
            drain(q.host_only);
            p.victims = { 99, 0, 0, 1, 2 };
        };
        CHECK(x.copy(8).empty());
        CHECK(is(x.room(8), { 0 }));
        CHECK(limit == 1);
        CHECK(x.room(8).empty());          /* the demand was served */
    }
    g_case = "a victim worth more than what it makes room for";
    {
        Tier x(2);
        x.host_only(0, 10);
        x.host_only(1, 90);
        x.publish(5, 50);
        x.publish(6, 5);
        Scripted* s = script(x.t);
        s->writeback = [](const auto& q, auto& p) {
            if (q.waiting) { drain(q.waiting); p.retry = { 0, 1 }; return; }
            drain(q.host_only);
            p.victims = { 1, 0, 1 };       /* 90 for 50: no; 10 for 50: yes; 90 for 5: no */
        };
        CHECK(x.copy(8).empty());
        CHECK(is(x.room(8), { 0 }));
    }
    g_case = "the budget bounds the victims";
    {
        Tier x(3);
        for (int i = 0; i < 3; ++i) x.host_only(i, 10 + i);
        for (int i = 5; i < 8; ++i) x.publish(i, 50 + i);
        Scripted* s = script(x.t);
        s->writeback = [](const auto& q, auto& p) {
            if (q.waiting) {
                for (const auto& c : drain(q.waiting)) p.retry.push_back(c.id);
                return;
            }
            for (const auto& c : drain(q.host_only)) p.victims.push_back(c.id);
        };
        CHECK(x.copy(8).empty());
        CHECK(is(x.room(2), { 0, 1 }));
    }
}

/* ------------------------------------------------------------------ reclaim */

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 2;
    k.decl.head_dim = 8;
    k.block_size = kBlock;
    k.layers = {0, 1};
    return {KVGroupInfo{}, k};
}

struct Cache {
    Config cfg;
    Pools pools;
    KVManager kv;
    PrefixCache pc;
    IdleTiers tiers;
    uint64_t next_id = 1;

    explicit Cache(bool tiered, int slots = 64, const std::vector<KVGroupInfo>& kv_groups = groups(), int mib = 1) {
        cfg.vram_weights_mib = 1;
        cfg.vram_kv_mib = mib;
        cfg.gpu_headroom_mib = 1;
        cfg.host_pool_mib = 0;
        cfg.max_seqs = 16;
        cfg.checkpoint_interval = 64;
        cfg.checkpoint_slots = 0;
        cfg.prefix_cache = true;
        CHECK(pools.configure(cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) >= 0);
        CHECK(kv.configure(kv_groups, cfg, pools.kv()) >= 0);
        CHECK(pc.configure(cfg, &kv, cfg.checkpoint_interval) >= 0);
        if (!tiered) return;
        IdleTiers::Config c;
        c.host_cap_bytes = (int64_t)slots * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        CHECK(tiers.configure(c) >= 0 && tiers.host_on());
        pc.set_tiers(&tiers);
        tiers.set_drop_sink([this](const BlockHash& h) { pc.drop_offdevice(h); });
    }
    static std::vector<int32_t> prompt(int family, int blocks) {
        std::vector<int32_t> tokens;
        for (int i = 0; i < blocks * kBlock; ++i) tokens.push_back(1000 * (family + 1) + i);
        return tokens;
    }
    static std::vector<BlockHash> keys(int family, int blocks) {
        const std::vector<int32_t> tokens = prompt(family, blocks);
        std::vector<BlockHash> v;
        BlockHash parent;
        for (int b = 0; b < blocks; ++b) {
            parent = chain_block_hash(parent, tokens.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
            v.push_back(parent);
        }
        return v;
    }
    static std::vector<BlockHash> chain(const std::vector<int32_t>& tokens) {
        std::vector<BlockHash> v;
        BlockHash parent;
        for (size_t b = 0; (b + 1) * kBlock <= tokens.size(); ++b) {
            parent = chain_block_hash(parent, tokens.data() + b * kBlock, kBlock, nullptr, 0, (int64_t)b * kBlock);
            v.push_back(parent);
        }
        return v;
    }
    /* One conversation of `blocks` entries, published and over. */
    void publish(int family, int blocks) { publish_tokens(prompt(family, blocks)); }
    void publish_tokens(const std::vector<int32_t>& tokens, int64_t counted = 0) {
        const uint64_t id = next_id++;
        CHECK(kv.add_sequence(id) == RAD_OK);
        CHECK(kv.ensure(id, (int64_t)tokens.size()) == RAD_OK);
        pc.insert(id, tokens, {}, { kv.block_table(id, 1) }, (int64_t)tokens.size(), {}, -1, counted);
        kv.free_sequence(id);
    }
    /* A request adopts the conversation's first `blocks` entries, as its admission reports it. */
    void adopt(int family, int blocks) { pc.note_adopted(prompt(family, blocks), {}, 0, (int64_t)blocks * kBlock); }
    /* Every waiting entry gets its host copy. */
    void copy_to_host() {
        copy_all(tiers);
        std::vector<TierJob> v;
        tiers.plan_writeback(64, &v);
        for (const TierJob& j : v) tiers.report(j, true);
        owners_of(tiers, {});
    }
};

/* Every candidate, with one action, each twice and after an id never yielded. */
std::function<void(const kvc::ReclaimRequest&, kvc::ReclaimPlan&)> all(kvc::ReclaimAction a, size_t* seen = nullptr) {
    return [a, seen](const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) {
        p.take.push_back({ 1000000, a });
        const std::vector<kvc::Candidate> got = drain(q.resident);
        if (seen) *seen += got.size();          /* a trim may ask twice: what can go, then what a full host refused */
        for (const auto& c : got) {
            p.take.push_back({ c.id, a });
            p.take.push_back({ c.id, a });
        }
    };
}

/* The candidate of this depth used least recently, evicted; nothing else. */
std::function<void(const kvc::ReclaimRequest&, kvc::ReclaimPlan&)> evict_at(int64_t depth) {
    return [depth](const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) {
        const kvc::Candidate* pick = nullptr;
        const std::vector<kvc::Candidate> got = drain(q.resident);
        for (const auto& c : got)
            if (c.value.depth == depth && (!pick || c.value.used_ns < pick->value.used_ns)) pick = &c;
        if (pick) p.take.push_back({ pick->id, kvc::ReclaimAction::Evict });
    };
}

void invariants(const Cache& x) {
    const InvariantReport r = CacheMethodTestAccess::check(x.tiers, x.pc, {});
    CHECK(r.clean());
    if (!r.clean()) std::fprintf(stderr, "  %s\n", r.first.c_str());
}

void closure() {
    /* Two conversations sharing their first two blocks. */
    const std::vector<int32_t> a = Cache::prompt(0, 4);
    std::vector<int32_t> b = a;
    for (size_t i = 2 * kBlock; i < b.size(); ++i) b[i] += 7;
    g_case = "an evicted inner entry takes its subtree; the other branch stays";
    {
        Cache x(true);
        x.publish_tokens(a);
        x.publish_tokens(b);
        CHECK(x.pc.size() == 6);
        script(x.tiers)->reclaim = evict_at(2);        /* a's third block: a's end goes with it */
        CHECK(x.pc.evict_lru(1) == 2);                 /* progress is what left VRAM */
        CHECK(x.pc.size() == 4 && x.pc.stats().subtree == 1);
        CHECK(x.pc.lookup(b, {}).n_attn_tokens == 3 * kBlock);
        CHECK(!x.pc.indexed(Cache::chain(a)[3]));
        invariants(x);
    }
    g_case = "a held descendant keeps its ancestor";
    {
        Cache x(true);
        x.publish_tokens(a);
        x.publish_tokens(b);
        x.pc.hold(7, b, {});
        script(x.tiers)->reclaim = evict_at(1);        /* the shared block: both branches hang from it */
        CHECK(x.pc.evict_lru(1) == 0);
        CHECK(x.pc.stats().evict_blocked == 1 && x.pc.size() == 6);
        x.pc.release(7);
        CHECK(x.pc.evict_lru(1) == 5);
        CHECK(x.pc.size() == 1);
        invariants(x);
    }
    g_case = "a restore whose ancestor fails and descendants land";
    {
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        CHECK(x.pc.trim(8) == 4 && x.pc.resident() == 0);
        const std::vector<BlockHash> hs = Cache::keys(0, 4);
        std::vector<TierJob> jobs(4);
        for (size_t i = 0; i < 4; ++i) CHECK(x.tiers.plan_promote(hs[i], &jobs[i]));
        std::vector<int32_t> ids;
        CHECK(x.kv.reserve_blocks(1, 4, &ids) == 4);
        const int64_t free_before = x.kv.free_blocks(1) + 4;
        for (size_t i = 0; i < 4; ++i) {
            TierJob& j = jobs[i];
            j.started = true;
            j.blocks = { ids[i] };
            const bool ok = i != 1;                     /* the second block's copy fails */
            if (!ok) {
                x.kv.release_block(1, ids[i]);
                j.blocks.clear();
            }
            x.tiers.report(j, ok, rad_mono_ns());
            if (ok) CHECK(x.pc.rebind(j.key, j.blocks) == RAD_OK);
        }
        CHECK(x.pc.unsettled() == 1);
        CHECK(x.pc.settle() == 3);                     /* the failed one and the two after it */
        CHECK(x.pc.size() == 1 && x.pc.resident() == 1);
        CHECK(x.kv.free_blocks(1) == free_before - 1); /* each block back once: only the first is held */
        invariants(x);
    }
}

void reclaim_decisions() {
    const auto kBad = static_cast<kvc::ReclaimAction>(7);
    g_case = "no action that loses or demotes without leave";
    {
        Cache x(true);
        x.publish(0, 6);
        CHECK(x.pc.size() == 6 && x.pc.resident() == 6);
        Scripted* s = script(x.tiers);
        size_t seen = 0;
        s->reclaim = all(kvc::ReclaimAction::Evict, &seen);
        CHECK(x.pc.trim(8) == 0);          /* with a host tier a trim may not lose an only copy */
        CHECK(seen == 6);
        s->reclaim = all(kvc::ReclaimAction::Demote);
        CHECK(x.pc.trim(8) == 0);          /* no host copy has landed: nothing is clean */
        CHECK(x.pc.evict_lru(8) == 0);
        CHECK(x.pc.drop_clean(0) == 0);
        s->reclaim = all(kBad);
        CHECK(x.pc.evict_lru(8) == 0);     /* may evict, but this is no action */
        CHECK(x.pc.trim(8) == 0);
        CHECK(x.pc.size() == 6 && x.pc.resident() == 6 && x.pc.stats().evictions == 0 && x.pc.stats().drops == 0);
    }
    g_case = "one decision a candidate, no more than asked for";
    {
        Cache x(true);
        x.publish(0, 6);
        x.copy_to_host();
        Scripted* s = script(x.tiers);
        s->reclaim = all(kvc::ReclaimAction::Demote);
        CHECK(x.pc.trim(2) == 2);
        CHECK(x.pc.resident() == 4 && x.pc.stats().drops == 2);
        CHECK(x.pc.trim(100) == 4);
        CHECK(x.pc.resident() == 0 && x.pc.size() == 6 && x.pc.stats().evictions == 0);
        owners_of(x.tiers, {});
    }
    g_case = "eviction where the request allows it";
    {
        Cache x(true);
        x.publish(0, 4);
        script(x.tiers)->reclaim = all(kvc::ReclaimAction::Evict);
        CHECK(x.pc.evict_lru(3) == 3);
        CHECK(x.pc.size() == 1 && x.pc.stats().evictions == 3);
        owners_of(x.tiers, {});
    }
    g_case = "clean when offered, not when applied";
    {
        Cache x(true);
        x.publish(0, 3);
        x.copy_to_host();
        script(x.tiers)->reclaim = [&x](const auto& q, auto& p) {
            for (const auto& c : drain(q.resident)) {
                CHECK(c.clean);
                p.take.push_back({ c.id, kvc::ReclaimAction::Demote });
            }
            for (const BlockHash& h : Cache::keys(0, 3)) x.tiers.forget(h);
        };
        CHECK(x.pc.trim(8) == 0);
        CHECK(x.pc.resident() == 3 && x.pc.stats().drops == 0);
    }
    /* The loan's method asks for no candidate, one, one that it takes, all of them, or throws: every entry it
     * left is offered again once a sequence frees blocks. */
    enum Loan { AsksNone, AsksOne, TakesOne, DeclinesAll, Throws };
    static const char* kLoan[] = { "the loan's method asks for nothing", "the loan's method stops after one",
                                   "the loan's method takes one and stops", "the loan's method declines them all",
                                   "the loan's method throws" };
    for (const Loan how : { AsksNone, AsksOne, TakesOne, DeclinesAll, Throws }) {
        g_case = kLoan[how];
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        script(x.tiers)->reclaim = [how](const auto& q, auto& p) {
            kvc::Candidate c;
            if (how == AsksNone) return;
            if (how == AsksOne || how == TakesOne) {
                CHECK(q.resident->next(&c));
                if (how == TakesOne) p.take.push_back({ c.id, kvc::ReclaimAction::Demote });
                return;
            }
            drain(q.resident);
            if (how == Throws) throw std::runtime_error("scripted");
        };
        const int64_t taken = how == TakesOne ? 1 : 0;
        bool threw = false;
        try {
            CHECK(x.pc.drop_clean(0) == taken);
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw == (how == Throws) && x.pc.resident() == 4 - taken);
        copy_all(x.tiers);
        x.publish(1, 1);                   /* a sequence frees blocks: the loan asks again */
        CHECK(x.pc.drop_clean(0) == 4 - taken);
        owners_of(x.tiers, {});
    }
    g_case = "no host tier";
    {
        Cache x(false);
        x.publish(0, 4);
        auto m = std::make_unique<Scripted>();
        Scripted* s = m.get();
        CacheMethodTestAccess::set(x.pc, std::move(m));
        s->reclaim = all(kvc::ReclaimAction::Demote);
        CHECK(x.pc.trim(8) == 0);          /* nowhere to demote to */
        s->reclaim = all(kBad);
        CHECK(x.pc.evict_lru(8) == 0);
        s->reclaim = all(kvc::ReclaimAction::Evict);
        CHECK(x.pc.evict_lru(8) == 4);
        CHECK(x.pc.size() == 0);
    }
}

void review_fixes() {
    const std::vector<BlockHash> a = Cache::keys(0, 4);
    g_case = "a held host-only descendant keeps its ancestor";
    {
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        CHECK(x.pc.trim(2) == 2);                      /* a[3] and a[2] are host-only now */
        x.pc.hold(8, Cache::prompt(0, 4), {});         /* a waiting request holds a[0..2], a[2] off the card */
        script(x.tiers)->reclaim = evict_at(1);
        CHECK(x.pc.evict_lru(1) == 0);
        CHECK(x.pc.stats().evict_blocked == 1 && x.pc.indexed(a[2]));
        x.pc.release(8);
        CHECK(x.pc.evict_lru(1) == 1);                 /* a[1] in VRAM; a[2], a[3] go with it from the host */
        CHECK(!x.pc.indexed(a[2]) && !x.pc.indexed(a[3]) && x.pc.indexed(a[0]));
        invariants(x);
    }
    g_case = "a failed rebind leaves the index with its subtree";
    {
        Cache x(true);
        x.publish(0, 4);
        x.copy_to_host();
        CHECK(x.pc.trim(8) == 4);
        std::vector<TierJob> jobs(4);
        for (size_t i = 0; i < 4; ++i) CHECK(x.tiers.plan_promote(a[i], &jobs[i]));
        std::vector<int32_t> ids;
        CHECK(x.kv.reserve_blocks(1, 4, &ids) == 4);
        const int64_t free_before = x.kv.free_blocks(1) + 4;
        for (size_t i = 0; i < 4; ++i) {
            jobs[i].started = true;
            jobs[i].blocks = { ids[i] };
            x.tiers.report(jobs[i], true, rad_mono_ns());
        }
        for (size_t i = 0; i < 4; ++i) {
            /* The second's rebind fails (a shape the cache refuses): as the engine does, its reservation goes
             * back and the entry is abandoned. */
            const int rb = x.pc.rebind(a[i], i == 1 ? std::vector<int32_t>{} : jobs[i].blocks);
            if (rb != RAD_OK) {
                CHECK(i == 1);
                x.kv.release_block(1, ids[i]);
                x.pc.abandon(a[i]);
            }
        }
        CHECK(x.pc.settle() == 3);
        CHECK(x.pc.size() == 1 && x.pc.resident() == 1);
        CHECK(x.kv.free_blocks(1) == free_before - 1); /* a[2], a[3] rebound, then released once by the cache */
        invariants(x);
    }
    g_case = "a write-back's source blocks are kept until it reports";
    for (const bool by_clear : { false, true }) {
        Cache x(true);
        x.publish(0, 4);
        std::vector<TierJob> out;
        copy_all(x.tiers);
        x.tiers.plan_writeback(1, &out);               /* a[0]'s copy is out */
        CHECK(out.size() == 1 && out[0].key == a[0]);
        const int64_t free0 = x.kv.free_blocks(1);
        if (by_clear) {
            x.pc.clear();
        } else {
            script(x.tiers)->reclaim = evict_at(0);    /* the root: the whole chain goes */
            CHECK(x.pc.evict_lru(4) == 4);
        }
        CHECK(x.pc.size() == 0);
        CHECK(x.kv.free_blocks(1) == free0 + 3);       /* a[0]'s block is still read by the copy */
        CHECK(x.pc.quarantined() == 1);
        x.tiers.report(out[0], true);                  /* the copy reports (every rank): now it goes back */
        CHECK(x.kv.free_blocks(1) == free0 + 4);
        CHECK(x.pc.quarantined() == 0);
        owners_of(x.tiers, {});
    }

    g_case = "an entry removed twice while one copy is out gives back both sets of blocks";
    {
        Cache x(true);
        const int64_t free0 = x.kv.free_blocks(1);
        std::vector<TierJob> out;
        x.publish(0, 4);
        copy_all(x.tiers);
        x.tiers.plan_writeback(1, &out);               /* a[0]'s copy is out */
        script(x.tiers)->reclaim = evict_at(0);
        CHECK(x.pc.evict_lru(4) == 4);
        x.publish(0, 4);                               /* published again, in other blocks */
        CHECK(x.pc.evict_lru(4) == 4);                 /* and removed again, the copy still out */
        x.tiers.report(out[0], true);
        CHECK(x.kv.free_blocks(1) == free0);
        CHECK(x.pc.quarantined() == 0);
        owners_of(x.tiers, {});
    }
    g_case = "a removal that runs out of memory leaves the entry whole or gone";
    for (const int how : { 0 /* eviction */, 1 /* clear */, 2 /* a drop being settled */ }) {
        long failed = 0;
        const int failures_before = g_failed;
        for (long n = 0; n < 200; ++n) {
            Cache x(true);
            const int64_t free0 = x.kv.free_blocks(1);
            const std::vector<int32_t> t = Cache::prompt(0, 4);
            const uint64_t id = x.next_id++;           /* under a name: the session view goes with the chain */
            CHECK(x.kv.add_sequence(id) == RAD_OK && x.kv.ensure(id, (int64_t)t.size()) == RAD_OK);
            x.pc.insert(id, t, {}, { x.kv.block_table(id, 1) }, (int64_t)t.size(), "chat");
            x.kv.free_sequence(id);
            std::vector<TierJob> out;
            copy_all(x.tiers);
            x.tiers.plan_writeback(2, &out);           /* a[0] and a[1] are being read */
            script(x.tiers)->reclaim = evict_at(0);
            if (how == 2) x.pc.abandon(a[0]);
            bool threw = false;
            g_fail_after = n;
            try {
                if (how == 0) (void)x.pc.evict_lru(4);
                else if (how == 1) x.pc.clear();
                else (void)x.pc.settle();
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            g_fail_after = -1;
            if (!threw) break;
            ++failed;
            CHECK(x.pc.resident() == x.pc.size());     /* nothing half taken */
            /* A second try takes everything, and once the copies report no block is missing. */
            x.pc.clear();
            for (const TierJob& j : out) x.tiers.report(j, true);
            CHECK(x.pc.size() == 0 && x.pc.resident() == 0);
            CHECK(x.kv.free_blocks(1) == free0 && x.pc.quarantined() == 0);
            if (g_failed != failures_before) break;    /* one report is enough */
        }
        CHECK(how == 2 || failed > 0);                 /* settling may need no memory at all */
    }
    g_case = "a drop the tiers make is recorded without allocating";
    {
        Cache x(true);
        const std::vector<int32_t> t = Cache::prompt(0, 4);
        const uint64_t id = x.next_id++;
        CHECK(x.kv.add_sequence(id) == RAD_OK && x.kv.ensure(id, (int64_t)t.size()) == RAD_OK);
        x.pc.insert(id, t, {}, { x.kv.block_table(id, 1) }, (int64_t)t.size(), "chat");
        x.kv.free_sequence(id);
        x.copy_to_host();
        CHECK(x.pc.trim(8) == 4);
        TierJob j;
        CHECK(x.tiers.plan_promote(a[0], &j));
        j.started = true;                              /* a promotion that fails part way drops the entry */
        bool threw = false;
        g_fail_after = 0;
        try {
            x.tiers.report(j, false, rad_mono_ns());
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        g_fail_after = -1;
        CHECK(!threw && x.pc.unsettled() == 1);
        CHECK(x.pc.settle() == 4 && x.pc.size() == 0);
        invariants(x);
    }
    g_case = "a release keeps a held entry that is only on the host";
    {
        Cache x(true);
        const std::vector<int32_t> t = Cache::prompt(0, 4);
        const uint64_t id = x.next_id++;
        CHECK(x.kv.add_sequence(id) == RAD_OK && x.kv.ensure(id, (int64_t)t.size()) == RAD_OK);
        x.pc.insert(id, t, {}, { x.kv.block_table(id, 1) }, (int64_t)t.size(), "held-chat");
        x.kv.free_sequence(id);
        x.copy_to_host();
        CHECK(x.pc.trim(2) == 2);                      /* a[3] and a[2] are host-only */
        x.pc.hold(8, t, {});                           /* a waiting request holds a[0..2] */
        SessionRelease r;
        CHECK(x.pc.release_session("held-chat", 0, 0, &r) == RAD_OK);
        CHECK(r.kept_live == 1 && x.pc.indexed(a[2]) && !x.pc.indexed(a[3]));
        x.pc.release(8);
        invariants(x);
    }
}

/* ------------------------------------------------------------------ the overlap method */

/* A cache with the overlap method, a host of `slots` entries and the scheduler's reserve set to `reserve`. */
struct Overlap : Cache {
    Overlap(int slots, int reserve) : Cache(true, slots) {
        CacheMethodTestAccess::set(tiers, kvc::make_overlap());
        pc.set_tiers(&tiers);                          /* as the engine does it: the method first */
        pc.note_reserve(1, reserve);
    }
    /* The tier tick: one batch planned and landed. */
    std::vector<TierJob> tick(int64_t batch = 64) {
        std::vector<TierJob> v;
        if (pc.writeback_waiting()) pc.plan_writeback(batch, &v);
        for (const TierJob& j : v) tiers.report(j, true);
        invariants(*this);
        return v;
    }
    int64_t slots() { return tiers.arena().used_slots(); }
    /* Every entry of a host-only chain back into VRAM, as the engine restores it. */
    void restore(const std::vector<BlockHash>& hs) {
        std::vector<TierJob> jobs(hs.size());
        for (size_t i = 0; i < hs.size(); ++i) CHECK(tiers.plan_promote(hs[i], &jobs[i]));
        std::vector<int32_t> ids;
        CHECK(kv.reserve_blocks(1, (int64_t)hs.size(), &ids) == (int64_t)hs.size());
        for (size_t i = 0; i < hs.size(); ++i) {
            jobs[i].started = true;
            jobs[i].blocks = { ids[i] };
            tiers.report(jobs[i], true, rad_mono_ns());
            CHECK(pc.rebind(jobs[i].key, jobs[i].blocks) == RAD_OK);
        }
        pc.settle();
        invariants(*this);
    }
};

/* How many of a conversation's entries are indexed from its start, with nothing of it after the first that is not. */
int kept(const Overlap& x, const std::vector<BlockHash>& keys) {
    int n = 0;
    while (n < (int)keys.size() && x.pc.indexed(keys[(size_t)n])) ++n;
    for (size_t i = (size_t)n; i < keys.size(); ++i) CHECK(!x.pc.indexed(keys[i]));
    return n;
}

/* Everything leaves VRAM, its end first, with the tier's ticks between. */
void leave_vram(Overlap& x) {
    for (int i = 0; i < 4096 && x.pc.resident() > 0; ++i) {
        x.tick();
        if (x.pc.trim(1) == 0) x.tick(1);
    }
    CHECK(x.pc.resident() == 0);
}

/* The host of 12 with an overlap of 2 has room for 10 entries. */
void conversation_larger_than_its_room() {
    g_case = "a conversation larger than the host keeps as much of its start as fits";
    for (const int n : { 9, 10, 11, 12, 15, 21, 22, 40 }) {
        Overlap x(12, 2);
        x.publish(0, n);
        leave_vram(x);
        CHECK(kept(x, Cache::keys(0, n)) == std::min(n, 10));
    }
    g_case = "the newer chain keeps its start and displaces the older end";
    for (const int n : { 4, 5, 9, 10, 11 }) {
        Overlap x(12, 2);
        x.publish(0, 6);
        leave_vram(x);
        x.publish(1, n);
        leave_vram(x);
        CHECK(kept(x, Cache::keys(0, 6)) == std::max(0, 10 - n));
        CHECK(kept(x, Cache::keys(1, n)) == std::min(n, 10));
    }
    g_case = "a reused one takes the older one's end, and what it still lacks is its own end";
    {
        Overlap x(12, 2);
        x.publish(0, 6);
        leave_vram(x);
        x.publish(1, 11);
        x.adopt(1, 11);
        x.adopt(1, 11);                                /* twice: the count halves once while it leaves */
        leave_vram(x);
        CHECK(kept(x, Cache::keys(1, 11)) == 10 && kept(x, Cache::keys(0, 6)) == 0);
    }
    g_case = "conversations behind one system prompt: the common stem survives the older branches";
    for (const int own : { 3, 4, 6, 12 }) {
        Overlap x(12, 2);
        x.publish(0, 5);                               /* entry 0 is the shared prompt */
        leave_vram(x);
        for (int family = 1; family < 6; ++family) {
            std::vector<int32_t> t = Cache::prompt(0, 1);
            const std::vector<int32_t> rest = Cache::prompt(100 + family, own);
            t.insert(t.end(), rest.begin(), rest.end());
            x.publish_tokens(t);
            leave_vram(x);
            CHECK(kept(x, Cache::keys(0, 5)) >= 1);
            const std::vector<BlockHash> hs = Cache::chain(t);
            CHECK(kept(x, hs) == std::min(10, 1 + own));
        }
    }
}

void overlap_method() {
    const std::vector<BlockHash> a = Cache::keys(0, 2), b = Cache::keys(1, 2), l = Cache::keys(0, 4);
    g_case = "copies follow the order entries leave VRAM, and a trim takes the clean front";
    {
        Overlap x(64, 2);
        x.publish(0, 4);
        const std::vector<TierJob> v = x.tick(3);
        CHECK(v.size() == 3 && v[0].key == l[3] && v[1].key == l[2] && v[2].key == l[1]);
        CHECK(x.pc.clean_front() == 3);
        CHECK(x.pc.trim(8) == 3);                      /* l[0] has no copy: a trim loses nothing */
        CHECK(x.pc.resident() == 1 && x.pc.size() == 4 && x.pc.stats().evictions == 0);
        CHECK(x.tiers.stats().front_clean == 1 && x.pc.clean_front() == 0);
        CHECK(x.pc.trim(1) == 0 && x.tiers.stats().front_unclean == 1);
        invariants(x);
    }
    g_case = "an entry in use again keeps its copy as surplus, and is clean again with no copy";
    {
        Overlap x(64, 2);
        x.publish(0, 4);
        CHECK(x.tick().size() == 4 && x.slots() == 4);
        CHECK(x.pc.lookup(Cache::prompt(0, 3), {}).n_attn_tokens == 2 * kBlock);
        CHECK(x.slots() == 4 && CacheMethodTestAccess::surplus(x.pc) == 2);
        invariants(x);
        CHECK(x.pc.clean_front() == 4 && CacheMethodTestAccess::surplus(x.pc) == 0);
        CHECK(x.tick().empty() && x.tiers.stats().to_host == 4);
    }
    g_case = "a restore keeps its host copy as surplus, counted as neither history nor overlap";
    {
        Overlap x(64, 2);
        x.publish(0, 4);
        x.tick();
        CHECK(x.pc.trim(8) == 4 && x.slots() == 4 && x.tiers.host_only_entries() == 4);
        x.restore(l);
        CHECK(x.slots() == 4 && x.pc.resident() == 4 && x.tiers.host_only_entries() == 0);
        CHECK(CacheMethodTestAccess::surplus(x.pc) == 4);
        CHECK(x.pc.clean_front() == 4 && x.tick().empty() && x.pc.trim(8) == 4 && x.tiers.stats().to_host == 4);
    }
    g_case = "a copy that finds no free slot takes a surplus copy's, never history";
    {
        Overlap x(4, 2);                               /* history (the permanent part) holds 2 */
        x.publish(0, 4);
        CHECK(x.tick().size() == 4 && x.slots() == 4);
        CHECK(x.pc.trim(2) == 2 && x.tiers.host_only_entries() == 2);      /* l[3], l[2] are history */
        x.publish(1, 2);
        CHECK(x.pc.lookup(Cache::prompt(0, 3), {}).n_attn_tokens == 2 * kBlock);   /* l[0], l[1] behind b */
        CHECK(x.tiers.free_slots() == 0 && CacheMethodTestAccess::surplus(x.pc) == 2);
        CHECK(x.pc.clean_front() == 0);                /* b first, with no copy: surplus is not overlap */
        invariants(x);
        CHECK(x.pc.writeback_waiting());
        const std::vector<TierJob> v = x.tick();
        CHECK(v.size() == 2 && v[0].key != l[0] && v[0].key != l[1] && v[1].key != l[0] && v[1].key != l[1]);
        CHECK(x.tiers.host_only_entries() == 2 && x.tiers.stats().host_drops == 0 && x.pc.stats().evictions == 0);
        CHECK(x.slots() == 4 && CacheMethodTestAccess::surplus(x.pc) == 0 && x.pc.clean_front() == 2);
        CHECK(!x.tiers.has_copy(l[0]) && !x.tiers.has_copy(l[1]));
    }
    g_case = "beside a decode-only step only the copies the front needs go: to the overlap, or to the demand";
    {
        Overlap x(64, 2);                              /* the overlap: 2 */
        x.publish(0, 4);
        auto plan = [&](bool decode_only) {
            std::vector<TierJob> v;
            if (x.pc.writeback_waiting()) x.pc.plan_writeback(64, &v, decode_only);
            for (const TierJob& j : v) x.tiers.report(j, true);
            return v.size();
        };
        CHECK(plan(true) == 2 && x.pc.clean_front() == 2);
        CHECK(plan(true) == 0 && x.tiers.stats().paced == 2);
        x.pc.set_demand(4, false);
        CHECK(plan(true) == 2 && x.pc.clean_front() == 4);
        x.pc.set_demand(0, false);
        invariants(x);
    }
    g_case = "beside a decode-only step copy-all copies nothing but for a demand";
    {
        Cache x(true);
        x.publish(0, 4);
        std::vector<TierJob> v;
        x.pc.plan_writeback(64, &v, true);
        CHECK(v.empty() && x.tiers.stats().paced == 1);
        x.pc.plan_writeback(64, &v, false);
        CHECK(v.size() == 4);
        for (const TierJob& j : v) x.tiers.report(j, true);
    }
    g_case = "a surplus copy is kept while the front holds the overlap, and given up when it falls short";
    {
        Overlap x(4, 2);                               /* the overlap: 2 */
        x.publish(0, 2);
        CHECK(x.tick().size() == 2);                   /* l: the clean front */
        x.publish(1, 2);
        CHECK(x.tick().size() == 2 && x.tiers.free_slots() == 0);   /* b too: every slot holds a copy */
        x.publish(2, 2);                               /* c, no copy */
        CHECK(x.pc.lookup(Cache::prompt(1, 3), {}).n_attn_tokens == 2 * kBlock);   /* b used again: surplus, behind c */
        CHECK(x.pc.clean_front() == 2 && CacheMethodTestAccess::surplus(x.pc) == 2);
        CHECK(!x.pc.writeback_waiting() && x.tick().empty() && CacheMethodTestAccess::surplus(x.pc) == 2);
        CHECK(x.pc.trim(1) == 1 && x.pc.clean_front() == 1);       /* the front falls below the overlap */
        const std::vector<TierJob> v = x.tick();
        CHECK(v.size() == 1 && CacheMethodTestAccess::surplus(x.pc) == 1 && x.pc.clean_front() == 2);
        invariants(x);
    }
    g_case = "a surplus copy is freed only for an entry that leaves VRAM before it";
    {
        Overlap x(2, 2);
        x.publish(0, 2);
        CHECK(x.tick().size() == 2 && x.tiers.free_slots() == 0);
        x.publish(1, 1);
        CHECK(x.pc.lookup(Cache::prompt(0, 3), {}).n_attn_tokens == 2 * kBlock);
        x.publish(2, 2);                               /* b, then l's surplus, then c */
        CHECK(CacheMethodTestAccess::surplus(x.pc) == 2 && x.pc.clean_front() == 0);
        const std::vector<TierJob> v = x.tick();
        CHECK(v.size() == 1 && v[0].key == Cache::keys(1, 1)[0]);   /* b takes one; c would only trade places */
        CHECK(CacheMethodTestAccess::surplus(x.pc) == 1 && x.slots() == 2 && x.tiers.host_only_entries() == 0);
    }
    g_case = "a surplus copy still out is not freed; it lands as surplus";
    {
        Overlap x(2, 2);
        x.publish(0, 2);
        std::vector<TierJob> out;
        x.pc.plan_writeback(2, &out);
        CHECK(out.size() == 2 && x.tiers.free_slots() == 0);
        x.publish(1, 2);
        CHECK(x.pc.lookup(Cache::prompt(0, 3), {}).n_attn_tokens == 2 * kBlock);
        CHECK(CacheMethodTestAccess::surplus(x.pc) == 2 && CacheMethodTestAccess::check(x.tiers, x.pc, out).clean());
        std::vector<TierJob> none;
        if (x.pc.writeback_waiting()) x.pc.plan_writeback(2, &none);
        CHECK(none.empty() && x.tiers.copy_out(l[0]) && x.tiers.copy_out(l[1]));
        for (const TierJob& j : out) x.tiers.report(j, true);
        CHECK(x.slots() == 2 && x.tiers.has_copy(l[0]) && x.tiers.stats().to_host == 2);
        CHECK(CacheMethodTestAccess::surplus(x.pc) == 2);
        invariants(x);
        CHECK(x.tick().size() == 2 && x.slots() == 2 && x.pc.clean_front() == 2 && !x.tiers.has_copy(l[0]));
    }
    g_case = "the bounded flush copies no further than the room asked for";
    {
        Overlap x(64, 2);
        x.publish(0, 4);
        x.publish(1, 4);
        PCBinding<PrefixCache> binding(&x.pc);
        int64_t copied = 0;
        binding.flush_fn = [&x, &copied]() {
            bool landed = false;
            for (std::vector<TierJob> v; !(v = x.tick()).empty(); landed = true) copied += (int64_t)v.size();
            return landed;
        };
        CHECK(binding.evict(2) == 2);
        CHECK(copied == 2 && x.pc.stats().evictions == 0);
        CHECK(x.tick().size() == 6);                   /* the bound ends with the call */
    }
    /* Four slots, two of them the overlap: A takes the permanent two. */
    auto fill = [](Overlap& x) {
        x.publish(0, 2);
        x.tick();
        CHECK(x.pc.trim(8) == 2 && x.tiers.host_only_entries() == 2);
    };
    g_case = "a full permanent part: a tie keeps the newer; a conversation that came back replaces it";
    {
        Overlap x(4, 2);
        fill(x);
        x.publish(1, 2);
        CHECK(x.tick().size() == 2);
        CHECK(x.pc.trim(8) == 2);
        CHECK(x.pc.indexed(b[0]) && x.pc.indexed(b[1]) && !x.pc.indexed(a[0]) && !x.pc.indexed(a[1]));
        CHECK(x.slots() == 2);
        invariants(x);
        x.publish(0, 2);                               /* back: remembered by its keys */
        CHECK(x.tick().size() == 2);
        CHECK(x.pc.trim(8) == 2);
        CHECK(x.pc.indexed(a[0]) && x.pc.indexed(a[1]) && !x.pc.indexed(b[0]) && !x.pc.indexed(b[1]));
        CHECK(x.tiers.stats().host_drops == 4);
        invariants(x);
    }
    /* A fills all four while there is no reserve; then the reserve is two. */
    g_case = "a short front with no free slot takes room from the permanent part";
    for (const bool restoring : { false, true }) {
        Overlap x(4, 0);
        x.publish(0, 4);
        x.tick();
        CHECK(x.pc.trim(8) == 4);
        x.publish(1, 2);
        CHECK(!x.pc.writeback_waiting());              /* no reserve: only free slots take copies */
        x.pc.note_reserve(1, 2);
        if (restoring) x.pc.set_demand(2, true);
        const std::vector<TierJob> v = x.tick();
        if (restoring) {                               /* a restore's room removes nothing */
            CHECK(v.empty() && x.pc.size() == 6);
            x.pc.set_demand(0, false);
            continue;
        }
        CHECK(v.size() == 1 && !x.pc.indexed(l[3]) && x.pc.indexed(l[2]));   /* the end of the chain left first */
        CHECK(x.tick().size() == 1 && !x.pc.indexed(l[2]));
        CHECK(!x.pc.writeback_waiting() && x.tiers.host_only_entries() == 2);
    }
    g_case = "admission keeps an entry a waiting request holds";
    {
        Overlap x(4, 2);
        fill(x);                                       /* A has the permanent part */
        x.publish(1, 2);
        x.tick();
        x.pc.hold(8, Cache::prompt(1, 3), {});         /* a waiting request holds B */
        CHECK(x.pc.trim(8) == 2);
        CHECK(x.pc.indexed(b[0]) && x.pc.indexed(b[1]));
        x.pc.release(8);
        invariants(x);
    }
    /* A chain of 80 whose last block stays in VRAM: 79 host-only entries with a child each, all of them older than
     * B, the one host-only leaf, which left after them. */
    auto long_chain = [](Overlap& x) {
        x.publish(0, 80);
        while (!x.tick().empty()) {}
        auto m = std::make_unique<Scripted>();
        m->is_exclusive = true;
        m->reclaim = [](const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) {
            std::vector<kvc::Candidate> got = drain(q.resident);
            std::sort(got.begin(), got.end(),
                      [](const kvc::Candidate& l, const kvc::Candidate& r) { return l.value.depth < r.value.depth; });
            for (const auto& c : got)
                if (c.value.depth < 79) p.take.push_back({ c.id, kvc::ReclaimAction::Demote });
        };
        CacheMethodTestAccess::set(x.tiers, std::move(m));
        CHECK(x.pc.trim(79) == 79 && x.pc.resident() == 1);
        CacheMethodTestAccess::set(x.tiers, kvc::make_overlap());
        x.publish(1, 1);
        while (!x.tick().empty()) {}
        m = std::make_unique<Scripted>();
        m->is_exclusive = true;
        m->reclaim = [](const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) {
            for (const auto& c : drain(q.resident))
                if (c.value.depth == 0) p.take.push_back({ c.id, kvc::ReclaimAction::Demote });
        };
        CacheMethodTestAccess::set(x.tiers, std::move(m));
        CHECK(x.pc.trim(1) == 1 && x.tiers.host_only_entries() == 80);
        CacheMethodTestAccess::set(x.tiers, kvc::make_overlap());
        invariants(x);
    };
    g_case = "the oldest host-only leaf is found behind any number of older entries with children";
    {
        Overlap x(81, 1);                              /* 80 permanent, all taken */
        long_chain(x);
        CHECK(x.pc.trim(1) == 1);                      /* the chain's end leaves: a tie with B, so it goes */
        CHECK(x.pc.indexed(b[0]) && x.tiers.host_only_entries() == 80 && x.pc.size() == 80);
        invariants(x);
    }
    g_case = "a short front takes its room from a leaf behind older entries with children";
    {
        Overlap x(81, 1);
        long_chain(x);
        x.pc.note_reserve(1, 2);                       /* the chain's end is the front: one clean, two wanted */
        x.publish(2, 1);
        const std::vector<TierJob> v = x.tick();
        CHECK(v.size() == 1 && v[0].key == Cache::keys(2, 1)[0] && !x.pc.indexed(b[0]));
        CHECK(x.pc.clean_front() == 2);
    }
    g_case = "a host-only entry gaining a child is no longer a leaf";
    {
        Overlap x(64, 2);
        x.publish(0, 2);
        x.tick();
        CHECK(x.pc.trim(8) == 2);
        TierJob j;
        CHECK(x.tiers.plan_promote(a[1], &j));         /* in flight: publication leaves a[1] where it is */
        x.publish(0, 4);
        CHECK(CacheMethodTestAccess::check(x.tiers, x.pc, { j }).clean());
        x.tiers.report(j, false);                      /* never started: it stays on the host */
        CHECK(x.pc.settle() == 0);
        invariants(x);
    }
    g_case = "an entry used while its copy is out keeps the copy when it lands";
    for (const bool lands : { true, false }) {
        Overlap x(64, 2);
        x.publish(0, 4);
        std::vector<TierJob> v;
        x.pc.plan_writeback(4, &v);
        CHECK(v.size() == 4);
        CHECK(x.pc.lookup(Cache::prompt(0, 3), {}).n_attn_tokens == 2 * kBlock);   /* l[0], l[1] used */
        for (const TierJob& j : v) x.tiers.report(j, lands);
        CHECK(x.slots() == (lands ? 4 : 0) && x.pc.clean_front() == (lands ? 4 : 0));
        invariants(x);
        CHECK(x.tick().size() == (lands ? 0u : 4u) && x.pc.clean_front() == 4);   /* a failed copy is made again */
    }
    g_case = "two uses while the copy is out land it once";
    {
        Overlap x(64, 2);
        x.publish(0, 4);
        std::vector<TierJob> v;
        x.pc.plan_writeback(4, &v);
        for (int use = 0; use < 2; ++use)
            CHECK(x.pc.lookup(Cache::prompt(0, 3), {}).n_attn_tokens == 2 * kBlock);
        for (const TierJob& j : v) x.tiers.report(j, true);
        CHECK(x.slots() == 4 && x.pc.clean_front() == 4 && x.tiers.stats().to_host == 4);
        invariants(x);
        CHECK(x.tick().empty() && x.slots() == 4);
    }
    /* Entries removed while their copies are out: removed for good, or published again under the same keys before
     * the old copies report. */
    for (const bool again : { false, true }) {
        g_case = again ? "the same keys published again before an old copy reports"
                       : "the cache cleared while copies are out";
        for (const bool lands : { true, false }) {
            Overlap x(64, 2);
            const int64_t all = x.kv.free_blocks(1);
            x.publish(0, 4);
            std::vector<TierJob> v;
            x.pc.plan_writeback(4, &v);
            CHECK(v.size() == 4);
            CHECK(x.pc.lookup(Cache::prompt(0, 3), {}).n_attn_tokens == 2 * kBlock);
            x.pc.clear();
            CHECK(x.pc.size() == 0 && x.kv.free_blocks(1) == all - 4);   /* the copies still read them */
            if (again) x.publish(0, 4);
            for (const TierJob& j : v) x.tiers.report(j, lands);
            x.pc.settle();
            CHECK(x.slots() == 0 && x.pc.clean_front() == 0);
            CHECK(x.kv.free_blocks(1) == all - (again ? 4 : 0));         /* the old blocks, once each */
            invariants(x);
            if (!again) continue;
            CHECK(x.pc.resident() == 4 && x.tick().size() == 4 && x.slots() == 4 && x.pc.clean_front() == 4);
        }
    }
    g_case = "an entry evicted while its copy is out";
    for (const bool lands : { true, false }) {
        Overlap x(64, 2);
        const int64_t all = x.kv.free_blocks(1);
        x.publish(0, 4);
        std::vector<TierJob> v;
        x.pc.plan_writeback(4, &v);
        PCBinding<PrefixCache> binding(&x.pc);         /* no flush: the copies stay out */
        CHECK(binding.evict(4) >= 0 && x.pc.size() == 0);
        CHECK(x.kv.free_blocks(1) == all - 4);
        for (const TierJob& j : v) x.tiers.report(j, lands);
        x.pc.settle();
        CHECK(x.slots() == 0 && x.kv.free_blocks(1) == all);
        invariants(x);
    }
    g_case = "only an adoption of a cached entry counts as reuse";
    {
        Overlap x(64, 2);
        auto counts = [&x, &b](uint32_t first, uint32_t second) {
            return CacheMethodTestAccess::reuse(x.pc, b[0]) == first && CacheMethodTestAccess::reuse(x.pc, b[1]) == second;
        };
        x.publish(1, 2);
        x.publish(1, 2);                               /* an identical request that ran beside it */
        CHECK(counts(0, 0));
        CHECK(x.pc.lookup(Cache::prompt(1, 3), {}).n_attn_tokens == 2 * kBlock);
        CHECK(counts(0, 0));                           /* looked up, never adopted: the adoption failed */
        x.adopt(1, 2);
        CHECK(counts(1, 1));
        x.pc.note_adopted(Cache::prompt(1, 2), {}, kBlock, 2 * kBlock);   /* the first was counted before */
        CHECK(counts(1, 2));
        x.publish_tokens(Cache::prompt(1, 2), 2 * kBlock);
        CHECK(counts(1, 2));
        invariants(x);
    }
    g_case = "refused arrivals age a RAM tier full of returns";
    {
        Overlap x(12, 2);
        x.publish(0, 10);
        x.adopt(0, 10);
        leave_vram(x);
        CHECK(kept(x, Cache::keys(0, 10)) == 10);
        for (int i = 1; i <= 60; ++i) {
            x.publish(i, 4);
            leave_vram(x);
            if (i >= 4) {
                CHECK(kept(x, Cache::keys(i, 4)) == 4);
                CHECK(kept(x, Cache::keys(0, 10)) == 0);
            }
            CHECK(x.tiers.host_only_entries() <= 10);
            invariants(x);
        }
    }
    g_case = "a removed key gains one when another request brings it back, none when the one that had it does";
    for (const int64_t mine : { 0, 1, 2 }) {           /* entries the publishing request had before */
        Overlap x(4, 2);
        x.publish(1, 2);
        leave_vram(x);
        x.publish(0, 2);
        x.tick();
        CHECK(x.pc.trim(8) == 2 && !x.pc.indexed(b[0]));   /* B is older and goes */
        x.publish_tokens(Cache::prompt(1, 2), mine * kBlock);
        CHECK(CacheMethodTestAccess::reuse(x.pc, b[0]) == (mine > 0 ? 0u : 1u));
        CHECK(CacheMethodTestAccess::reuse(x.pc, b[1]) == (mine > 1 ? 0u : 1u));
    }
    g_case = "the engine's binding counts a recompute's hit into the output, and publishes what it had";
    {
        Overlap x(64, 2);
        PCBinding<PrefixCache> binding(&x.pc);
        const std::vector<int32_t> all = Cache::prompt(1, 2);
        Request r;
        r.id = 77;
        r.prompt.assign(all.begin(), all.begin() + kBlock);
        r.output.assign(all.begin() + kBlock, all.end());
        x.publish(1, 2);
        r.n_cached = 2 * kBlock;
        binding.note_adopted(r);
        CHECK(CacheMethodTestAccess::reuse(x.pc, b[0]) == 1 && CacheMethodTestAccess::reuse(x.pc, b[1]) == 1);
        r.cache_counted = 2 * kBlock;
        binding.note_adopted(r);                       /* nothing past what it has counted */
        CHECK(CacheMethodTestAccess::reuse(x.pc, b[0]) == 1 && CacheMethodTestAccess::reuse(x.pc, b[1]) == 1);
        invariants(x);
    }
    g_case = "the engine's binding says what a publishing request had";
    {
        Overlap x(4, 2);
        PCBinding<PrefixCache> binding(&x.pc);
        x.publish(1, 2);
        leave_vram(x);
        x.publish(0, 2);
        x.tick();
        CHECK(x.pc.trim(8) == 2 && !x.pc.indexed(b[0]));
        Request r;
        r.id = 77;
        r.prompt = Cache::prompt(1, 2);
        r.cache_counted = 2 * kBlock;                  /* it had published both before */
        CHECK(x.kv.add_sequence(r.id) == RAD_OK && x.kv.ensure(r.id, 2 * kBlock) == RAD_OK);
        CHECK(binding.insert(r, { x.kv.block_table(r.id, 1) }, 2 * kBlock) == RAD_OK);
        x.kv.free_sequence(r.id);
        CHECK(CacheMethodTestAccess::reuse(x.pc, b[0]) == 0 && CacheMethodTestAccess::reuse(x.pc, b[1]) == 0);
        invariants(x);
    }
    g_case = "a removed key's count is aged for the time it was gone";
    for (const int epochs : { 0, 1, 8 }) {
        Overlap x(4, 2);
        CHECK(CacheMethodTestAccess::ghost_room(x.pc) == 4);   /* taken at the start, not at the first drop */
        x.publish(0, 2);
        for (int i = 0; i < 3; ++i) x.adopt(0, 2);     /* A was reused three times, B once */
        x.tick();
        CHECK(x.pc.trim(8) == 2);
        x.publish(1, 2);
        x.adopt(1, 2);
        x.tick();
        CHECK(x.pc.trim(8) == 2 && !x.pc.indexed(a[0]));
        CacheMethodTestAccess::age(x.pc, x.tiers, epochs);
        x.publish(0, 2);
        const uint32_t want = (3u >> (epochs + 1)) + 1u;    /* what it had, halved per epoch, and this return */
        CHECK(CacheMethodTestAccess::reuse(x.pc, a[0]) == want);
        CHECK(CacheMethodTestAccess::reuse(x.pc, a[1]) == want);
    }
    g_case = "an entry refused a place stays when others follow it, and an end goes for it";
    {
        struct ParentFirst final : kvc::CacheMethod {  /* offers a chain's first block first, and admits nothing */
            std::string_view name() const override { return "parent-first"; }
            void plan_writeback(const kvc::WritebackRequest&, kvc::WritebackPlan&) override {}
            void plan_reclaim(const kvc::ReclaimRequest& q, kvc::ReclaimPlan& p) override {
                for (const auto& c : drain(q.resident))
                    if (c.value.depth == 0) p.take.push_back({ c.id, kvc::ReclaimAction::Demote });
            }
            bool exclusive() const override { return true; }
            int64_t overlap_target(int64_t r) const override { return r; }
            bool admits(const kvc::EntryValue&, const kvc::EntryValue&) const override { return false; }
        };
        Overlap x(4, 2);
        fill(x);
        x.publish(1, 2);
        x.tick();
        CacheMethodTestAccess::set(x.tiers, std::make_unique<ParentFirst>());
        (void)x.pc.trim(1);                            /* b[0] is refused; b[1], still in VRAM, needs it */
        CHECK(x.pc.indexed(b[0]) && x.pc.indexed(b[1]));
        CHECK(x.pc.indexed(a[0]) && !x.pc.indexed(a[1]));
        invariants(x);
    }
    g_case = "what an exclusive method may not ask for";
    {
        Overlap x(64, 2);
        x.publish(0, 4);
        x.tick();
        CHECK(x.pc.trim(2) == 2);
        x.publish(1, 4);
        auto m = std::make_unique<Scripted>();
        m->is_exclusive = true;
        size_t seen = 0;
        m->writeback = [&seen](const auto& q, auto& p) {
            seen = drain(q.waiting).size();
            drain(q.host_only);
            p.victims = { 0, 1, 99 };                  /* no slot is short: nothing may be removed */
            p.copy = { 99, 0, 0 };
        };
        CacheMethodTestAccess::set(x.tiers, std::move(m));
        std::vector<TierJob> v;
        x.pc.plan_writeback(3, &v);
        CHECK(seen == 3 && v.size() == 1 && x.pc.size() == 8);
        for (const TierJob& j : v) x.tiers.report(j, true);
        invariants(x);
    }
}

#ifdef BC_KV_RANKED_CUTS   /* experiment kv-conversation (rad0133) */
/* ------------------------------------------------------------------ a method that ranks conversations */

/* Two conversations that have each come back once leave VRAM for a 12-entry host with a 2-entry window, then a short
 * one-off and a long one. Returns the entries held of each, from its start, after each of the three steps. */
std::vector<std::array<int, 4>> held_of_conversations(std::unique_ptr<kvc::CacheMethod> method) {
    Overlap x(12, 2);
    CacheMethodTestAccess::set(x.tiers, std::move(method));
    x.pc.set_tiers(&x.tiers);
    const int blocks[4] = { 8, 8, 2, 8 };
    std::vector<std::array<int, 4>> seen;
    const auto leave_vram = [&] {
        for (int i = 0; i < 64 && x.pc.resident() > 0; ++i) {
            x.tick();
            if (x.pc.trim(1) == 0) x.tick(1);
        }
        CHECK(x.pc.resident() == 0 && x.tiers.arena().used_slots() <= 12);
        std::array<int, 4> held{};
        for (int family = 0; family < 4; ++family) {
            const std::vector<BlockHash> keys = Cache::keys(family, blocks[family]);
            int n = 0;
            while (n < blocks[family] && x.pc.indexed(keys[(size_t)n])) ++n;
            for (int i = n; i < blocks[family]; ++i) CHECK(!x.pc.indexed(keys[(size_t)i]));   /* a prefix, no gap */
            held[(size_t)family] = n;
        }
        invariants(x);
        seen.push_back(held);
    };
    for (int family = 0; family < 2; ++family) {
        x.publish(family, 6);
        x.adopt(family, 6);
        x.publish(family, blocks[family]);
    }
    leave_vram();
    for (int family = 2; family < 4; ++family) {
        x.publish(family, blocks[family]);
        leave_vram();
    }
    return seen;
}

void conversation_method() {
    g_case = "both methods retain the latest return and the start of the older one";
    const auto ranked = held_of_conversations(kvc::make_conversation()), plain = held_of_conversations(kvc::make_overlap());
    CHECK(ranked[0][0] == 2 && ranked[0][1] == 8);
    CHECK(plain[0][0] == 2 && plain[0][1] == 8);
    g_case = "a short one-off takes the older return's entries, not the latest one's";
    CHECK(ranked[1][1] == 8 && ranked[1][2] == 2 && ranked[1][0] < ranked[0][0]);
    g_case = "past one turnover of the host the latest return gives up its end first, and keeps a prefix";
    CHECK(ranked[2][3] == 8 && ranked[2][1] < 8);
    if (g_failed)
        for (size_t i = 0; i < ranked.size(); ++i)
            std::fprintf(stderr, "  step %zu: conversation %d %d %d %d, overlap %d %d %d %d\n", i, ranked[i][0], ranked[i][1],
                         ranked[i][2], ranked[i][3], plain[i][0], plain[i][1], plain[i][2], plain[i][3]);
}

void shared_block_owners() {
    g_case = "a block stays on a row while any conversation walks it, over growth, absorption and a drop";
    Tier x(8);
    CacheMethodTestAccess::set(x.t, kvc::make_conversation());
    for (int i = 0; i < 5; ++i) x.publish(i, 10 + i);
    const auto chain = [](std::initializer_list<int> ids) {
        std::vector<BlockHash> v;
        for (int i : ids) v.push_back(key_of(i));
        return v;
    };
    x.t.note_session(1, chain({ 0, 1 }), 2 * kBlock, 20, "", -1);
    x.t.note_session(2, chain({ 0, 1, 2 }), 3 * kBlock, 21, "", -1);       /* absorbs 1 */
    x.t.note_session(3, chain({ 0, 3 }), 2 * kBlock, 22, "", -1);          /* shares block 0 */
    x.t.note_session(4, chain({ 0, 3 }), 2 * kBlock, 23, "", -1);          /* the same turn again */
    CHECK(!x.t.unrowed(key_of(0)) && !x.t.unrowed(key_of(2)) && !x.t.unrowed(key_of(3)) && x.t.unrowed(key_of(4)));
    x.t.cut_session(2, 0, 0);
    CHECK(!x.t.unrowed(key_of(0)) && x.t.unrowed(key_of(1)) && x.t.unrowed(key_of(2)) && !x.t.unrowed(key_of(3)));
    x.t.cut_session(4, 1, kBlock);
    CHECK(!x.t.unrowed(key_of(0)) && x.t.unrowed(key_of(3)));
    x.t.cut_session(4, 0, 0);
    CHECK(x.t.unrowed(key_of(0)));
}
#endif
}  // namespace

/* --prefix-cache-early-publish: a request still prefilling indexes its prompt's whole entries (PrefixCache::
 * append_prompt). Here a cache with no recurrent state: the checkpoint gate is the engine's mem_test's. */
/* --prefix-cache-save writes only entries with a host copy. An exclusive method makes one as an entry nears the end of
 * VRAM, so a stop copies the rest first, the most recently used first. */
void save_drain() {
    const std::vector<BlockHash> first = Cache::keys(0, 4), last = Cache::keys(1, 4);
    const auto converse = [](Overlap& x, int family) {
        x.publish(family, 4);
        x.tiers.note_session((uint64_t)family + 1, Cache::keys(family, 4), 4 * kBlock, rad_mono_ns());
    };
    const auto drain = [](Overlap& x) {
        PrefixCache::SaveSnapshot source, view;
        CHECK(x.pc.prepare_save("id", nullptr, &source, nullptr, true) == RAD_OK);
        CHECK(bc::kv_cache::bounded_view(source, UINT64_MAX, view, x.tiers.host_capacity(), true));
        x.pc.begin_save_copies(view);
        for (;;) {
            std::vector<TierJob> v;
            x.pc.plan_save_copies(2, &v);
            if (v.empty()) break;
            for (const TierJob& j : v) x.tiers.report(j, true);
            invariants(x);
        }
    };
    const auto all = [](const Overlap& x, const std::vector<BlockHash>& hs, bool copied) {
        for (const BlockHash& h : hs) CHECK(x.tiers.has_copy(h) == copied);
    };
    const char* dir = std::getenv("TMPDIR");
    const std::string path = std::string(dir ? dir : "/tmp") + "/bc-kv-save-" + std::to_string(::getpid());
    g_case = "a conversation that lives only in VRAM is saved and loaded again";
    {
        Overlap x(64, 2);
        converse(x, 0);
        converse(x, 1);
        PrefixCache::FileStats st;
        CHECK(x.pc.save(path, "id", nullptr, &st) == RAD_OK && st.entries == 0);   /* without the drain */
        drain(x);
        all(x, first, true);
        all(x, last, true);
        CHECK(x.pc.save(path, "id", nullptr, &st) == RAD_OK && st.entries == 8);
        Overlap y(64, 2);
        CHECK(y.pc.load(path, "id", nullptr, &st) == RAD_OK && st.entries == 8);
        CHECK(y.tiers.host_only_entries() == 8);
        invariants(y);
        y.restore(last);
        CHECK(y.pc.drop_vram() == 4);
        invariants(y);
    }
    g_case = "after restart an old conversation expires behind a fresh one in the file";
    {
        Overlap x(64, 2);
        converse(x, 0);
        converse(x, 1);
        drain(x);
        PrefixCache::SaveSnapshot snap;
        PrefixCache::FileStats st{};
        CHECK(x.pc.prepare_save("id", nullptr, &snap) == RAD_OK);
        constexpr uint64_t ttl = 1000000000;
        for (auto& e : snap.ents)
            e.age_ns = std::find(first.begin(), first.end(), e.key) == first.end() ? 0 : 2 * ttl;
        std::stable_sort(snap.ents.begin(), snap.ents.end(),
                         [](const auto& a, const auto& b) { return a.age_ns < b.age_ns; });
        CHECK(PrefixCache::write_save(path, snap, &st) == RAD_OK);
        x.pc.finish_save(&snap, nullptr);
        Overlap y(64, 2);
        CHECK(y.pc.load(path, "id", nullptr, &st) == RAD_OK && st.entries == 8);
        invariants(y);
        CHECK(y.pc.expire(rad_mono_ns(), ttl, false, nullptr) == 4);
        CHECK(kept(y, first) == 0 && kept(y, last) == 4);
        invariants(y);
    }
    g_case = "park a full pool, restore the newest conversations and evict parked entries";
    {
        Overlap x(12, 2);
        const int count = int(x.kv.free_blocks(1) / 4);
        CHECK(count >= 4);
        for (int i = 0; i < count; ++i) converse(x, i);
        CHECK(x.kv.free_blocks(1) < 4);
        invariants(x);
        bool saving = false;
        bc::kv_cache::park_exclusive(x.pc, nullptr, x.tiers.host_capacity(), saving, [&] {
            CHECK(saving);
            std::vector<TierJob> jobs;
            x.pc.plan_save_copies(2, &jobs);
            for (const auto& job : jobs) x.tiers.report(job, true);
            return !jobs.empty();
        });
        CHECK(!saving);
        CHECK(x.pc.drop_vram() == count * 4);
        invariants(x);
        CHECK(x.tiers.host_only_entries() == 12);
        for (int i : {count - 1, count - 2}) {
            const auto keys = Cache::keys(i, 4);
            CHECK(kept(x, keys) == 4);
            x.restore(keys);
            CHECK(x.pc.lookup(Cache::prompt(i, 4), {}).n_attn_tokens == 3 * kBlock);
            invariants(x);
        }
        leave_vram(x);
        for (int i = count; i < count + 5; ++i) {
            converse(x, i);
            leave_vram(x);
            invariants(x);
        }
        for (int i = count - 3; i < count; ++i) CHECK(kept(x, Cache::keys(i, 4)) == 0);
    }
    g_case = "a shared prompt does not promote its oldest conversation";
    {
        Overlap x(64, 2);
        for (int family : {0, 1, 2}) converse(x, family);
        PrefixCache::SaveSnapshot snap;
        CHECK(x.pc.prepare_save("id", nullptr, &snap, nullptr, true) == RAD_OK);
        // Give A and C the same recently touched start. The row ends still identify A, B and C.
        const auto newest = Cache::keys(2, 4);
        for (auto& row : snap.rows)
            if (row.chain.back() == first.back()) row.chain.front() = newest.front();
        x.pc.rank_save_rows(snap);
        CHECK(snap.rows.size() == 3 && snap.rows[0].chain.back() == newest.back() &&
              snap.rows[1].chain.back() == last.back() && snap.rows[2].chain.back() == first.back());
    }
    g_case = "an unsuccessful copy cuts only its own conversation";
    {
        Overlap x(64, 2);
        converse(x, 0);
        converse(x, 1);
        PrefixCache::SaveSnapshot snap, view;
        CHECK(x.pc.prepare_save("id", nullptr, &snap, nullptr, true) == RAD_OK);
        x.pc.begin_save_copies(snap);
        std::vector<TierJob> jobs;
        x.pc.plan_save_copies(8, &jobs);
        for (const auto& job : jobs) x.tiers.report(job, job.key != first[2]);
        CHECK(!x.pc.bind_save_copies(snap));
        CHECK(bc::kv_cache::bounded_view(snap, UINT64_MAX, view, 8, false));
        CHECK(view.ents.size() == 6 && view.rows.size() == 2);
        for (const auto& row : view.rows) CHECK(row.chain.size() == (row.chain.front() == first.front() ? 2 : 4));
    }
    g_case = "a full host takes the most recent conversation";
    {
        Overlap x(4, 2);
        converse(x, 0);
        converse(x, 1);
        drain(x);
        all(x, last, true);
        all(x, first, false);
    }
    g_case = "older host-only entries give up their slots to what was still in VRAM";
    {
        Overlap x(4, 2);
        converse(x, 0);
        drain(x);                                      /* its copies, so a trim may let it leave VRAM */
        x.tick();
        /* The host keeps its two places beside the overlap; the other two are refused. */
        CHECK(x.pc.trim(8) == 4 && x.tiers.host_only_entries() == 2);
        converse(x, 1);
        drain(x);
        all(x, last, true);
        CHECK(x.tiers.host_only_entries() == 0);
        invariants(x);
    }
    g_case = "copies of older entries still in VRAM give up their places too";
    {
        Overlap x(6, 2);
        converse(x, 0);
        drain(x);
        all(x, first, true);                           /* resident and copied: nothing is host-only */
        x.tick();
        converse(x, 1);
        drain(x);
        all(x, last, true);
        for (size_t i = 0; i < first.size(); ++i) CHECK(x.tiers.has_copy(first[i]) == (i < 2));
        invariants(x);
    }
    std::remove(path.c_str());
}

void early_publish() {
    /* A sequence still running with `blocks` entries of family 0 computed: its id and its block table. */
    struct Live {
        Cache& c;
        uint64_t id;
        std::vector<int32_t> tokens;
        Live(Cache& cache, int family, int blocks) : c(cache), id(cache.next_id++), tokens(Cache::prompt(family, blocks)) {
            CHECK(c.kv.add_sequence(id) == RAD_OK);
            CHECK(c.kv.ensure(id, (int64_t)tokens.size()) == RAD_OK);
        }
        int append(int64_t from, int64_t upto, const PrefixCache::Appended& had, PrefixCache::Appended* out,
                   const std::vector<MMContentKey>& mm = {}) {
            return c.pc.append_prompt(id, tokens.data(), (int64_t)tokens.size(), mm, { &c.kv.block_table(id, 1) },
                                      from * kBlock, upto * kBlock, had.tail, had.tail_gen, out);
        }
        /* Its close: publishes as the scheduler does, then gives its blocks back. */
        void close() {
            CHECK(c.pc.insert(id, tokens, {}, { c.kv.block_table(id, 1) }, (int64_t)tokens.size()) == RAD_OK);
            c.pc.release(id);
            c.kv.free_sequence(id);
        }
    };
    const std::vector<BlockHash> a = Cache::keys(0, 8);
    g_case = "an early append indexes only the new entries, from where the last one ended";
    {
        Cache x(false);
        Live l(x, 0, 8);
        PrefixCache::Appended one, two, again;
        CHECK(l.append(0, 4, {}, &one) == RAD_OK && one.indexed == 4 * kBlock && one.added == 4 && one.tail == a[3]);
        CHECK(x.pc.indexed(a[3]) && !x.pc.indexed(a[4]) && x.pc.stats().early_published == 4);
        CHECK(l.append(4, 8, one, &two) == RAD_OK && two.indexed == 8 * kBlock && two.added == 4 && two.tail == a[7]);
        CHECK(l.append(8, 8, two, &again) == RAD_OK && again.added == 0 && again.indexed == 8 * kBlock);
        CHECK(x.pc.resident() == 8 && x.pc.stats().early_published == 8);
        invariants(x);
        /* the close publishes as usual, over what is already indexed */
        CHECK(x.pc.insert(l.id, l.tokens, {}, { x.kv.block_table(l.id, 1) }, (int64_t)l.tokens.size()) == RAD_OK);
        CHECK(x.pc.resident() == 8);
        x.kv.free_sequence(l.id);
        invariants(x);
    }
    g_case = "another request adopts the head while its publisher still runs, and it is counted as early";
    {
        Cache x(false);
        Live l(x, 0, 8);
        PrefixCache::Appended got;
        CHECK(l.append(0, 8, {}, &got) == RAD_OK);
        const std::vector<int32_t> longer = Cache::prompt(0, 10);
        CHECK(x.pc.lookup(longer, {}).n_attn_tokens == 8 * kBlock);
        x.pc.note_adopted(longer, {}, 0, 8 * kBlock);
        CHECK(x.pc.stats().early_admissions == 1 && x.pc.stats().early_adopted_tokens == 8 * kBlock);
        /* once it closed, the same entries are ordinary */
        CHECK(x.pc.insert(l.id, l.tokens, {}, { x.kv.block_table(l.id, 1) }, (int64_t)l.tokens.size()) == RAD_OK);
        x.pc.note_adopted(longer, {}, 0, 8 * kBlock);
        CHECK(x.pc.stats().early_admissions == 1);
        x.kv.free_sequence(l.id);
    }
    g_case = "an early append counts no reuse, and an entry already indexed keeps its blocks";
    {
        Overlap x(64, 2);
        x.publish(0, 4);
        std::vector<std::vector<int32_t>> before;
        CHECK(x.pc.lookup(Cache::prompt(0, 5), {}, &before).n_attn_tokens == 4 * kBlock);
        Live l(x, 0, 8);
        PrefixCache::Appended got;
        CHECK(l.append(0, 8, {}, &got) == RAD_OK && got.added == 4 && got.indexed == 8 * kBlock);
        std::vector<std::vector<int32_t>> after;
        CHECK(x.pc.lookup(Cache::prompt(0, 9), {}, &after).n_attn_tokens == 8 * kBlock);
        CHECK(before.size() == 1 && after.size() == 1 && after[0].size() >= before[0].size() &&
              std::equal(before[0].begin(), before[0].end(), after[0].begin()));
        for (const BlockHash& k : a) CHECK(CacheMethodTestAccess::reuse(x.pc, k) == 0);
        invariants(x);
    }
    g_case = "a parent that is no longer the one indexed ends the append";
    {
        Cache x(false);
        Live l(x, 0, 8);
        PrefixCache::Appended one, two;
        CHECK(l.append(0, 4, {}, &one) == RAD_OK);
        PrefixCache::Appended stale = one;
        stale.tail_gen += 1;
        CHECK(l.append(4, 8, stale, &two) == RAD_E_STATE && two.added == 0 && !x.pc.indexed(a[4]));
        PrefixCache::Appended bogus = one;
        bogus.tail = a[6];
        CHECK(l.append(4, 8, bogus, &two) == RAD_E_STATE);
        CHECK(l.append(4, 8, {}, &two) == RAD_E_STATE);          /* from the middle with no parent */
        /* eviction leaves what a running sequence shares; a head gone all the same leaves nothing to hang on */
        CHECK(x.pc.evict_lru(64) == 0 && x.pc.indexed(a[3]));
        x.pc.clear();
        CHECK(l.append(4, 8, one, &two) == RAD_E_STATE && !x.pc.indexed(a[4]));
        invariants(x);
        x.kv.free_sequence(l.id);
    }
    g_case = "early entries stay off the eviction list while their publisher runs, and join it when it ends";
    {
        Cache x(false);
        Live l(x, 0, 8);
        PrefixCache::Appended got;
        CHECK(l.append(0, 8, {}, &got) == RAD_OK);
        CHECK(x.pc.resident() == 8 && CacheMethodTestAccess::unlisted(x.pc) == 8 && x.pc.lru_order().empty());
        invariants(x);
        l.close();
        CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0 && x.pc.lru_order().size() == 8);
        CHECK(x.pc.lru_order().back() == a[0]);        /* in chain order, the head most recent */
        CHECK(x.pc.evict_lru(64) == 8 && x.pc.resident() == 0);   /* pressure after it ends reclaims them */
        invariants(x);
    }
    g_case = "a completed request's entries are copied while a long one still publishes early";
    {
        Overlap x(64, 2);
        Live l(x, 0, 8);
        PrefixCache::Appended got;
        CHECK(l.append(0, 8, {}, &got) == RAD_OK);
        x.publish(1, 2);                               /* B, done */
        const std::vector<TierJob> v = x.tick();
        CHECK(v.size() == 2 && x.pc.clean_front() == 2);   /* B copied, A's entries not in the way */
        for (const TierJob& j : v) CHECK(j.key != a[0] && j.key != a[7]);
        invariants(x);
        l.close();
        CHECK(x.tick().size() == 8);                   /* A's entries once it ended */
        invariants(x);
    }
    g_case = "early entries join the list on every end of their publisher";
    for (int path = 0; path < 4; ++path) {   /* release with no publication (cancel, failure), reset, close, preemption */
        Cache x(false);
        Live l(x, 0, 6);
        PrefixCache::Appended got;
        CHECK(l.append(0, 6, {}, &got) == RAD_OK && CacheMethodTestAccess::unlisted(x.pc) == 6);
        if (path == 0) {
            x.pc.release(l.id);
            CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0 && x.pc.lru_order().size() == 6);
            x.kv.free_sequence(l.id);
            CHECK(x.pc.evict_lru(64) == 6);
        } else if (path == 1) {
            x.pc.clear();
            CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0 && x.pc.resident() == 0);
            x.kv.free_sequence(l.id);
        } else if (path == 2) {
            l.close();
            CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0 && x.pc.lru_order().size() == 6);
        } else {
            x.pc.end_append(l.id);                  /* a preemption that publishes nothing */
            CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0 && x.pc.lru_order().size() == 6);
            x.kv.free_sequence(l.id);
            CHECK(x.pc.evict_lru(64) == 6);
        }
        invariants(x);
    }
    g_case = "removing an ancestor takes a running publisher's entries below it with it";
    {
        Cache x(false);
        x.publish(0, 4);                                /* done: listed */
        Live l(x, 0, 8);
        PrefixCache::Appended got, more;
        CHECK(l.append(0, 8, {}, &got) == RAD_OK && got.added == 4 && CacheMethodTestAccess::unlisted(x.pc) == 4);
        CHECK(x.pc.evict_lru(64) == 0);                 /* pressure leaves a head a running publisher hangs on */
        CHECK(CacheMethodTestAccess::remove(x.pc, a[3]) == 5);   /* a removal (a dead snapshot's cut) takes all below */
        CHECK(!x.pc.indexed(a[3]) && !x.pc.indexed(a[4]) && !x.pc.indexed(a[7]));
        CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0 && x.pc.resident() == 3);
        invariants(x);
        CHECK(l.append(8, 8, got, &more) == RAD_OK && more.added == 0);
        x.pc.release(l.id);
        x.kv.free_sequence(l.id);
        CHECK(x.pc.evict_lru(64) == 3 && x.pc.resident() == 0);
        invariants(x);
    }
    g_case = "a follower closing over a running publisher's head sends nothing of it to the host";
    for (int arm = 0; arm < 6; ++arm) {    /* copy-all, overlap; the publisher closes, is cancelled or preempted */
        const bool exclusive = arm & 1;
        const int how = arm / 2;
        std::unique_ptr<Cache> x;
        if (exclusive) x = std::make_unique<Overlap>(64, 16);
        else x = std::make_unique<Cache>(true);
        auto tick = [&] {
            std::vector<TierJob> v;
            if (x->pc.writeback_waiting()) x->pc.plan_writeback(64, &v);
            for (const TierJob& j : v) x->tiers.report(j, true);
            invariants(*x);
            return v;
        };
        auto of_a = [&](const std::vector<TierJob>& v) {
            int n = 0;
            for (const TierJob& j : v) n += (int)std::count(a.begin(), a.end(), j.key);
            return n;
        };
        Live l(*x, 0, 8);
        PrefixCache::Appended got;
        CHECK(l.append(0, 8, {}, &got) == RAD_OK);
        x->publish(0, 8);                            /* the follower: the same prompt, done first */
        x->publish(1, 2);                            /* and an unrelated request */
        const std::vector<TierJob> early = tick();
        CHECK(of_a(early) == 0 && early.size() == 2);
        CHECK(tick().empty());
        if (how == 0) {
            l.close();
        } else {
            if (how == 1) x->pc.release(l.id);
            else x->pc.end_append(l.id);             /* preempted before it had anything more to publish */
            x->kv.free_sequence(l.id);
        }
        CHECK(CacheMethodTestAccess::publishers(x->pc) == 0);
        const std::vector<TierJob> after = tick();
        CHECK(of_a(after) == 8 && after.size() == 8);
        CHECK(tick().empty());
    }
    g_case = "a publisher ending joins only the entries it made, not a key another has made again";
    for (int path = 0; path < 3; ++path) {           /* the first publisher is cancelled, preempted, closes */
        Cache x(true);
        x.publish(0, 3);
        Live first(x, 0, 8), second(x, 0, 8);
        PrefixCache::Appended one, two;
        CHECK(first.append(0, 8, {}, &one) == RAD_OK && one.added == 5);
        CHECK(CacheMethodTestAccess::remove(x.pc, a[3]) == 5);
        CHECK(second.append(0, 8, {}, &two) == RAD_OK && two.added == 5);
        std::vector<TierJob> v;
        x.pc.plan_writeback(64, &v);
        for (const TierJob& j : v) x.tiers.report(j, true);
        if (path == 0) x.pc.release(first.id);
        else if (path == 1) x.pc.end_append(first.id);
        else CHECK(x.pc.insert(first.id, first.tokens, {}, { x.kv.block_table(first.id, 1) }, 3 * kBlock) == RAD_OK);
        CHECK(CacheMethodTestAccess::unlisted(x.pc) == 5 && x.pc.lru_order().size() == 3);
        v.clear();
        if (x.pc.writeback_waiting()) x.pc.plan_writeback(64, &v);
        CHECK(v.empty());
        invariants(x);
        second.close();
        CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0 && x.pc.lru_order().size() == 8);
        x.kv.free_sequence(first.id);
        invariants(x);
    }
    g_case = "under pressure two publishers keep their own entries, others are reclaimed, and all is once they end";
    for (int arm = 0; arm < 2; ++arm) {              /* copy-all, overlap: both with a host tier too small */
        std::unique_ptr<Cache> x;
        if (arm == 1) x = std::make_unique<Overlap>(4, 8);
        else x = std::make_unique<Cache>(true, 4);
        auto tick = [&] {
            std::vector<TierJob> v;
            if (x->pc.writeback_waiting()) x->pc.plan_writeback(64, &v);
            for (const TierJob& j : v) x->tiers.report(j, true);
            invariants(*x);
        };
        Live first(*x, 0, 12), second(*x, 1, 12);
        PrefixCache::Appended one, two;
        for (int64_t at = 0; at < 12; at += 4) {
            PrefixCache::Appended got;
            CHECK(first.append(at, at + 4, one, &got) == RAD_OK);
            one = got;
            CHECK(second.append(at, at + 4, two, &got) == RAD_OK);
            two = got;
            x->publish(10 + (int)at, 6);             /* short requests arrive and end beside them */
            tick();
            x->pc.set_demand(4, false);              /* a request waits for room: the bounded flush's plan */
            tick();
            x->pc.set_demand(0, false);
            (void)x->pc.trim(4);
            (void)x->pc.evict_lru(4);
            invariants(*x);
        }
        CHECK(CacheMethodTestAccess::unlisted(x->pc) == 24);
        for (int round = 0; round < 16 && x->pc.evict_lru(64) > 0; ++round) tick();
        CHECK(x->pc.resident() == 24);               /* only theirs are left, and none of them was taken */
        x->pc.end_append(first.id);                  /* preempted */
        x->kv.free_sequence(first.id);
        x->pc.release(second.id);                    /* cancelled */
        x->kv.free_sequence(second.id);
        CHECK(CacheMethodTestAccess::unlisted(x->pc) == 0);
        for (int round = 0; round < 16 && x->pc.resident() > 0; ++round) {
            tick();
            (void)x->pc.trim(64);
            (void)x->pc.evict_lru(64);
            (void)x->pc.settle();
        }
        CHECK(x->pc.resident() == 0);
        invariants(*x);
    }
    g_case = "an early append that runs out of memory keeps no block it cannot give back";
    {
        long failed = 0;
        const int failures_before = g_failed;
        for (long n = 0; n < 200; ++n) {
            Cache x(true);
            const int64_t free0 = x.kv.free_blocks(1);
            Live l(x, 0, 6);
            PrefixCache::Appended got;
            bool threw = false;
            g_fail_after = n;
            try {
                (void)l.append(0, 6, {}, &got);
            } catch (const std::bad_alloc&) {
                threw = true;
            }
            g_fail_after = -1;
            if (!threw) break;
            ++failed;
            invariants(x);
            x.pc.release(l.id);                        /* the publisher ends: what was made joins as usual */
            x.kv.free_sequence(l.id);
            CHECK(CacheMethodTestAccess::unlisted(x.pc) == 0);
            x.pc.clear();
            CHECK(x.pc.size() == 0 && x.kv.free_blocks(1) == free0);
            if (g_failed != failures_before) break;
        }
        CHECK(failed > 0);
    }
    g_case = "running out of memory as a publisher ends stops the process: no end returns with its entries half joined";
    for (int arm = 0; arm < 6; ++arm) {    /* copy-all, overlap; the publisher is cancelled, preempted or closes */
        const bool exclusive = arm & 1;
        const int how = arm / 2;
        long stopped = 0, finished = 0;
        for (long n = 0; n < 300 && !finished; ++n) {
            std::unique_ptr<Cache> x;
            if (exclusive) x = std::make_unique<Overlap>(64, 16);
            else x = std::make_unique<Cache>(true);
            Live first(*x, 0, 8), second(*x, 1, 6);
            PrefixCache::Appended one, two;
            CHECK(first.append(0, 8, {}, &one) == RAD_OK && second.append(0, 6, {}, &two) == RAD_OK);
            x->publish(0, 8);                        /* a follower of the first, done before it */
            const std::vector<int32_t> table = x->kv.block_table(first.id, 1);
            const std::vector<std::vector<int32_t>> tables = { table };
            std::fflush(stdout);
            std::fflush(stderr);
            const pid_t child = fork();
            CHECK(child >= 0);
            if (child < 0) break;
            if (child == 0) {                        /* 0 not reached, 1 an exception came out, 2 returned regardless */
                std::signal(SIGABRT, SIG_DFL);
                const rlimit none{ 0, 0 };
                (void)setrlimit(RLIMIT_CORE, &none);
                int code = 0;
                g_fail_after = n;
                try {
                    if (how == 0) x->pc.release(first.id);
                    else if (how == 1) x->pc.end_append(first.id);
                    else (void)x->pc.insert(first.id, first.tokens, {}, tables, 8 * kBlock);
                    if (g_fail_after < 0) code = 2;
                } catch (const std::bad_alloc&) {
                    /* from outside the join: only before it began, or after it was whole */
                    const bool whole = CacheMethodTestAccess::unlisted(x->pc) == 6 &&
                                       CacheMethodTestAccess::publishers(x->pc) == 1;
                    const bool untouched = CacheMethodTestAccess::unlisted(x->pc) == 14;
                    code = whole || untouched ? 1 : 3;
                }
                _exit(code);
            }
            int status = 0;
            CHECK(waitpid(child, &status, 0) == child);
            if (WIFSIGNALED(status)) {
                CHECK(WTERMSIG(status) == SIGABRT);
                ++stopped;
            } else {
                CHECK(WIFEXITED(status) && (WEXITSTATUS(status) == 0 || WEXITSTATUS(status) == 1));
                finished = WIFEXITED(status) && WEXITSTATUS(status) == 0;
            }
        }
        CHECK(finished == 1 && (stopped > 0 || how == 2));   /* a publishing close may have made its room already */
    }
    g_case = "a block refused part way through an entry gives back exactly what the entry had taken";
    {
        std::vector<KVGroupInfo> mixed = groups();
        KVGroupInfo half = mixed[1];
        half.name = "half";
        half.block_size = kBlock / 2;
        half.layers = { 2, 3 };
        mixed.push_back(half);
        for (int bad = 0; bad < 2; ++bad) {          /* the third entry's first or second half block is refused */
            Cache x(false, 64, mixed);
            const int64_t whole0 = x.kv.free_blocks(1), half0 = x.kv.free_blocks(2);
            const std::vector<int32_t> tokens = Cache::prompt(0, 4);
            const uint64_t id = x.next_id++;
            CHECK(x.kv.add_sequence(id) == RAD_OK && x.kv.ensure(id, (int64_t)tokens.size()) == RAD_OK);
            const std::vector<int32_t> full = x.kv.block_table(id, 1);
            std::vector<int32_t> halves = x.kv.block_table(id, 2);
            CHECK(full.size() >= 4 && halves.size() >= 8);
            halves[(size_t)(4 + bad)] = -1;
            PrefixCache::Appended got;
            CHECK(x.pc.append_prompt(id, tokens.data(), (int64_t)tokens.size(), {}, { &full, &halves }, 0,
                                     4 * kBlock, BlockHash{}, 0, &got) == RAD_OK);
            CHECK(got.added == 2 && got.indexed == 2 * kBlock && x.pc.size() == 2);
            x.pc.release(id);
            x.kv.free_sequence(id);
            CHECK(CacheMethodTestAccess::publishers(x.pc) == 0);
            x.pc.clear();
            CHECK(x.kv.free_blocks(1) == whole0 && x.kv.free_blocks(2) == half0);
        }
    }
    g_case = "through the engine's binding an early chain is adopted under its own identity only";
    for (int kind = 0; kind < 3; ++kind) {           /* a LoRA load, a control vector, a picture */
        Cache x(false);
        Live l(x, 0, 6);
        PCBinding<PrefixCache> bound(&x.pc);
        auto request = [&](uint64_t id, uint64_t identity) {
            Request r;
            r.id = id;
            r.prompt = l.tokens;
            if (identity == 0) return r;
            if (kind == 0) r.lora_uid = identity;
            if (kind == 1) { r.cvec_salt = identity; r.sp.use_control_vector = true; }
            if (kind == 2) {
                auto pictures = std::make_shared<mm::PromptMedia>();
                pictures->items.resize(1);
                auto item = std::make_shared<mm::Item>();
                item->key_hi = identity;
                item->key_lo = 7;
                pictures->items[0].item = item;
                mm::RopeLayout::Run run;
                run.n = kBlock;
                pictures->rope.runs.push_back(run);
                r.media = pictures;
            }
            return r;
        };
        IPrefixCache::Appended got;
        CHECK(bound.append_prompt(request(l.id, 11), { &x.kv.block_table(l.id, 1) }, 0, 4 * kBlock, {}, 0, &got) ==
                  RAD_OK && got.added == 4);
        std::vector<std::vector<int32_t>> blocks;
        CHECK(bound.lookup(request(901, 11), &blocks, nullptr).n_attn_tokens == 4 * kBlock);
        CHECK(bound.lookup(request(902, 12), &blocks, nullptr).n_attn_tokens == 0);
        CHECK(bound.lookup(request(903, 0), &blocks, nullptr).n_attn_tokens == 0);
        l.close();
    }
    g_case = "after a preemption a request's earlier early entries no longer count as early";
    {
        Cache x(false);
        Live l(x, 0, 8);
        PrefixCache::Appended one, two;
        CHECK(l.append(0, 4, {}, &one) == RAD_OK);
        /* preempted: it publishes what it has (insert), and runs again under the same id */
        CHECK(x.pc.insert(l.id, l.tokens, {}, { x.kv.block_table(l.id, 1) }, 4 * kBlock) == RAD_OK);
        CHECK(l.append(4, 8, one, &two) == RAD_OK && two.added == 4);
        x.pc.note_adopted(Cache::prompt(0, 10), {}, 0, 8 * kBlock);
        CHECK(x.pc.stats().early_admissions == 1 && x.pc.stats().early_adopted_tokens == 4 * kBlock);
        l.close();
        invariants(x);
    }
    g_case = "an early chain is found only under the identity it was published with";
    {
        Cache x(false);
        Live l(x, 0, 6);
        MMContentKey lora;
        lora.tok_begin = 0;
        lora.tok_end = INT32_MAX;
        lora.hash = 0x4c6f5241ull;
        PrefixCache::Appended got;
        CHECK(l.append(0, 4, {}, &got, { lora }) == RAD_OK && got.added == 4);
        const std::vector<int32_t> longer = Cache::prompt(0, 6);
        CHECK(x.pc.lookup(longer, {}).n_attn_tokens == 0);
        CHECK(x.pc.lookup(longer, { lora }).n_attn_tokens == 4 * kBlock);
        l.close();
    }
    g_case = "an early append refuses positions that are not whole entries of the prompt";
    {
        Cache x(false);
        Live l(x, 0, 4);
        PrefixCache::Appended got;
        CHECK(x.pc.append_prompt(l.id, l.tokens.data(), (int64_t)l.tokens.size(), {}, { &x.kv.block_table(l.id, 1) },
                                 kBlock / 2, 4 * kBlock, {}, 0, &got) == RAD_E_INVAL);
        CHECK(l.append(0, 5, {}, &got) == RAD_E_INVAL);         /* past the prompt */
        CHECK(x.pc.resident() == 0);
    }
}

// A missing last checkpoint makes the whole row unreachable. A single held
// entry must keep exactly its path to the root, even on a sibling branch.
static void sweep_long_tail() {
    {
        g_case = "a sibling pinned after the scan keeps its path when the sweep resumes";
        Cache x(true);
        const auto a = Cache::prompt(0, 4);
        auto b = a;
        ++b.back();
        x.publish_tokens(a);
        x.publish_tokens(b);
        const auto left = Cache::chain(a), right = Cache::chain(b);
        CHECK(CacheMethodTestAccess::interrupt(x.pc, left.front()));
        CacheMethodTestAccess::pin(x.pc, right.back());
        CacheMethodTestAccess::finish(x.pc);
        for (const auto& key : right) CHECK(x.pc.indexed(key));
        CHECK(!x.pc.indexed(left.back()));
        CacheMethodTestAccess::unpin(x.pc, right.back());
        invariants(x);
    }
    using Access = CacheMethodTestAccess;
    for (int held : {0, 20000, 40000, -1}) {
        g_case = "sweep a long tail with no checkpoint";
        Cache x(true, 64, groups(), 128);
        const auto keys = Cache::keys(0, 40000);
        x.publish(0, 40000);
        x.tiers.note_session(1, keys, 40000 * kBlock, rad_mono_ns());
        BlockHash pin;
        if (held < 0) {
            auto branch = Cache::prompt(0, 4);
            branch.back()++;
            x.publish_tokens(branch);
            pin = Cache::chain(branch).back();
        } else if (held) pin = keys[held - 1];
        if (held) Access::pin(x.pc, pin);
        bc_descendant_visits = 0;
        const int keep = held < 0 ? 3 : held;
        CHECK(Access::sweep(x.pc, keys.front()) == 40000 - keep);
        CHECK(bc_descendant_visits <= 4 * keys.size());
        if (!held) CHECK(bc_descendant_visits >= keys.size() - 1);
        CHECK(x.pc.size() == keep + (held < 0));
        for (int i = 0; i < 40000; ++i) CHECK(x.pc.indexed(keys[i]) == (i < keep));
        if (held) {
            CHECK(x.pc.indexed(pin));
            Access::unpin(x.pc, pin);
            Access::sweep(x.pc, keys.front());
            CHECK(x.pc.size() == 0);
        }
    }
}

int main() {
    kvc::Window window;
    {
        g_case = "direct tier callers keep eager writeback, serving selects overlap";
        IdleTiers::Config c;
        CHECK(c.method == "copy-all");
        c.method = window.method("");
        const auto serving = kvc::make_cache_method(c.method);
        CHECK(serving && serving->name() == "overlap");
    }
    for (const char* bad : {"", "-1", "0", "1.5", "1.x reserve", "NaN", "1e3", "1% ram", "10MiB junk",
                            "99999999999999999999", "1.00000000000000000000x reserve"})
        CHECK(!window.parse(bad));
    CHECK(window.parse("reserve") && window.entries(5, 40, 110, 1024) == 5);
    CHECK(window.parse("responsive") && window.entries(5, 40, 110, 1024) == 10);
    CHECK(window.parse("1.5x reserve") && window.entries(5, 40, 110, 1024) == 8);
    CHECK(window.parse("10% kv") && window.entries(5, 40, 110, 1024) == 11);
    CHECK(window.entries(5, 40, 111, 1024) == 12);
    CHECK(window.entries(5, 40, 10, 1024) == 5);
    CHECK(window.entries(5, 3, 110, 1024) == 3);
    CHECK(window.entries(5, 0, 110, 1024) == 0);
    CHECK(window.parse("1.5 MiB") && window.entries(0, 40, 110, 1048576) == 2);
    CHECK(window.parse("2048") && window.entries(5, 40, 110, 1024) == 40);
    CHECK(window.parse("all") && window.method("overlap") == "copy-all");
    IdleTiers tier;
    tier.note_reclaim_wait(101);
    tier.note_reclaim_wait(202);
    CHECK(tier.window_stats().waits == 2 && tier.window_stats().wait_ns == 303);
    sweep_long_tail();
    writeback_decisions();
    victims();
    reclaim_decisions();
    closure();
    review_fixes();
    overlap_method();
    save_drain();
    conversation_larger_than_its_room();
#ifdef BC_KV_RANKED_CUTS
    conversation_method();
    shared_block_owners();
#endif
    early_publish();
    std::printf("%d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}

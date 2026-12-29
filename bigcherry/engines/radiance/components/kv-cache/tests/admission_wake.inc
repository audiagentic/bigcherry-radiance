#include "mem/pools.h"
#include "mem/kv.h"
#include "mem/prefix.h"
#include "mem/kvtier.h"

enum class WakeCase { Finish, Drop, Prefill };

static void admission_wake_case(WakeCase scenario) {
    Pools pools;
    KVManager kv;
    PrefixCache cache;
    KVBinding<KVManager> k(&kv);
    PCBinding<PrefixCache> pc(&cache);
    struct Stream { RadStream handle{}; ~Stream() { if (handle) rad_stream_destroy(handle); } } stream;
    REQUIRE_EQ(rad_stream_create(&stream.handle, 0), RAD_OK);
    Fixture f(32, 64, scenario == WakeCase::Prefill ? 128 : 512, 4096, false, false);
    // The host stream copies from the scheduler's staging ring on its own thread: drain it before `f` frees the ring,
    // as Engine::~Engine drains its streams before it tears the scheduler down.
    struct Drain { RadStream handle; ~Drain() { (void)rad_stream_sync(handle); } } drain{stream.handle};
    f.cfg.vram_weights_mib = f.cfg.vram_kv_mib = f.cfg.gpu_headroom_mib = 1;
    if (scenario == WakeCase::Prefill) f.cfg.vram_kv_mib = 8;
    f.cfg.host_pool_mib = 0;
    f.cfg.checkpoint_slots = 0;
    f.prog.kv_groups.insert(f.prog.kv_groups.begin(), KVGroupInfo{});
    auto& g = f.prog.kv_groups[1];
    g.decl.dtype = RAD_BF16;
    g.decl.n_head_kv = 2;
    g.decl.head_dim = 128;
    g.layers = {0, 1};
    REQUIRE_EQ(pools.configure(f.cfg, 0, &rad_malloc_allocator(), &rad_malloc_allocator()), RAD_OK);
    REQUIRE_EQ(kv.configure(f.prog.kv_groups, f.cfg, pools.kv()), RAD_OK);
    REQUIRE_EQ(cache.configure(f.cfg, &kv, f.cfg.checkpoint_interval), RAD_OK);
    REQUIRE_EQ(f.sch.init(f.prog, f.cfg, &k, &pc, {{0, stream.handle, &f.prog}}), RAD_OK);
    if (scenario == WakeCase::Prefill) {
        const auto runner = f.submit(1024, 64);
        f.step_commit();
        int tries = 0;
        pc.restore_fn = [&](const Request&, bool whole) {
            CHECK(whole);
            ++tries;
            return RestoreResult::Declined;
        };
        const auto waiter = f.submit(304, 4);
        for (int i = 0; i < 4; ++i) {
            const auto before = f.sch.find(runner)->n_computed;
            f.step_commit();
            CHECK(f.sch.find(runner)->n_computed > before);
            CHECK(f.sch.find(waiter)->state == ReqState::Waiting);
            CHECK_EQ(tries, 1);
        }
        return;
    }
    if (scenario == WakeCase::Drop) {
        // A finished, unrelated prompt leaves blocks that a restore can reclaim.
        auto warm = f.request(96, 1);
        warm->prompt.front() = 99;
        f.add(std::move(warm));
        f.step_commit();
        f.submit(48, 64);
        f.step_commit();
        REQUIRE(kv.cache_only_blocks(1) > 0);
        int tries = 0;
        pc.restore_fn = [&](const Request&, bool whole) {
            CHECK(whole);
            if (++tries == 1) {
                const auto free = kv.free_blocks(1);
                const auto only = kv.cache_only_blocks(1);
                CHECK(cache.evict_lru(1) == 1);
                CHECK(kv.free_blocks(1) == free + 1);
                CHECK(kv.cache_only_blocks(1) == only - 1);
            }
            return RestoreResult::Declined;
        };
        f.submit(304, 4);
        for (int want : {1, 2, 2}) {
            f.step_commit();
            CHECK_EQ(tries, want);
        }
        return;
    }
    const auto a = f.submit(222, 3);
    const auto b = f.submit(48, 64);
    f.step_commit();
    int attempts = 0;
    pc.restore_fn = [&](const Request&, bool whole) {
        CHECK(whole);
        ++attempts;
        return attempts == 1 ? RestoreResult::Declined : RestoreResult::Whole;
    };
    const auto w = f.submit(304, 4);
    REQUIRE(f.sch.step() != nullptr);
    REQUIRE_EQ(attempts, 1);
    f.commit_plain();
    REQUIRE(f.sch.step() != nullptr);
    CHECK_EQ(attempts, 1);  // neither free blocks nor reclaimable room grew
    const auto before = kv.free_blocks(1);
    f.commit_plain();
    REQUIRE(f.sch.find(a)->state == ReqState::Finished);
    REQUIRE(f.sch.find(b)->state == ReqState::Running);
    REQUIRE(f.sch.find(w)->state == ReqState::Waiting);
    REQUIRE(f.sch.step() != nullptr);
    CHECK(kv.free_blocks(1) <= before);
    CHECK(kv.cache_only_blocks(1) > 0);
    CHECK_EQ(attempts, 2);
    f.commit_plain();
}

TEST(a_returning_waiter_retries_when_a_runner_leaves_cache_blocks) {
    admission_wake_case(WakeCase::Finish);
}

TEST(a_declined_restore_that_frees_blocks_retries_once) {
    admission_wake_case(WakeCase::Drop);
}

TEST(a_prefilling_neighbour_does_not_retry_the_waiter) {
    admission_wake_case(WakeCase::Prefill);
}

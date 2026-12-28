/* A cached entry counts as reused once for each request that adopts it: not for a hit the admission gives up, and
 * not for what the request itself published before a preemption and adopts again on its recompute. */
TEST(an_adopted_hit_is_counted_once_and_only_when_adopted) {
    for (const bool fails : { false, true }) {
        Fixture f;
        f.build(4096, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
        CHECK_OK(f.start());
        f.kv.fail_adopt = fails;
        f.pc.seed(672);
        const uint64_t a = f.submit(1100, 1);
        REQUIRE(f.sch.step() != nullptr);
        CHECK_EQ(f.sch.find(a)->n_cached, fails ? 0 : 672);
        f.commit_plain();
        for (int i = 0; i < 8 && f.sch.step(); ++i) f.commit_plain();
        CHECK_EQ(f.pc.adopted.size(), (size_t)(fails ? 0 : 1));
        if (!fails && !f.pc.adopted.empty()) {
            CHECK(f.pc.adopted[0].seq == a && f.pc.adopted[0].from == 0 && f.pc.adopted[0].upto == 672);
        }
    }
}

TEST(a_recompute_does_not_count_what_it_published_itself) {
    Fixture f;
    /* Full attention: a hit needs no snapshot. 26 x 16 = 416 tokens. */
    f.build(26, 64, 512, 4096, /*windowed=*/false, /*linear=*/false);
    f.cfg.preempt_wait_ms = 60000;
    CHECK_OK(f.start());
    uint64_t a = f.submit(287, 64, /*priority=*/5);
    uint64_t b = f.submit(128, 64, /*priority=*/0);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    CHECK(f.sch.step() != nullptr);
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Preempted);
    f.commit_plain();
    /* B published at its preemption, as far as it had computed. */
    int64_t had = 0;
    for (const auto& p : f.pc.published)
        if (p.seq == b) { CHECK_EQ(p.counted, (int64_t)0); had = p.n_tokens; }
    REQUIRE(had > 0);
    CHECK_EQ((int64_t)f.sch.find(b)->cache_counted, had);
    /* Its recompute adopts what it published: the cache is asked to count none of it. */
    /* As the real cache reports it: whole blocks, short of the prompt's last token. */
    const int64_t hit = (had - 1) / 16 * 16;
    for (int64_t i = 0; i < hit / 16; ++i) {     /* the cache's own blocks, beside the sequences' */
        f.kv.freelist[0].push_back((int32_t)f.kv.total[0]);
        f.kv.total[0] += 1;
        f.kv.refcnt[0].push_back(0);
    }
    f.pc.seed((int32_t)hit);
    f.pc.adopted.clear();
    for (int i = 0; i < 120 && f.sch.find(b)->state != ReqState::Running; ++i) {
        REQUIRE(f.sch.step() != nullptr);
        f.commit_plain();
    }
    REQUIRE_EQ((int)f.sch.find(b)->state, (int)ReqState::Running);
    CHECK_EQ((int64_t)f.sch.find(b)->n_cached, hit);
    (void)a;
    for (const auto& c : f.pc.adopted) CHECK(c.seq != b);
    for (int i = 0; i < 120 && f.sch.step(); ++i) f.commit_plain();
    /* and its later publication says how far it had already been counted. */
    CHECK(!f.pc.published.empty());
    int64_t last = -1;
    for (const auto& p : f.pc.published)
        if (p.seq == b) last = p.counted;
    CHECK(last >= had);
}

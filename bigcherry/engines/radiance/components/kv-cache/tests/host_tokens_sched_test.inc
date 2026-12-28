/* BC_RSC26_HOST_TOKENS_TEST: of the tokens an admission reuses, those a restore brought back from the host are
 * counted once, clamped to what was reused, per request and in total. A later request that finds the same
 * blocks resident adds nothing. */
TEST(host_restored_tokens_are_the_reused_part_of_a_restore) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.pc.seed(256);
    f.pc.lin = 256;
    f.pc.src = 3;
    /* overlapping ranges merge (64..140); 240..400 adds the 16 up to the 256 reused */
    f.pc.runs_next = { { 96, 140 }, { 240, 400 }, { 64, 128 } };

    uint64_t a = f.submit(1000, 8);
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.find(a)->n_cached, 256);
    CHECK_EQ(f.sch.metrics().prefix_host_restored_tokens, 92);
    std::vector<Scheduler::ReqStat> live(8);
    const int n = f.sch.requests(live.data(), 8);
    bool seen = false;
    for (int i = 0; i < n; ++i)
        if (live[(size_t)i].id == a) {
            seen = true;
            CHECK_EQ(live[(size_t)i].cached_host_tokens, 92);
            CHECK(live[(size_t)i].cached_host_tokens <= live[(size_t)i].cached_tokens);
        }
    CHECK(seen);
    f.commit_plain();

    uint64_t b = f.submit(1000, 8);                 /* the same prefix, now resident: nothing from the host */
    CHECK(f.sch.step() != nullptr);
    CHECK_EQ(f.sch.metrics().prefix_host_restored_tokens, 92);
    (void)b;
}

/* A refused attempt counts nothing: the ranges its restore reported stay with the request until an admission. */
TEST(host_restored_tokens_are_not_counted_for_a_refused_attempt) {
    Fixture f;
    f.build(/*blocks=*/12, /*states=*/64);
    CHECK_OK(f.start());
    uint64_t a = f.submit(150, 8);                  /* ten blocks of twelve */
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    f.pc.runs_next = { { 0, 32 } };
    uint64_t b = f.submit(150, 8);                  /* no room beside a: refused */
    (void)f.sch.step();
    CHECK_EQ(f.sch.find(b)->n_computed, 0);
    CHECK(f.pc.runs_next.empty());                  /* taken by the refused attempt */
    CHECK_EQ(f.sch.metrics().prefix_host_restored_tokens, 0);
    (void)a;
}

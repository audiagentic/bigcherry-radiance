/* BC_RSC26_RESTORE_CAP: a host restore promotes only blocks a hit can use. On a hybrid model that is the blocks
 * before the deepest surviving snapshot; with none surviving nothing is promoted (the copy stays on the host). */
static std::vector<int32_t> cap_prompt() { return tok_run(7700, 336); }   /* 21 published entries, 20 restorable */

TEST(a_hybrid_restore_with_no_surviving_snapshot_promotes_nothing) {
    TierFixture x(/*with_linear=*/true, /*ckpt_slots=*/32);
    const auto prompt = cap_prompt();
    publish_hybrid(x, 1, prompt, {});
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 21u);
    CHECK_EQ(x.f.pc.drop_clean(), 21);
    REQUIRE_EQ(x.f.pc.restorable_from(prompt, {}).size(), 20u);   /* the chain is on the host */
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    const int64_t promoted = x.t.stats().promoted;
    CHECK_EQ(b.restore_plan(turn(3, prompt, {}), 0).size(), 0u);
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 0);
    CHECK_EQ(x.t.stats().promoted, promoted);
    CHECK_EQ(x.f.pc.restorable_from(prompt, {}).size(), 20u);     /* the host copy is kept */
    CHECK_EQ(x.f.pc.lookup(prompt, {}).n_attn_tokens, 0);
}

TEST(a_hybrid_restore_stops_before_the_deepest_surviving_snapshot) {
    TierFixture x(/*with_linear=*/true, /*ckpt_slots=*/32);
    const auto prompt = cap_prompt();
    publish_hybrid(x, 1, prompt, {128});
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 21u);
    CHECK_EQ(x.f.pc.drop_clean(), 21);
    REQUIRE_EQ(x.f.pc.restorable_from(prompt, {}).size(), 20u);
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    std::vector<int64_t> at;
    const auto plan = b.restore_plan(turn(3, prompt, {}), 0, false, nullptr, &at);
    CHECK_EQ(plan.size(), 8u);                                    /* entries 0..7, the 128 tokens the snapshot covers */
    CHECK_EQ(at.size(), 8u);
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 8);
    const CacheHit hit = x.f.pc.lookup(prompt, {});
    CHECK_EQ(hit.n_linear_tokens, 128);
    CHECK_EQ(x.f.pc.restorable_from(prompt, {}).size(), 12u);     /* the rest stays on the host */
}

TEST(a_hybrid_restore_with_its_tip_snapshot_still_restores_the_whole_chain) {
    TierFixture x(/*with_linear=*/true, /*ckpt_slots=*/32);
    const auto prompt = cap_prompt();
    publish_hybrid(x, 1, prompt, {128, 320});
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 21u);
    CHECK_EQ(x.f.pc.drop_clean(), 21);
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 20);
    CHECK_EQ(x.f.pc.lookup(prompt, {}).n_linear_tokens, 320);
}

TEST(a_pure_attention_restore_is_not_capped) {
    TierFixture x;
    CHECK_OK(x.build());
    const auto prompt = cap_prompt();
    publish(x.f, 1, prompt, 320);
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 20u);
    CHECK_EQ(x.f.pc.drop_clean(), 20);
    PCBinding<PrefixCache> b(&x.f.pc);
    b.flush_fn = [&]() { return !copy_now(x.t).empty(); };
    CHECK_EQ(engine_restore(x, b, turn(3, prompt, {})), 20);
}

/* Prefix closure (RSC30): a snapshot a pass is reading or writing outlives the entry it sits on. Removing the entry
 * takes it out of lookup's reach at once; its slot goes back when the step ends, or after the save lands. */
TEST(a_snapshot_in_use_outlives_its_removed_prefix_until_the_step_ends) {
    for (const bool handed_out : { true, false }) {
        TierFixture x;
        CHECK_OK(x.build(/*with_linear=*/true, /*ckpt_slots=*/8));
        x.f.pc.set_policy(std::make_unique<KeepAll>());
        const auto a = tok_run(36000, 336);
        publish_hybrid(x, 1, a, { 128 });
        x.f.kv.free_sequence(1);
        const std::vector<BlockHash> hs = chain_of(a);
        const int64_t free0 = x.f.kv.free_checkpoint_slots();
        int32_t slot = -1;
        if (handed_out) {
            ckpt_at(x.f, 1, hs, 256);
            x.f.pc.begin_step();
            CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 256);   /* handed to this step's pass */
        } else {
            CHECK_OK(x.f.pc.reserve_checkpoint(1, 256, hs[256 / 16 - 1], &slot));   /* its save is pending */
        }
        SessionRelease out;
        CHECK_OK(x.f.pc.release_session(std::string(), 1, /*keep_tokens=*/144, &out));
        CHECK_EQ(out.snapshots, 0ll);                  /* the one at 256 is in use */
        CHECK(!x.f.pc.indexed(hs[15]));
        CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 128);   /* out of reach already */
        if (!handed_out) x.f.pc.commit_checkpoint(hs[15]);     /* the save lands after the removal */
        CHECK_EQ(x.f.kv.free_checkpoint_slots(), free0 - 1);
        x.f.pc.begin_step();
        CHECK(x.f.pc.checkpoints(1) == (std::vector<int64_t>{ 128 }));
        CHECK_EQ(x.f.kv.free_checkpoint_slots(), free0);
        CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 128);
    }
}

/* A snapshot in use when its prefix goes is dead: publishing the same key again before the step ends does not bring
 * it back, nor does its save landing after. clear() treats one in use the same way. */
TEST(a_dead_snapshot_stays_dead_when_its_key_is_published_again) {
    for (int how = 0; how < 3; ++how) {   /* 0 handed out, 1 save pending, 2 handed out and the cache cleared */
        TierFixture x;
        CHECK_OK(x.build(/*with_linear=*/true, /*ckpt_slots=*/8));
        x.f.pc.set_policy(std::make_unique<KeepAll>());
        const auto a = tok_run(37000, 336);
        publish_hybrid(x, 1, a, { 128 });
        x.f.kv.free_sequence(1);
        const std::vector<BlockHash> hs = chain_of(a);
        const int64_t free0 = x.f.kv.free_checkpoint_slots();
        int32_t slot = -1;
        if (how == 1) {
            CHECK_OK(x.f.pc.reserve_checkpoint(1, 256, hs[256 / 16 - 1], &slot));
        } else {
            ckpt_at(x.f, 1, hs, 256);
            x.f.pc.begin_step();
            CHECK_EQ(x.f.pc.lookup(a, {}).n_linear_tokens, 256);
        }
        if (how == 2) {
            x.f.pc.clear();
        } else {
            SessionRelease out;
            CHECK_OK(x.f.pc.release_session(std::string(), 1, /*keep_tokens=*/144, &out));
        }
        CHECK(!x.f.pc.indexed(hs[15]));
        publish(x.f, 2, a, 320);                       /* the same chain again, recomputed */
        x.f.kv.free_sequence(2);
        CHECK(x.f.pc.indexed(hs[15]));
        if (how == 1) x.f.pc.commit_checkpoint(hs[15]);   /* the old save lands after */
        CHECK(x.f.pc.lookup(a, {}).n_linear_tokens < 256);   /* not the dead state */
        int32_t again = -1;
        CHECK_EQ(x.f.pc.reserve_checkpoint(2, 256, hs[15], &again), RAD_E_FULL);   /* nor its slot, this step */
        x.f.pc.begin_step();
        CHECK_EQ(x.f.kv.free_checkpoint_slots(), free0 + (how == 2 ? 1 : 0));
        CHECK(x.f.pc.lookup(a, {}).n_linear_tokens < 256);
    }
}

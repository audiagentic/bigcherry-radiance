/* --prefix-cache-early-publish on a model with recurrent state: a running prefill's entries are
 * indexed only up to a committed snapshot, so what a follower finds always resumes there. */
TEST(early_publish_indexes_a_running_prefill_only_up_to_a_committed_snapshot) {
    Fixture f;
    CHECK_OK(f.build(/*with_linear=*/true, /*ckpt_slots=*/4));
    const auto prompt = tok_run(9000, 320);     /* 20 blocks, still prefilling */
    const std::vector<BlockHash> hs = chain_of(prompt);
    CHECK_OK(f.kv.add_sequence(1));
    CHECK_OK(f.kv.ensure(1, (int64_t)prompt.size()));
    std::vector<const std::vector<int32_t>*> bt;
    for (int32_t g : f.pc.cached_groups()) bt.push_back(&f.kv.block_table(1, g));
    PrefixCache::Appended got;
    /* computed to 128 with no snapshot there: nothing is indexed */
    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),
             RAD_E_NOTFOUND);
    CHECK_EQ(f.pc.size(), 0ll);
    /* reserved is not saved: still nothing */
    int32_t slot = -1;
    CHECK_OK(f.pc.reserve_checkpoint(1, 128, hs[128 / 16 - 1], &slot));
    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),
             RAD_E_NOTFOUND);
    f.pc.commit_checkpoint(hs[128 / 16 - 1]);
    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got));
    CHECK_EQ(got.indexed, 128ll);
    CHECK_EQ(got.added, 8ll);
    /* a follower with the same head resumes at the snapshot, before the publisher ends */
    auto longer = prompt;
    longer.push_back(1);
    const CacheHit h = f.pc.lookup(longer, {});
    CHECK_EQ(h.n_attn_tokens, 128);
    CHECK_EQ(h.n_linear_tokens, 128);
    CHECK_EQ(h.checkpoint_slot, slot);
    /* the next snapshot at 192 extends it from where it ended, only once committed */
    PrefixCache::Appended more;
    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,
                                got.tail_gen, &more), RAD_E_NOTFOUND);
    ckpt_at(f, 1, hs, 192);
    CHECK_OK(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 128, 192, got.tail,
                                got.tail_gen, &more));
    CHECK_EQ(more.indexed, 192ll);
    CHECK_EQ(more.added, 4ll);
    CHECK_EQ(f.pc.stats().early_published, 12ll);
    /* A mid-step reset leaves the handed checkpoint pinned, but it cannot be published again. */
    f.pc.clear();
    CHECK(f.kv.checkpoint_held(slot));
    CHECK_EQ(f.pc.append_prompt(1, prompt.data(), (int64_t)prompt.size(), {}, bt, 0, 128, {}, 0, &got),
             RAD_E_NOTFOUND);
    CHECK_EQ(f.pc.size(), 0ll);
    f.pc.begin_step();
    CHECK(!f.kv.checkpoint_held(slot));
    f.kv.free_sequence(1);
}

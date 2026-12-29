/* The tiers give up a host-only entry and tell the cache, which removes it at settle(): until then nothing
 * past it is served, and afterwards its subtree and the host slots are gone. */
TEST(a_dropped_host_entry_serves_nothing_past_it_and_settle_frees_its_subtree) {
    TierFixture x;
    CHECK_OK(x.build());
    const auto a = tok_run(38700, 336);
    publish(x.f, 1, a, 320);                           /* twenty 16-token blocks */
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 20u);
    CHECK_EQ(x.f.pc.drop_clean(), 20);
    CHECK_EQ(x.t.arena().used_slots(), 20);
    CHECK_EQ((int64_t)x.f.pc.restorable_from(a, {}).size(), 20ll);

    const BlockHash gone = chain_of(a)[7];
    x.t.forget(gone);
    x.f.pc.drop_offdevice(gone);

    /* Before settle(): still indexed. A restore still lists what lies past the dropped entry, and even with all
     * of it brought back the hit stops at the gap. */
    CHECK_EQ(x.f.pc.size(), 20ll);
    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 0);
    const std::vector<BlockHash> listed = x.f.pc.restorable_from(a, {});
    CHECK_EQ((int64_t)listed.size(), 19ll);
    for (const BlockHash& k : listed) {
        TierJob j;
        REQUIRE(x.t.plan_promote(k, &j));
        int32_t b = -1;
        CHECK_OK(x.f.kv.reserve_block(G_FULL, &b));
        j.started = true;
        j.blocks = { b };
        x.t.report(j, true, rad_mono_ns());
        CHECK_OK(x.f.pc.rebind(k, j.blocks));
    }
    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 7 * 16);
    const int64_t spare = x.f.kv.spare_tokens();

    CHECK_EQ(x.f.pc.settle(), 13);
    CHECK_EQ(x.f.pc.size(), 7ll);
    CHECK(x.f.kv.spare_tokens() > spare);              /* the restored blocks past the gap went back */
    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 7 * 16);
}

/* An import (entries from another server) is prefix-closed: taken parents first whatever order they come in, none
 * without its parent, and removing the first takes the chain. */
TEST(an_imported_chain_is_linked_and_goes_with_its_first_entry) {
    TierFixture x;
    CHECK_OK(x.build());
    const auto a = tok_run(38800, 336);
    const std::vector<BlockHash> hs = chain_of(a);
    const std::vector<int64_t> at{ 3, 1, 0, 2, 5 };   /* out of order, and 5 has no parent */
    std::vector<std::vector<int32_t>> blocks;
    for (size_t i = 0; i < at.size(); ++i) {
        std::vector<int32_t> ids;
        for (const int32_t g : x.f.pc.entry_groups()) {
            int32_t id = -1;
            CHECK_OK(x.f.kv.reserve_block(g, &id));
            ids.push_back(id);
        }
        blocks.push_back(ids);
    }
    CHECK_EQ(x.f.pc.import_entries(a, {}, at, blocks), 4ll);
    CHECK_EQ(x.f.pc.size(), 4ll);
    CHECK_EQ(x.f.pc.lookup(a, {}).n_attn_tokens, 4 * 16);
    CHECK(!x.f.pc.indexed(hs[5]));

    x.f.pc.drop_offdevice(hs[0]);
    CHECK_EQ(x.f.pc.settle(), 4);
    CHECK_EQ(x.f.pc.size(), 0ll);
}

/* --prefix-cache-early-publish: after each step, a prefill whose step committed a checkpoint in its
 * prompt indexes its entries up to it, from where the last ended; nothing with the option off, and
 * the request counts what it indexed as its own (Request::cache_counted). */
TEST(a_running_prefill_publishes_its_prompt_up_to_each_committed_checkpoint) {
    for (const bool on : { false, true }) {
        Fixture f;
        f.build();
        f.cfg.prefix_cache_early_publish = on;
        CHECK_OK(f.start());
        const uint64_t a = f.submit(1100, 1);
        for (int i = 0; i < 12 && f.sch.step(); ++i) {
            f.commit_plain();
            f.sch.publish_committed_prefill();
        }
        CHECK(!f.pc.committed.empty());
        if (!on) {
            CHECK(f.pc.appends.empty());
            continue;
        }
        std::vector<int64_t> want;
        for (const int64_t p : f.pc.committed) if (p <= 1100) want.push_back(p);
        REQUIRE_EQ(f.pc.appends.size(), want.size());
        int64_t from = 0;
        for (size_t k = 0; k < want.size(); ++k) {
            CHECK_EQ(f.pc.appends[k].id, a);
            CHECK_EQ(f.pc.appends[k].from, from);
            CHECK_EQ(f.pc.appends[k].upto, want[k]);
            from = want[k];
        }
        const Request* r = f.sch.find(a);
        if (r) CHECK(r->cache_counted >= want.back());
    }
}

/* A preemption ends the run that was publishing early, whether or not it publishes anything. */
TEST(a_preemption_ends_the_early_publication_run) {
    Fixture f;
    f.build();
    f.cfg.prefix_cache_early_publish = true;
    CHECK_OK(f.start());
    const uint64_t a = f.submit(1100, 1);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain();
    f.sch.publish_committed_prefill();
    CHECK(f.pc.ended_runs.empty());
    int asked = 0;
    CHECK_EQ(f.sch.preempt_until([&] { return asked++ > 0; }), 1);
    CHECK(f.pc.ended_runs == std::vector<uint64_t>{ a });
}

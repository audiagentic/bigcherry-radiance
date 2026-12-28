/* What a tier copy planned now is told about the step beside it (Scheduler::next_step), against the phase
 * step() then plans: the host tier copies nothing its front does not need beside decode rows alone. */
TEST(the_next_step_a_tier_copy_is_told_of_is_the_one_planned) {
    Fixture f;
    f.build();
    f.cfg.prefill_interleave = 2;
    CHECK_OK(f.start());
    /* Plans the next step after a prediction of `want`, and holds the plan to it. */
    auto planned = [&](NextStep want, int line) {
        const NextStep got = f.sch.next_step();
        if (got != want) std::fprintf(stderr, "line %d: next_step %d, want %d\n", line, (int)got, (int)want);
        CHECK(got == want);
        if (got == NextStep::Prefill) {
            // The two prefill predictions here are a waiter with no admitted rows and a mixed step.
            const auto lock = f.sch.hold();
            CHECK_EQ(f.sch.prefill_copy_limit_held(16, 64, 4), 16);
        }
        const RadBatch* b = f.sch.step();
        if (want == NextStep::Idle) CHECK(b == nullptr);
        else CHECK(b != nullptr);
        if (!b) return;
        if (want == NextStep::Decode) CHECK_EQ(f.sch.plan().phase, RAD_PHASE_DECODE);
        if (want == NextStep::Prefill) CHECK(f.sch.plan().phase != RAD_PHASE_DECODE);
    };
    planned(NextStep::Idle, __LINE__);
    const uint64_t d = f.submit(100, 512);
    planned(NextStep::Prefill, __LINE__);                   /* a prompt, nothing running */
    f.commit_plain(11);
    f.sch.find(d)->speculation_fixed = true;
    planned(NextStep::Decode, __LINE__);                    /* a decoder alone */
    f.commit_plain(11);
    const uint64_t p = f.submit(2000, 4);
    planned(NextStep::Unknown, __LINE__);                   /* a waiter that may or may not be admitted */
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    f.commit_plain(12);
    planned(NextStep::Decode, __LINE__);                    /* the prompt is held back (--prefill-interleave) */
    CHECK(f.sch.step_next() != nullptr);
    CHECK(f.sch.next_step() == NextStep::Decode);           /* issued ahead */
    f.commit_plain(12);
    f.sch.promote_next();
    f.commit_plain(12);
    planned(NextStep::Prefill, __LINE__);                   /* the hold is spent: a mixed step */
    CHECK_EQ(f.sch.plan().phase, RAD_PHASE_MIXED);
    f.commit_plain(12);
    CHECK_OK(f.sch.cancel(p));                              /* the hold outlives its prompt */
    planned(NextStep::Decode, __LINE__);
    f.commit_plain(12);
    for (int i = 0; i < 2; ++i) {                           /* the rest of the hold */
        planned(NextStep::Decode, __LINE__);
        f.commit_plain(12);
    }
    CHECK_OK(f.sch.set_max_in_flight(1));
    const uint64_t w = f.submit(300, 4);
    planned(NextStep::Decode, __LINE__);                    /* a waiter with no place: decoders only */
    f.commit_plain(12);
    CHECK_OK(f.sch.cancel(w));
    CHECK_OK(f.sch.set_max_in_flight(8));
}

/* A preempted reply recomputed in more than one chunk is prompt rows while any of it is left to recompute,
 * past the prompt's own length too. */
TEST(a_recomputed_reply_counts_as_prefill_for_the_tier_copy) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    const uint64_t d = f.submit(500, 512);
    for (int i = 0; i < 4 && f.sch.step(); ++i) f.commit_plain(11);
    while (f.sch.find(d)->output.size() < 40 && f.sch.step()) f.commit_plain(11);
    int asked = 0;
    CHECK_EQ(f.sch.preempt_until([&] { return asked++ > 0; }), 1);
    CHECK(f.sch.next_step() == NextStep::Prefill);
    bool past_prompt = false;
    for (int i = 0; i < 8; ++i) {
        const Request* r = f.sch.find(d);
        const bool left = r->n_computed + 1 < (int64_t)(r->prompt.size() + r->output.size());
        if (!left) break;
        past_prompt |= f.sch.running(d) && r->n_computed >= (int64_t)r->prompt.size();
        CHECK(f.sch.next_step() == NextStep::Prefill);
        if (!f.sch.step()) break;
        CHECK_EQ(f.sch.plan().phase, RAD_PHASE_PREFILL);
        f.commit_plain(11);
    }
    CHECK(past_prompt);
    CHECK(f.sch.next_step() == NextStep::Decode);
}

TEST(admitted_prompt_can_fill_more_than_one_writeback_batch) {
    Fixture f;
    f.build();
    CHECK_OK(f.start());
    f.submit(2000, 4);
    CHECK(f.sch.step() != nullptr);
    f.commit_plain(11);
    const auto lock = f.sch.hold();
    CHECK(f.sch.next_step_held() == NextStep::Prefill);
    CHECK_EQ(f.sch.prefill_copy_limit_held(16, 64, 4), 64);
}

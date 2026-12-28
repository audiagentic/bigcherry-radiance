/* BC_RSC61: where the copies go, and the same bytes there and back on the step's stream. */
TEST(kv_tiers_copy_on_the_step_stream_only_beside_an_open_prefetch) {
    const std::vector<std::pair<bool, bool>> one{{true, true}};
    CHECK(TierExec::on_step_stream(true, false, one));
    CHECK(!TierExec::on_step_stream(false, false, one));                         /* no tiers */
    CHECK(!TierExec::on_step_stream(true, true, one));                           /* a handoff */
    CHECK(!TierExec::on_step_stream(true, false, {{true, false}}));              /* no prefetch */
    CHECK(!TierExec::on_step_stream(true, false, {{false, true}}));              /* the mover kept its stream */
    CHECK(!TierExec::on_step_stream(true, false, {{true, false}, {true, false}}));   /* tensor parallel */
}
TEST(kv_tiers_copy_one_batch_beside_a_step_only_on_its_stream) {
    CHECK_EQ(TierExec::beside_batch(64, 16, true), 16);
    CHECK_EQ(TierExec::beside_batch(8, 16, true), 8);
    CHECK_EQ(TierExec::beside_batch(64, 16, false), 64);
}
TEST(kv_tiers_on_the_step_stream_move_the_same_bytes) {
    for (const bool fragment : {false, true})
        for (const bool verify : {false, true}) {
            TransferCase tc;
            tc.on_step = true;
            tc.fragment = fragment;
            tc.verify = verify;
            run_transfer(tc);
        }
    TransferCase tc;
    tc.on_step = true;
    tc.mixed = true;
    tc.verify = true;
    tc.corrupt_rank = 0;
    run_transfer(tc);
}

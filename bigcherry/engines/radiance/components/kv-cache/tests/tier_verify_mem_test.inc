/* BC_RSC26_TIER_VERIFY_TESTS: --kv-tier-verify fails an entry whose host copy changed on any rank, and
 * only that entry; off, or a slot the sample skips, the transfer is as before. */
TEST(kv_tier_verify_fails_an_entry_whose_host_copy_changed) {
    for (int world : { 1, 2, 3 })
        for (int rank = 0; rank < world; ++rank) {
            TransferCase tc;
            tc.world = world;
            tc.verify = true;
            tc.corrupt_rank = rank;
            run_transfer(tc);
        }
    TransferCase tc;
    tc.world = 2;
    tc.verify = true;
    tc.fragment = true;
    tc.replicated = true;
    tc.alike = true;
    tc.corrupt_rank = 0;          /* the replicated window and rank 0's own sit before rank 1's */
    run_transfer(tc);
}
TEST(kv_tier_verify_passes_unchanged_entries_and_samples_by_slot) {
    TransferCase tc;
    tc.world = 2;
    tc.verify = true;
    run_transfer(tc);              /* every slot checked, nothing fails */
    tc.verify_every = 16;
    run_transfer(tc);              /* slots 0 and 16 */
    tc.corrupt_rank = 1;
    run_transfer(tc);              /* slot 5 is not sampled: nothing is caught */
}

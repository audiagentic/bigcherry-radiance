/* NemoChonk's layout: rank 0 leads (it owns the ids and reports) and only the last rank holds KV. */
TEST(host_prefix_reuse_survives_a_leader_with_only_zero_groups) {
    for (int world : {2, 3}) {
        TransferCase tc;
        tc.world = world;
        tc.empty_leader = true;
        tc.verify = true;
        run_transfer(tc);
        tc.fragment = true;
        run_transfer(tc);
    }
}

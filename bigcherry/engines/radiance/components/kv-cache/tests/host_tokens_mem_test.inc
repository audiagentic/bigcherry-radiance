/* BC_RSC26_HOST_TOKENS_MEM_TEST: restorable_from names each entry's block on the chain, which the engine turns
 * into the prompt token ranges a restore brought back. */
TEST(restorable_from_names_each_entrys_block) {
    TierFixture x;
    CHECK_OK(x.build());
    const auto prompt = tok_run(7600, 336);
    publish(x.f, 1, prompt, 320);                   /* twenty 16-token blocks */
    x.f.kv.free_sequence(1);
    CHECK_EQ(copy_now(x.t).size(), 20u);
    CHECK_EQ(x.f.pc.drop_clean(), 20);
    std::vector<int64_t> at = { 99 };
    CHECK_EQ(x.f.pc.restorable_from(prompt, {}, INT64_MAX, nullptr, &at).size(), 20u);
    CHECK_EQ(at.size(), 20u);
    for (size_t i = 0; i < at.size(); ++i) CHECK_EQ(at[i], (int64_t)i);
    bool cut = false;
    const size_t kept = x.f.pc.restorable_from(prompt, {}, 5, &cut, &at).size();
    CHECK(cut);
    CHECK_EQ(at.size(), kept);
}

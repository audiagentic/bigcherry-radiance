TEST(row_topk_merge_matches_ties_across_unequal_shards) {
    constexpr int R = 4, N = 272, W = 3;
    const int widths[W] = {128, 128, 16};
    std::vector<float> row(N, -1.0f);
    for (int id : {17, 128, 130, 256, 271}) row[id] = 9.0f;
    T dense(RAD_F32, {1, N}); dense.f(row);
    T dense_ids(RAD_I32, {1, R}), dense_values(RAD_F32, {1, R});
    CHECK_OK(run("row_topk", A().t(dense).t(dense_ids).t(dense_values).tnull()
                 .i("M", 1).i("N", N).i("R", R).s("dtype", "f32")));
    T gathered(RAD_F32, {1, W * R * 2});
    int off = 0;
    for (int rank = 0; rank < W; ++rank) {
        T shard(RAD_F32, {1, widths[rank]});
        shard.f(std::vector<float>(row.begin() + off, row.begin() + off + widths[rank]));
        T ids(RAD_I32, {1, R}), values(RAD_F32, {1, R}), pairs(RAD_F32, {1, R * 2});
        CHECK_OK(run("row_topk", A().t(shard).t(ids).t(values).t(pairs)
                     .i("M", 1).i("N", widths[rank]).i("R", R).i("vocab_off", off).s("dtype", "f32")));
        std::memcpy((float*)gathered.t.data + rank * R * 2, pairs.t.data, R * 2 * sizeof(float));
        off += widths[rank];
    }
    CHECK_EQ(off, N);
    T merged_ids(RAD_I32, {1, R}), merged_values(RAD_F32, {1, R});
    CHECK_OK(run("row_topk_merge", A().t(gathered).t(merged_ids).t(merged_values)
                 .i("M", 1).i("R", R).i("world_size", W).s("dtype", "f32")));
    const int32_t expected[R] = {17, 128, 130, 256};
    for (int i = 0; i < R; ++i) {
        CHECK_EQ(dense_ids.iat(i), expected[i]);
        CHECK_EQ(merged_ids.iat(i), dense_ids.iat(i));
        CHECK_EQ(merged_values.at(i), dense_values.at(i));
    }
}

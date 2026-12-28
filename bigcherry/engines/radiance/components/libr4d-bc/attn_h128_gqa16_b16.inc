// GLM12: packed 16/8 (bf16_i8: bf16 K, int8 V with one f16 scale per 32 values) entries at head_dim 128, sixteen queries a KV head. The kernels are the shared body's
// (libr4d's h256 gqa-6 templates with rad0051's packed forms); only these launchers are ours. Included on gfx1201 after libr4d's unit.
// A token's row is 8 * 49 = 392 bytes: K 256, V codes 128, V scales 8.
#define BC_B16I8_H128_ROW (128 / 16 * R4dKvBytes<RAD_KVQ_B16I8>::row16)
extern "C" int bc_rad_attn_prefill_h128_gqa16_b16i8(const RadArgs* a, RadStream s) {
    R4DArgs r;
    const int rc = fill_paged_row(a, &r, 128, BC_B16I8_H128_ROW);
    if (rc != RAD_OK) return rc;
    // Without O_FOLDQ: folding the softmax scale into the query before the matrix step costs accuracy (docs/evidence/2026-12-23-glm11-h128-upstream).
    r.splits = r4d_prefill_splits(a, &r, G8_P_BQ, G8_P_TILE);
    return g8_prefill_launch<128, (G8_P_OPT_128 & ~O_FOLDQ), 0, RAD_KVQ_B16I8>(&r, (hipStream_t)s);
}
extern "C" int64_t bc_rad_attn_decode_h128_gqa16_b16i8_scratch(const RadArgs* a) { return g8_decode_scratch(a, 128, BC_B16I8_H128_ROW); }
extern "C" int bc_rad_attn_decode_h128_gqa16_b16i8(const RadArgs* a, RadStream stream) {
    R4DArgs r;
    const int rc = g8_decode_common(a, &r, 128, BC_B16I8_H128_ROW);
    if (rc != RAD_OK) return rc;
    return g8_decode_launch<128, 0, 0, RAD_KVQ_B16I8>(&r, stream);
}
extern "C" int64_t bc_rad_attn_prefill_h128_gqa16_b16i8_scratch(const RadArgs* a) {
    return g8_prefill_h128_scratch(a, BC_B16I8_H128_ROW);
}

// Sliding-window layers at decode and verify heights (q_len <= 16): the full layers' kernels with WIN = 1, at up to sixteen
// waves. The sixteen-wave height, the segment law and the band follow Erik Andersen's h128/gqa16 windowed decode rows
// (github.com/ErikBAndersen/radiance, pr-glimmer-windecode 18998ce49, Apache-2.0); longer queries stay on the windowed row.
static int bc_g16w_splits(const R4DArgs* a) {
    if (a->splits > 0) return a->splits;
    if (a->q_len * 16 <= 128) return r4d_decode_splits_win(a, G8_D_TILE);
    const int span  = (a->window > 0 && a->window + a->q_len < a->max_ctx) ? a->window + a->q_len : a->max_ctx;
    const int tiles = (span + G8_D_TILE - 1) / G8_D_TILE;
    const int units = std::max(1, a->kv_heads * a->num_seqs);
    return std::max(1, std::min({64 / units, tiles / 2, 64}));   // about 64 workgroups; 64 is the vector merge's limit
}

extern "C" int64_t bc_rad_attn_decode_h128_gqa16w_b16i8_scratch(const RadArgs* a) {
    const int sp = split_of(a);
    if (sp < 0) return R4D_NO(RAD_E_INVAL);
    R4DArgs r;
    const long long n_head = r4d_geti_or(a, "n_head", 0), max_seqs = r4d_geti_or(a, "max_seqs", 0);
    if (n_head > 0 && max_seqs > 0) {   // declaring: the worst case over the heights the band admits
        std::memset(&r, 0, sizeof(r));
        const long long gqa = r4d_geti_or(a, "gqa", 1);
        r.head_dim   = 128;
        r.q_heads    = (int)n_head;
        r.kv_heads   = (int)(gqa > 0 ? n_head / gqa : n_head);
        r.max_ctx    = (int)r4d_geti_or(a, "max_ctx", 0);
        r.block_size = (int)r4d_geti_or(a, "block_size", 16);
        r.window     = (int)r4d_geti_or(a, "window", 0);
        r.splits     = sp;
        if (r.max_ctx <= 0) return R4D_NO(RAD_E_INVAL);
        const long long q_hi = std::min(16LL, std::max(1LL, r4d_geti_or(a, "q_len", 1)));
        int64_t worst = 0;
        for (long long q = 1; q <= q_hi; ++q)
            for (long long n = 1; n <= max_seqs; ++n) {
                r.q_len    = (int)q;
                r.num_seqs = (int)n;
                worst = std::max<int64_t>(worst, r4d_decode_scratch(&r, bc_g16w_splits(&r), G8_D_OPT));
            }
        return worst;
    }
    const int rc = fill_paged_row(a, &r, 128, BC_B16I8_H128_ROW);
    if (rc != RAD_OK) return rc;
    r.splits = sp;
    return r4d_decode_scratch(&r, bc_g16w_splits(&r), G8_D_OPT);
}

extern "C" int bc_rad_attn_decode_h128_gqa16w_b16i8(const RadArgs* a, RadStream stream) {
    constexpr int OPT = G8_D_OPT, JPB = 2, VECMIN = 256, PF16 = (OPT & O_PF16) ? 1 : 0;
    const int sp = split_of(a);
    if (sp < 0) return R4D_NO(RAD_E_INVAL);
    R4DArgs r;
    const int rc = fill_paged_row(a, &r, 128, BC_B16I8_H128_ROW);
    if (rc != RAD_OK) return rc;
    const int rows = r.q_len * 16;
    if (r.q_heads != r.kv_heads * 16 || r.block_size != 16 || rows > 256) return R4D_NO(RAD_E_INVAL);
    r.splits = sp;
    const int splits = bc_g16w_splits(&r);
    r.splits = splits;
    if (!a->scratch || a->scratch_bytes < r4d_decode_scratch(&r, splits, G8_D_OPT)) return R4D_NO(RAD_E_SCRATCH);
    const int nw = (rows + 15) / 16;
    int emit_rc = RAD_OK;
#define BC_G16W_K(K_, NW, O_)                                                                                   \
    emit_rc = R4D_EMIT(stream, (K_<NW, G8_D_TILE, 128, 16, 16, 0, OPT | O_, 1, RAD_KVQ_B16I8>),                 \
                       dim3(splits, r.kv_heads, r.num_seqs), dim3(NW * 32), 0, r, splits)
#define BC_G16W(NW, O_)                                                                                         \
    do { if (r.chain) BC_G16W_K(r4dchain_attn_decode, NW, O_); else BC_G16W_K(r4d_attn_decode_kernel, NW, O_); } while (0)
    if      (nw == 1) BC_G16W(1, O_V8);
    else if (nw == 2) BC_G16W(2, 0);
    else if (nw == 3) BC_G16W(3, 0);
    else if (nw > 8)  BC_G16W(16, 0);   // a wave past the last row computes and stores nothing
    else if (nw > 4)  BC_G16W(8, 0);
    else              BC_G16W(4, 0);
#undef BC_G16W
#undef BC_G16W_K
    if (emit_rc != RAD_OK) return R4D_NO(RAD_E_DEVICE);
    const int jobs3 = r4d_q_total(r) * r.q_heads;
    if (splits <= 64 && jobs3 >= VECMIN)   // the one-wave form stops at 64 segments
        emit_rc = r.chain
            ? R4D_EMIT(stream, (r4dchain_attn_splitkv_combine_vec<128, 4, PF16, JPB, 1>),
                       dim3((jobs3 + JPB - 1) / JPB), dim3(32 * JPB), 0, r, splits, G8_D_TILE)
            : R4D_EMIT(stream, (r4d_attn_splitkv_combine_vec_kernel<128, 4, PF16, JPB, 1>),
                       dim3((jobs3 + JPB - 1) / JPB), dim3(32 * JPB), 0, r, splits, G8_D_TILE);
    else
        emit_rc = r.chain
            ? R4D_EMIT(stream, (r4dchain_attn_splitkv_combine<128, 4, PF16, 1>), dim3(jobs3), dim3(128),
                       splits * sizeof(float), r, splits, G8_D_TILE)
            : R4D_EMIT(stream, (r4d_attn_splitkv_combine_kernel<128, 4, PF16, 1>), dim3(jobs3), dim3(128),
                       splits * sizeof(float), r, splits, G8_D_TILE);
    return emit_rc == RAD_OK ? 0 : R4D_NO(RAD_E_DEVICE);
}

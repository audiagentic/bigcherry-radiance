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

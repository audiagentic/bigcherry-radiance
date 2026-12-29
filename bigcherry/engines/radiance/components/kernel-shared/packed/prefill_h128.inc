// Glimmer page 16. Per token and head: 256 key bytes, 128 value bytes and four half scales.
template<int GQA, int WIN>
static int packed_prefill_h128(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = fill_paged_row(a, &r, 128, 392);
    if (rc != RAD_OK) return rc;
    if (r.block_size != 16 || r.q_heads != GQA * r.kv_heads) return RAD_E_SHAPE;
    if constexpr (!WIN) r3dh_prefill_split_setup<G8_P_NWARPS, G8_P_TILE, 128, GQA>(a, &r);
    constexpr int opt = G8_P_OPT_128 & ~O_FOLDQ;
    constexpr int window_opt = (opt & ~O_PF4) | O_PF2;
    return r3dh_prefill_launch<G8_P_NWARPS, G8_P_TILE, 128, GQA, 16, 2, WIN ? window_opt : opt, WIN>(&r, (hipStream_t)s);
}
extern "C" int64_t bc_rad_attn_prefill_h128_gqa16_b16i8_scratch(const RadArgs* a) {
    return r3dh_prefill_scratch<G8_P_NWARPS, G8_P_TILE, 128, 16>(a, 392);
}
extern "C" int bc_rad_attn_prefill_h128_gqa16_b16i8(const RadArgs* a, RadStream s) {
    return packed_prefill_h128<16, 0>(a, s);
}
extern "C" int bc_rad_attn_prefill_h128_gqa16w_b16i8(const RadArgs* a, RadStream s) {
    return packed_prefill_h128<16, 1>(a, s);
}
extern "C" int64_t bc_rad_attn_prefill_h128_gqa8_b16i8_scratch(const RadArgs* a) {
    return r3dh_prefill_scratch<G8_P_NWARPS, G8_P_TILE, 128, 8>(a, 392);
}
extern "C" int bc_rad_attn_prefill_h128_gqa8_b16i8(const RadArgs* a, RadStream s) {
    return packed_prefill_h128<8, 0>(a, s);
}
extern "C" int bc_rad_attn_prefill_h128_gqa8w_b16i8(const RadArgs* a, RadStream s) {
    return packed_prefill_h128<8, 1>(a, s);
}

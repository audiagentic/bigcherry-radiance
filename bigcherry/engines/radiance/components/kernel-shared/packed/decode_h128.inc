// Keep the query in bf16 until the matrix step. The scale belongs after the dot product.
static constexpr int PACKED_OPT = R3DH_D_OPT & ~O_PF8 & ~O_FOLDQ;
template<int GQA, int WIN>
static int packed_decode_h128(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, GQA, 16, PACKED_OPT, WIN>(a, &r, 392);
    if (rc != RAD_OK) return rc;
    // Eight tiles also cover 16 windowed queries at GQA8. Keep global GQA8 at four.
    constexpr int max_rows = GQA == 16 || WIN ? 128 : 64;
    return decode_launch<128, GQA, 16, PACKED_OPT, 2, WIN, max_rows>(&r, (hipStream_t)s);
}
extern "C" int64_t bc_rad_attn_decode_h128_gqa16_b16i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 16, 16, PACKED_OPT>(a, 392);
}
extern "C" int64_t bc_rad_attn_decode_h128_gqa16w_b16i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 16, 16, PACKED_OPT, 1>(a, 392);
}
extern "C" int bc_rad_attn_decode_h128_gqa16_b16i8(const RadArgs* a, RadStream s) {
    return packed_decode_h128<16, 0>(a, s);
}
extern "C" int bc_rad_attn_decode_h128_gqa16w_b16i8(const RadArgs* a, RadStream s) {
    return packed_decode_h128<16, 1>(a, s);
}
extern "C" int64_t bc_rad_attn_decode_h128_gqa8_b16i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 8, 16, PACKED_OPT>(a, 392);
}
extern "C" int64_t bc_rad_attn_decode_h128_gqa8w_b16i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 8, 16, PACKED_OPT, 1>(a, 392);
}
extern "C" int bc_rad_attn_decode_h128_gqa8_b16i8(const RadArgs* a, RadStream s) {
    return packed_decode_h128<8, 0>(a, s);
}
extern "C" int bc_rad_attn_decode_h128_gqa8w_b16i8(const RadArgs* a, RadStream s) {
    return packed_decode_h128<8, 1>(a, s);
}

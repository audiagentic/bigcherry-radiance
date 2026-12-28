template<int GQA, int BS = 4>
static int packed_prefill(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = fill_paged_row(a, &r, 256, 784);
    if (rc != RAD_OK) return rc;
    if (r.block_size != BS || r.q_heads != GQA * r.kv_heads) return RAD_E_SHAPE;
    r3dh_prefill_split_setup<24, 48, 256, GQA>(a, &r);
    return r3dh_prefill_launch<24, 48, 256, GQA, BS, 2, 3954187 & ~O_GPREV>(&r, (hipStream_t)s);
}
#if BC_PACKED_GQA == 6
extern "C" int64_t bc_packed_prefill_g6_scratch(const RadArgs* a) {
    return r3dh_prefill_scratch<24, 48, 256, 6>(a, 784);
}
extern "C" int bc_packed_prefill_g6(const RadArgs* a, RadStream s) {
    return packed_prefill<6, 16>(a, s);
}
#elif BC_PACKED_GQA == 12
extern "C" int64_t bc_packed_prefill_scratch(const RadArgs* a) {
    return r3dh_prefill_scratch<24, 48, 256, 12>(a, 784);
}
extern "C" int bc_packed_prefill(const RadArgs* a, RadStream s) {
    return packed_prefill<12>(a, s);
}
#else
extern "C" int64_t bc_packed_prefill_g8_scratch(const RadArgs* a) {
    return r3dh_prefill_scratch<24, 48, 256, 8>(a, 784);
}
extern "C" int bc_packed_prefill_g8(const RadArgs* a, RadStream s) {
    return packed_prefill<8>(a, s);
}
#endif

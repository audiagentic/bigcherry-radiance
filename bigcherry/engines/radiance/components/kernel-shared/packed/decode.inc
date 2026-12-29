// A single fragment in flight keeps the chained two-wave form spill-free.
#if BC_PACKED_GQA == 6
// Scale after the dot product to avoid rounding the scaled queries.
static constexpr int PACKED_OPT = R3DH_D_OPT & ~O_PF8 & ~O_FOLDQ;
#else
static constexpr int PACKED_OPT = R3DH_D_OPT & ~O_PF8;
#endif
// The gate of a row: none, the int8 codes of gate_quant, or the rotated (Hadamard) codes of gate_had_quant.
enum class Gate { none, quant, had_quant };
template<int GQA, Gate G, int BS = 4>
static int packed_decode(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<256, GQA, BS, PACKED_OPT>(a, &r, 784);
    if (rc != RAD_OK) return rc;
    HaloGateQuant gate{};
    if constexpr (G != Gate::none) {
        const int err = G == Gate::had_quant ? gate_had_quant_args(a, r, &gate) : gate_quant_args(a, r, &gate);
        if (err != RAD_OK) return err;
    }
    return decode_launch<256, GQA, BS, PACKED_OPT, 2>(&r, (hipStream_t)s, G == Gate::none ? nullptr : &gate);
}
#if BC_PACKED_GQA == 12
extern "C" int64_t bc_packed_decode_scratch(const RadArgs* a) {
    return decode_scratch<256, 12, 4, PACKED_OPT>(a, 784);
}
extern "C" int bc_packed_decode(const RadArgs* a, RadStream s) {
    return packed_decode<12, Gate::none>(a, s);
}
extern "C" int bc_packed_decode_gq(const RadArgs* a, RadStream s) {
    return packed_decode<12, Gate::quant>(a, s);
}
#elif BC_PACKED_GQA == 6
extern "C" int64_t bc_packed_decode_g6_scratch(const RadArgs* a) {
    return decode_scratch<256, 6, 16, PACKED_OPT>(a, 784);
}
extern "C" int bc_packed_decode_g6(const RadArgs* a, RadStream s) {
    return packed_decode<6, Gate::none, 16>(a, s);
}
#else   // 8 queries a cache head
extern "C" int64_t bc_packed_decode_g8_scratch(const RadArgs* a) {
    return decode_scratch<256, 8, 4, PACKED_OPT>(a, 784);
}
extern "C" int bc_packed_decode_g8(const RadArgs* a, RadStream s) {
    return packed_decode<8, Gate::none>(a, s);
}
extern "C" int bc_packed_decode_ghq_g8(const RadArgs* a, RadStream s) {
    return packed_decode<8, Gate::had_quant>(a, s);
}
#endif

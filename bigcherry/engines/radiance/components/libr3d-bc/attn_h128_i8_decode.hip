// The int8-KV head-128 split-KV decode rows for gfx1100: libr3d's own decode unit (this card's source) included as is,
// launched without O_FOLDQ, which costs accuracy (docs/evidence/2026-12-23-h128-i8-upstream). Only the launchers are ours.
#include <libr3d/r3d_attn_decode_h256.hip>

// A token's row: 2 * 128 int8 elements and one f16 scale each for K and V.
static constexpr int BC_H128_I8_ROW = 2 * 128 + 4;
static constexpr int BC_D_OPT = R3DH_D_OPT & ~O_FOLDQ;

extern "C" int r4d_rad_attn_decode_h128_gqa16_i8(const RadArgs*, RadStream);
extern "C" int64_t r4d_rad_attn_decode_h128_gqa16_i8_scratch(const RadArgs*);

// libr3d's kernel holds 128 rows of q_len * gqa a workgroup at gqa 16 (q_len <= 8); wider verifies keep libr4d's.
extern "C" int64_t bc_rad_attn_decode_h128_gqa16_i8_scratch(const RadArgs* a) {
    const int64_t own = decode_scratch<128, 16, 16, BC_D_OPT>(a, BC_H128_I8_ROW);
    const int64_t wide = r4d_rad_attn_decode_h128_gqa16_i8_scratch(a);
    return own > wide ? own : wide;
}
extern "C" int bc_rad_attn_decode_h128_gqa16_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 16, 16, BC_D_OPT>(a, &r, BC_H128_I8_ROW);
    if (rc != RAD_OK || r.q_len > 8) return r4d_rad_attn_decode_h128_gqa16_i8(a, s);
    return decode_launch<128, 16, 16, BC_D_OPT | O_KVI8, 0, 0, 128>(&r, (hipStream_t)s);
}

extern "C" int64_t bc_rad_attn_decode_h128_gqa8_i8_scratch(const RadArgs* a) {
    return decode_scratch<128, 8, 16, BC_D_OPT, 1>(a, BC_H128_I8_ROW);
}
extern "C" int bc_rad_attn_decode_h128_gqa8_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = decode_common<128, 8, 16, BC_D_OPT, 1>(a, &r, BC_H128_I8_ROW);
    if (rc != RAD_OK) return rc;
    return decode_launch<128, 8, 16, BC_D_OPT | O_KVI8, 0, 1>(&r, (hipStream_t)s);
}

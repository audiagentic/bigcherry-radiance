// The int8-KV head-128 prefill row for gfx1100: libr3d's own prefill unit (this card's source) included as is, launched
// without O_FOLDQ, which costs accuracy (docs/evidence/2026-12-23-h128-i8-upstream). Only the launcher is ours.
#include <libr3d/r3d_attn_prefill_h256.hip>

extern "C" int64_t bc_rad_attn_prefill_h128_gqa16_i8_scratch(const RadArgs* a) {
    return r3d_rad_attn_prefill_h128_gqa16_i8_scratch(a);
}
extern "C" int bc_rad_attn_prefill_h128_gqa16_i8(const RadArgs* a, RadStream s) {
    HaloArgs r;
    const int rc = fill_paged_row(a, &r, 128, 260);
    if (rc != RAD_OK) return rc;
    r3dh_prefill_split_setup<G8_P_NWARPS, G8_P_TILE, 128, 16>(a, &r);
    if (r.head_dim != 128 || r.block_size != 16) return -1;
    if (r.kv_heads <= 0 || r.q_heads / r.kv_heads != 16) return -2;
    return r3dh_prefill_launch<G8_P_NWARPS, G8_P_TILE, 128, 16, 16, 0, (G8_P_OPT_128 & ~O_FOLDQ) | O_KVI8>(&r, (hipStream_t)s);
}

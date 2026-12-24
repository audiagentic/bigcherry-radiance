// libr4d's KV-store rows (RCS29 S08e part 3): kv_store_fp8 (E4M3 paged cache), kv_store_page16_b16i8 (the resident packed int8 page-16 store) and
// qk_norm_rope_gate_kv_store_page16_b16i8 (its fused norm / rope / gate form). The launchers are libr4d's: r4d_rad_kv_store_fp8 and r4d_rad_kv_store_b16i8 come from the
// unit r4d_model_bf16 (built in units/model_bf16.hip), r4d_rad_qk_norm_rope_gate_kv_store from r4d_qk_norm_rope_gate (units/qk_norm.hip); both through the shim headers,
// no rewrite of either (libr3 carries no block for them). Constraints, priority (R4D_PRIO_ONLY), strings, operand shapes and the fusion hook of the fused row
// (r4d_fuse_qk_norm_rope_gate_kv_store, libr4d's own, built by fuse.cpp) are libr4d's, field for field; none has a scratch hook or tunable. The other rows of the two units (the
// b16f8, streamed, fp8v4, k6v4 and i4r stores, the logits GEMMs, the streamed fused form) are not selected by any shipped config and stay in libr3
// (docs/design/radiance-libr3-row-disposition.md). Concurrent 1 is libr4d's answer; chain 2 for the fused row (BigCherry's KV chain list).
// tools/tests/release/test_kv_store_rows_in_libr3d_bc.py compares this table with libr4d's after macro expansion, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

namespace {

const RadConstraint k_kv_store_fp8[] = {
    RAD_CGE("block_size", 1), RAD_CIN("kv_dtype", "fp8_e4m3"),
};

const RadConstraint k_kv_store_page16_b16i8[] = {
    RAD_CEQ("head_dim", 256), RAD_CEQ("block_size", 16), RAD_CIN("kv_dtype", "bf16_i8"),
};

// GLM09: the same packed store at head_dim 128 (rad0051 adds the kernel instance); libr4d has no such row.
const RadConstraint k_kv_store_page16_h128_b16i8[] = {
    RAD_CEQ("head_dim", 128), RAD_CEQ("block_size", 16), RAD_CIN("kv_dtype", "bf16_i8"),
};

const RadConstraint k_qk_norm_rope_gate_kv_store_page16_b16i8[] = {
    RAD_CEQ("head_dim", 256), RAD_CEQ("block_size", 16), RAD_CIN("kv_dtype", "bf16_i8"), RAD_CIN("q_dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"kv_store_fp8_bc", "kv_store", "attn",
     "scatter k and v into a paged E4M3 cache (GLM-5.3's latent attention), one workgroup a token",
     "cache exactly [n_blocks, kv_heads, block_size, 2*head_dim]; head_dim a multiple of 4; a negative or out-of-range slot stores nothing",
     "bf16 k / v, fp8-e4m3 cache, i32 slot mapping, scalar k_scale / v_scale descales",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_kv_store_fp8, (int)(sizeof(k_kv_store_fp8) / sizeof(k_kv_store_fp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_kv_store_fp8, nullptr, nullptr, nullptr, r4d_shape_kv_store, nullptr, nullptr, 0},
    {"kv_store_page16_b16i8_bc", "kv_store", "attn",
     "Resident packed KV store", "H256/page16", "bf16_i8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_kv_store_page16_b16i8, (int)(sizeof(k_kv_store_page16_b16i8) / sizeof(k_kv_store_page16_b16i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_kv_store_b16i8, nullptr, nullptr, nullptr, r4d_shape_kv_store, nullptr, nullptr, 0},
    {"kv_store_page16_h128_b16i8_bc", "kv_store", "attn",
     "Resident packed KV store", "H128/page16", "bf16_i8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_kv_store_page16_h128_b16i8, (int)(sizeof(k_kv_store_page16_h128_b16i8) / sizeof(k_kv_store_page16_h128_b16i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_kv_store_b16i8, nullptr, nullptr, nullptr, r4d_shape_kv_store, nullptr, nullptr, 0},
    {"qk_norm_rope_gate_kv_store_page16_b16i8_bc", "qk_norm_rope_gate_kv_store", "attn",
     "Resident packed KV store", "H256/page16", "bf16_i8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_qk_norm_rope_gate_kv_store_page16_b16i8, (int)(sizeof(k_qk_norm_rope_gate_kv_store_page16_b16i8) / sizeof(k_qk_norm_rope_gate_kv_store_page16_b16i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, r4d_shape_qk_norm_rope_gate_kv_store, nullptr, r4d_fuse_qk_norm_rope_gate_kv_store, 0},
};

const char* const kChainedRows[] = {
    "qk_norm_rope_gate_kv_store_page16_b16i8_bc",
};

}  // namespace

int bc_kv_store_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_kv_store_row_at(int i) { return i >= 0 && i < bc_kv_store_row_count() ? &kRows[i] : nullptr; }
int bc_kv_store_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_kv_store_chain(const RadKernelInfo* k) {
    if (!bc_kv_store_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

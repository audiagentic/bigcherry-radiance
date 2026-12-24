// The two rows of libr4d the gfx1100 MoE helper selects that libr3d-bc did not already register (RCS29 S13; recorded from served starts of
// flashnext-2xtx and flashnext-4gpu: docs/evidence/2026-12-08-rcs29-helper-rows): the E4M3-activation W4 grouped GEMM (unit r4d_moe, units/moe.hip,
// with libr3's native gfx11 form) and the gated, rotated E4M3 quantiser (unit r4d_fused_quant). Constraints, priority and hooks are libr4d's;
// concurrent 1 and chain 2 for the GEMM are libr4d's answers. tools/tests/release/test_moe_helper_rows_in_libr3d_bc.py compares this table.
#include "rad_abi.h"
#include "r4d_plugin.h"

namespace {

const RadConstraint kMoeW4[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128),
    RAD_CIN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h w6nl64a8h"),
};
const RadConstraint kGatedHadQuantFp8[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"moe_gemm_w4a8_bc", "moe_gemm_q", "moe",
     "grouped FOUR-BIT GEMM: signed I4 in 16-column/64-K fragment tiles, loaded directly into WMMA registers for one-token routing or staged through LDS otherwise; codebook formats keep row-major packed nibbles expanded to E4M3, with the fp8 kernel's WMMA arithmetic",
     "N a multiple of 64, K a multiple of 128, group 128; the same 16-row/32-row band, and the same argument for it",
     "E4M3 activation with an f32 scale per 128 of K, symmetric int4 weight (codes -8..7) with a bf16 scale per row per 128 of K, bf16 out; dtype w4a8h is the same plane with a 128-wide Hadamard rotation along K baked into both, and pairs with had_quant_act_fp8; dtype w4nla8h is w4a8h with the codes indexing libquant's w4nl levels, and w4nl64a8h / w4nl32a8h are w4nla8h with an E4M3 scale per row per 64 / 32 of K under a fixed 2^-13; w5nl64a8h is w4nl64a8h with five-bit codes into libquant's w5nl levels, a sign bit plane after each row's nibbles",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeW4, (int)(sizeof(kMoeW4) / sizeof(kMoeW4[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_moe_gemm_w4a8, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4, r4d_rad_relayout_moe_w4, nullptr, r4d_rad_unrelayout_moe_w4, nullptr, 0},
    {"gated_had_quant_fp8_bc", "gated_had_quant_fp8", "quant",
     "a bf16-rounded gated product, FWHT128, and the per-group E4M3 activation quantiser",
     "n a multiple of 128; packed gate then up; group 128",
     "bf16 in, E4M3 codes and f32 scales, with optional unrotated bf16 product",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kGatedHadQuantFp8, (int)(sizeof(kGatedHadQuantFp8) / sizeof(kGatedHadQuantFp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gated_had_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gated_quant_fp8, nullptr, nullptr, 0},
};

}  // namespace

int bc_moe_helper_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_moe_helper_row_at(int i) { return i >= 0 && i < bc_moe_helper_row_count() ? &kRows[i] : nullptr; }
int bc_moe_helper_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_moe_helper_chain(const RadKernelInfo* k) { return k == &kRows[0] ? 2 : 0; }

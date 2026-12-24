// libr2d-bc's routed-expert GEMM rows (RUM32 D2-3): libr4d's unit r4d_moe built for gfx1030 (moe_unit.hip, through shim/r3_compat.h and the owned int8
// tile r2_i8_tile.h, no rewrite), served from here instead of libr2. Constraints, priority, launchers, scratch hooks and layout hooks are libr4d's; concurrent 1
// and chain 2 are libr4d's answers (r4d_rows.cpp lists both rows in kChained). Only the rows the gfx1030 helper issues are here: the W4 row (dtype w4nl64a8h, the
// Flash-Next RDNA2 configurations), the int8 row (IQ8R experts, the Qwen4 helper) and the many-row W4 kernel of this component (r2_w4_rows.hip) over the w4a8 row. The gather (r4d_moe's) and the gated Hadamard E4M3 quantiser (had_quant_act_fp8.hip) are the other two rows the helper selects.
// libr2's E4M3 and mod4 rows (moe_gemm_fp8a8, moe_gemm_w4a8_mod4, moe_gemm_i8a8_mod4) are not here: no helper selection and no shipped config reaches them, so they
// were not carried over (restore point: the commit that added this file, with the five-row table). tools/tests/release/test_libr2d_bc_moe_rows.py compares the table
// with libr4d's descriptors.
#include "rad_abi.h"
#include "r2_w4_rows.h"
#include "r4d_plugin.h"

#ifdef BC_MXFP4
#include "mxfp4_rows.h"
#else
namespace mx_rows { constexpr int count = 0; }
#endif

namespace {

const RadConstraint kMoeW4[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128),
    RAD_CIN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h w6nl64a8h"),
};
const RadConstraint kMoeI8[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128), RAD_CIN("dtype", "i8a8 i8a8h"), RAD_CIN("a_group", "128 256"),
};

const RadConstraint kMoeGather[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1), RAD_CGE("top_k", 1), RAD_CIN("dtype", "bf16"),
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
    {"moe_gemm_i8a8_bc", "moe_gemm_q", "moe",
     "the grouped routed-expert GEMM at int8 codes on both sides, with the iu8 WMMA: a 128-K block's int32 sums folded to f32 at its end under the weight's scale per row",
     "N a multiple of 64, K a multiple of 128, group 128; the down projection's 256-column tile where every class is whole ones",
     "i8 activation with an f32 scale per (row, 128 of K), i8 weight row-major with a bf16 scale per (row, 128 of K), bf16 out. dtype i8a8h: the weight rotated by a 128-wide Hadamard along K, the 1/128 in its scale, against had_quant_act_i8g's activation",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeI8, (int)(sizeof(kMoeI8) / sizeof(kMoeI8[0])), nullptr, 0, nullptr,
     nullptr, nullptr, r4d_rad_moe_gemm_i8a8, r4d_rad_moe_gemm_q_scratch, r4d_rad_layout_moe_i8, nullptr,
     r4d_shape_moe_gemm_i8, nullptr, nullptr, 0},
    {"moe_gather_bf16_bc", "moe_gather", "moe",
     "the weighted scatter back to token order, summing a token's slots in ascending slot order",
     "any M and n; the inverse permutation is built in scratch rather than searched",
     "bf16 in and out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeGather, (int)(sizeof(kMoeGather) / sizeof(kMoeGather[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_moe_gather, r4d_rad_moe_gather_scratch, nullptr, nullptr, r4d_shape_moe_gather, nullptr, nullptr, 0},
    {"gated_had_quant_fp8_bc", "gated_had_quant_fp8", "quant",
     "a bf16-rounded gated product, FWHT128, and the per-group E4M3 activation quantiser",
     "n a multiple of 128; packed gate then up; group 128",
     "bf16 in, E4M3 codes and f32 scales, with optional unrotated bf16 product",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kGatedHadQuantFp8, (int)(sizeof(kGatedHadQuantFp8) / sizeof(kGatedHadQuantFp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gated_had_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gated_quant_fp8, nullptr, nullptr, 0},
};
constexpr int kOwnCount = (int)(sizeof(kRows) / sizeof(kRows[0]));

}  // namespace

// kRows, then the owned many-row W4 row over the w4a8 row (kRows[0]).
int bc_extra_row_count() { return kOwnCount + 1 + mx_rows::count; }
const RadKernelInfo* bc_extra_row_at(int i) {
    if (i < 0) return nullptr;
    if (i < kOwnCount) return &kRows[i];
#ifdef BC_MXFP4
    if (i > kOwnCount && i < bc_extra_row_count()) return &mx_rows::rows[i - kOwnCount - 1];
#endif
    return i == kOwnCount ? r2_w4::row(&kRows[0]) : nullptr;
}
// libr4d's answers: every row of kRows is concurrent; the quantiser (last of kRows) chains 0, the others 2. The owned many-row row answers 0 for both, as it did in libr2.
int bc_extra_row_concurrent(int i) { return i >= 0 && i < kOwnCount ? 1 : 0; }
int bc_extra_row_chain(int i) { return i >= 0 && i < kOwnCount - 1 ? 2 : 0; }
// The schemas this library declares: the ops of its extra rows, and had_quant_act_fp8 for row 0 (the shared registry's quantiser). No library listed after this one on
// gfx1030 (libr2d) declares that op, and the loader refuses a row whose op no loaded plugin declares a schema for. A schema libr4d also declares is the same one
// (both come from Radiance's builder), which the loader accepts as a re-declaration.
int bc_extra_op_count() { return mx_rows::count ? 7 : 4; }
const char* bc_extra_op_at(int i) {
    if (mx_rows::count && i >= 4 && i < bc_extra_op_count()) {
        constexpr const char* ops[] = {"quant_act_fp8", "relu2_clamped_quant_fp8", "moe_gemm_q_relu2_fp8"};
        return ops[i-4];
    }
    return i == 0 ? "moe_gemm_q" : i == 1 ? "moe_gather" : i == 2 ? "gated_had_quant_fp8" : i == 3 ? "had_quant_act_fp8" : nullptr;
}

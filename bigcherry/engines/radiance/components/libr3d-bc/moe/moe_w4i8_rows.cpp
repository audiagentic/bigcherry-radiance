// The int8-activation routed-experts GEMM rows of libr4d's unit r4d_moe (built in units/moe.hip: libr4d's text through the shim, with the one block of
// native/r4d_moe.hip.rw), served from here instead of libr3 (RCS29 S07c). Constraints, priority, launchers, scratch hook and layout hooks
// (r4d_layout.cpp, compiled here) are libr4d's; concurrent 1 and chain 2 are libr4d's answers (r4d_rows.cpp lists both rows in kChained, and neither
// name starts with a stateful prefix). tools/tests/release/test_moe_w4i8_in_libr3d_bc.py compares this table with libr4d's descriptors.
#include "rad_abi.h"
#include "r4d_plugin.h"

extern "C" {
int bc_rad_layout_moe_i8_tile(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int bc_rad_relayout_moe_i8_tile(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int bc_rad_unrelayout_moe_i8_tile(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
}

namespace {

const RadConstraint kMoeW4I8[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128),
    RAD_CIN("dtype", "w4a8i8 w4a8i8h w4nl64a8i8h w4nl32a8i8h"), RAD_CIN("a_group", "128 256"),
};

// Qwen4 IQ8R DFlash2's routed expert weight plane: the 80 historical
// libr3 selections used this already-compiled upstream r4d_moe.hip launcher.
// RCS29 had marked these rows unused, but this experimental graph proves otherwise.
const RadConstraint kMoeI8[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128), RAD_CIN("dtype", "i8a8 i8a8h"), RAD_CIN("a_group", "128 256"),
};

constexpr const char* kDtypes = "i8 activation with an f32 scale per (row, 128 of K), bf16 out. dtype w4a8i8: symmetric int4 (codes -8..7) with a bf16 "
                                "scale per (row, 128 of K); w4a8i8h the same plane rotated by a 128-wide Hadamard along K, against had_quant_act_i8g; "
                                "w4nl64a8i8h and w4nl32a8i8h the rotated plane with codes indexing libquant's w4nl levels and an E4M3 scale per (row, 64 "
                                "or 32 of K) under a fixed 2^-13, each level read as the nearest of one int8 set (r4d_args.h, kW4nlI8)";

const RadKernelInfo kRows[] = {
    {"moe_gemm_i8a8_bc", "moe_gemm_q", "moe",
     "the grouped routed-expert GEMM at int8 codes on both sides, with the iu8 WMMA: a 128-K block's int32 sums folded to f32 at its end under the weight's scale per row",
     "N a multiple of 64, K a multiple of 128, group 128; the down projection's 256-column tile where every class is whole ones",
     "i8 activation with an f32 scale per (row, 128 of K), i8 weight row-major with a bf16 scale per (row, 128 of K), bf16 out. dtype i8a8h: the weight rotated by a 128-wide Hadamard along K, the 1/128 in its scale, against had_quant_act_i8g's activation",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeI8, (int)(sizeof(kMoeI8) / sizeof(kMoeI8[0])), nullptr, 0, nullptr,
     nullptr, nullptr, r4d_rad_moe_gemm_i8a8, r4d_rad_moe_gemm_q_scratch, bc_rad_layout_moe_i8_tile, bc_rad_relayout_moe_i8_tile,
     r4d_shape_moe_gemm_i8, bc_rad_unrelayout_moe_i8_tile, nullptr, 0},
    {"moe_gemm_w4a8i8_bc", "moe_gemm_q", "moe",
     "moe_gemm_w4a8 against an INT8 activation: the same stored planes, the nibbles expanded to int8 levels for the iu8 WMMA and each scale group's int32 "
     "sum folded to f32",
     "as moe_gemm_w4a8", kDtypes, RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeW4I8, (int)(sizeof(kMoeW4I8) / sizeof(kMoeW4I8[0])), nullptr, 0, nullptr,
     nullptr, nullptr, r4d_rad_moe_gemm_w4a8i8, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4, r4d_rad_relayout_moe_w4, nullptr,
     r4d_rad_unrelayout_moe_w4, nullptr, 0},
};

}  // namespace

int bc_moe_w4i8_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_moe_w4i8_row_at(int i) { return i >= 0 && i < bc_moe_w4i8_row_count() ? &kRows[i] : nullptr; }
int bc_moe_w4i8_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }

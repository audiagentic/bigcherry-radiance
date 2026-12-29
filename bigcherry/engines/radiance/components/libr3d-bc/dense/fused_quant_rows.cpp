// Fused quantisers for gated FP8, gate_had_quant_i8g, gated_had_quant_iq8r and
// rmsnorm_had_quant_iq8r (int8 codes at the 128 or 256 group). The launchers are libr4d's, from the private r4d_fused_quant unit with the gfx1100 packer in r4d_q8.h.
// That unit is libr4d's text plus the one textual rule of rewrites.txt: the all-reduce quantiser kernels of the same unit end a peer store with
// the gfx12 instruction s_wait_storecnt, which gfx11 does not have (libr3's rewrites.txt carries the same rule, to s_waitcnt_vscnt, the same counter); the rows here run
// none of those kernels, but the unit does not compile without it. Exit: RUM42 (guard the wait by architecture upstream). Constraints, priority (R4D_PRIO_ONLY), strings,
// operand shapes (r4d_shape_*) and the gated FP8 fusion hook (r4d_fuse_gated_quant_fp8) are libr4d's, field for field; no row has a
// scratch hook, tunable or layout hook. The iq8r rows run their i8g twins' launchers, as libr4d's. Concurrent 1 is libr4d's answer; chain 2 for the three int8 rows
// (libr4d's kChained), 0 for the FP8 row.
// tools/tests/release/test_fused_quant_rows_in_libr3d_bc.py compares this table with libr4d's after macro expansion, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

namespace {

const RadConstraint k_gate_had_quant_i8g[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadConstraint k_gated_had_quant_iq8r[] = {
    RAD_CDIV("n", R4D_I8_GROUP_WIDE), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "bf16"),
};

const RadConstraint k_gated_quant_fp8[] = {
    RAD_CDIV("n", 4), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadConstraint k_rmsnorm_had_quant_iq8r[] = {
    RAD_CDIV("n", R4D_I8_GROUP_WIDE), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"gate_had_quant_i8g_bc", "gate_had_quant_i8g", "quant",
     "gate_quant_fp8 with the width-128 Hadamard between the bf16-rounded product and the absmax and int8 codes: had_quant_act_i8g's pass folded in, saving that quantiser's launch before a gated attention's rotated out projection",
     "n a multiple of 128; otherwise as gate_quant_fp8",
     "bf16 in, int8 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are had_quant_act_i8g's over the BF16-ROUNDED product",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_gate_had_quant_i8g, (int)(sizeof(k_gate_had_quant_i8g) / sizeof(k_gate_had_quant_i8g[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gate_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gate_quant_fp8, nullptr, nullptr, 0},
    {"gated_had_quant_iq8r_bc", "gated_had_quant_i8g", "quant",
     "gated_had_quant_i8g at IQ8R's group: one int8 scale per 256 columns, each 128-wide half rotated on its own",
     "n a multiple of 256 and group 256; otherwise as gated_had_quant_i8g",
     "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that receives the UNROTATED product",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_gated_had_quant_iq8r, (int)(sizeof(k_gated_had_quant_iq8r) / sizeof(k_gated_had_quant_iq8r[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gated_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_gated_had_quant_i8g, nullptr, nullptr, 0},
    {"gated_quant_fp8_bc", "gated_quant_fp8", "quant",
     "an elementwise gated product and the fp8 activation quantiser in one pass; `act` silu is down_proj's input and sigmoid is a gated o_proj's",
     "n a multiple of 4; the gated operand is [M][2n], gate then up; no reduction across the row, so no barrier; group 128; strides in elements",
     "bf16 in, E4M3 out with an f32 scale per (row, 128 columns) and an optional bf16 out; the codes are taken over the BF16-ROUNDED product",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_gated_quant_fp8, (int)(sizeof(k_gated_quant_fp8) / sizeof(k_gated_quant_fp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gated_quant_fp8, nullptr, nullptr, nullptr, r4d_shape_gated_quant_fp8, nullptr, r4d_fuse_gated_quant_fp8, 0},
    {"rmsnorm_had_quant_iq8r_bc", "rmsnorm_had_quant_i8g", "quant",
     "rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair",
     "n a multiple of 256 and group 256; otherwise as rmsnorm_had_quant_i8g",
     "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out that receives the UNROTATED norm output",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_rmsnorm_had_quant_iq8r, (int)(sizeof(k_rmsnorm_had_quant_iq8r) / sizeof(k_rmsnorm_had_quant_iq8r[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_rmsnorm_had_quant_i8g, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "gate_had_quant_i8g_bc",
    "gated_had_quant_iq8r_bc",
    "gated_quant_fp8_bc",
    "rmsnorm_had_quant_iq8r_bc",
};

}  // namespace

int bc_fused_quant_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_fused_quant_row_at(int i) { return i >= 0 && i < bc_fused_quant_row_count() ? &kRows[i] : nullptr; }
int bc_fused_quant_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_fused_quant_chain(const RadKernelInfo* k) {
    if (!bc_fused_quant_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

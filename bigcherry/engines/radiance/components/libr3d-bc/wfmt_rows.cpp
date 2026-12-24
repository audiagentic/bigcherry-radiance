// The Hadamard-rotated E4M3 activation quantiser row the gfx1100 MoE helper selects (RCS29 S13; docs/evidence/2026-12-08-rcs29-wfmt-rows): had_quant_act_fp8_bc, libr4d's
// descriptor (unit r4d_quant_act_fp8). Priority, hooks and tunables are libr4d's. concurrent 1 (not stateful); chain 0, as libr4d's. Its scales do NOT fold in the 1/sqrt(128) of
// the unnormalised transform: the stored weight scale carries it (r4d_quant_act_fp8.hip). test_wfmt_rows_in_libr3d_bc.py compares this table. The MXFP4 GEMM rows and the two
// other quantiser rows of this file left with the 27B q4bc / q6 / q6bc configurations (RUM42).
#include "rad_abi.h"
#include "r4d_plugin.h"

extern "C" int bc_r3_had_quant_act_fp8(const RadArgs*, RadStream);   // had_quant_act_fp8.hip

namespace {

const RadConstraint k_had_quant_act_fp8[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"had_quant_act_fp8_bc", "had_quant_act_fp8", "quant",
     "128-wide Hadamard followed by symmetric E4M3 quantisation",
     "n a multiple of 128, group 128", "bf16 input, row-major E4M3 codes and f32 scales",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_had_quant_act_fp8, (int)(sizeof(k_had_quant_act_fp8) / sizeof(k_had_quant_act_fp8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_r3_had_quant_act_fp8, nullptr, nullptr, nullptr, r4d_shape_quant_act_fp8, nullptr, nullptr, 0},
};

}  // namespace

int bc_wfmt_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_wfmt_row_at(int i) { return i >= 0 && i < bc_wfmt_row_count() ? &kRows[i] : nullptr; }
int bc_wfmt_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_wfmt_chain(const RadKernelInfo*) { return 0; }

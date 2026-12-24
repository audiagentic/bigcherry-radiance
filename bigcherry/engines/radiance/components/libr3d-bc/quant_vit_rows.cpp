// The vision tower's dense attention row and the int8 activation quantiser rows of libr4d (RCS29 S08e part 2): attn_vit_h72_bf16 (unit r4d_attn_vit_h72_bf16, built in units/vit.hip),
// quant_act_i8g, had_quant_act_i8g and had_quant_act_iq8r (unit r4d_quant_act_fp8, built in units/quant_act.hip). Both units are libr4d's text through the shim, with no rewrite block
// (libr3 carries none for them). Constraints, priority (R4D_PRIO_ONLY), strings and launchers are libr4d's, field for field; none has a scratch hook, tunable, layout hook or operand shape.
// Concurrent 1 is libr4d's answer (no stateful prefix matches); chain 2 for the rows libr4d's kChained names.
// tools/tests/release/test_quant_vit_rows_in_libr3d_bc.py compares this table with libr4d's after macro expansion, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

namespace {

const RadConstraint k_quant_act_i8g[] = {
    RAD_CDIV("n", 4), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadConstraint k_had_quant_act_i8g[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"quant_act_i8g_bc", "quant_act_i8g", "quant",
     "per-(row, 128-column) symmetric int8 quantisation of a bf16 activation",
     "quant_act_fp8's: n a multiple of 4, group 128, a ragged last group written zero-padded",
     "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 columns)",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_quant_act_i8g, (int)(sizeof(k_quant_act_i8g) / sizeof(k_quant_act_i8g[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_quant_act_i8g, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
    {"had_quant_act_i8g_bc", "had_quant_act_i8g", "quant",
     "a 128-wide Hadamard along K, then per-(row, 128-column) symmetric int8 quantisation",
     "had_quant_act_fp8's: n a multiple of 128 and group 128",
     "bf16 in, int8 out in PLAIN ROW-MAJOR order with an f32 scale of amax/127 per (row, 128 columns); the factor of 128 of the unnormalised transform is left to the weight's stored scale (dtype i8a8h)",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_had_quant_act_i8g, (int)(sizeof(k_had_quant_act_i8g) / sizeof(k_had_quant_act_i8g[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_had_quant_act_i8g, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "quant_act_i8g_bc",
    "had_quant_act_i8g_bc",
};

}  // namespace

int bc_quant_vit_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_quant_vit_row_at(int i) { return i >= 0 && i < bc_quant_vit_row_count() ? &kRows[i] : nullptr; }
int bc_quant_vit_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_quant_vit_chain(const RadKernelInfo* k) {
    if (!bc_quant_vit_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

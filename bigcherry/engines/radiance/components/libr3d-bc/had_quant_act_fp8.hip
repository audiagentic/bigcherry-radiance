// The rotated E4M3 quantiser launcher of wfmt_rows.cpp: the pinned r4d_quant_act_fp8 unit with gfx11 conversion primitives,
// plus the Hadamard-rotated entry this library owns (the unit has the templated quantiser, not the entry).
#include <r4d-src/r4d_quant_act_fp8.hip>

extern "C" __attribute__((visibility("hidden"))) int bc_r3_had_quant_act_fp8(const RadArgs* a, RadStream s) {
    return rad_quant_act_fp8(a, s, true);
}

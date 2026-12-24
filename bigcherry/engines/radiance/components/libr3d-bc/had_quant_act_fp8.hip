// The rotated E4M3 quantiser launcher of wfmt_rows.cpp: the pinned r4d_quant_act_fp8 unit through the gfx11 shim headers,
// plus the Hadamard-rotated entry this library owns (the unit has the templated quantiser, not the entry).
#include "bc_gfx11_compat.h"
#include "bc_gfx11_i8.h"
#include "bc_gfx11_fp8.h"
#include "bc_gfx11_attn.h"
#include <r4d_quant_act_fp8.hip>

extern "C" __attribute__((visibility("hidden"))) int bc_r3_had_quant_act_fp8(const RadArgs* a, RadStream s) {
    return rad_quant_act_fp8(a, s, true);
}

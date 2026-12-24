// Include the whole upstream unit as it stands in the tree. The gfx1100 device pass reads it through the shim headers libr3d-bc's build of the same unit uses (the gfx12
// E4M3 conversions as gfx11 forms); the gfx1201 pass and the host pass read it unchanged.
#if defined(__gfx1100__)
#include "bc_gfx11_compat.h"
#include "bc_gfx11_i8.h"
#include "bc_gfx11_fp8.h"
#include "bc_gfx11_attn.h"
#endif
#include <r4d_quant_act_fp8.hip>

// The static launcher inside that unit is the desired E4M3 Hadamard form.
// Kept private: the only public contract is the row table in registry.cpp.
extern "C" __attribute__((visibility("hidden")))
int r4d_quant_act_fp8_bc(const RadArgs* a, RadStream stream) {
    return rad_quant_act_fp8(a, stream, true);
}

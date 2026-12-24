// The gated-residual read for gfx1100: libr4d's hc_read unit, compiled unchanged for gfx11 through this
// directory's compatibility header, with the register cap of this instantiation set for gfx11.
//
// Upstream tags the fused decode kernel and kernel A with amdgpu_waves_per_eu(9, 9), a 168-VGPR cap sized on gfx1201,
// where the fused kernel needs 127-137 VGPRs. Through the gfx11 compat paths the same kernels need about 245, so under
// the cap every instance spilled 119-137 dwords to scratch (Qwen4 decode, one XTX: 69 us a call against 39 us on the
// R9700). The wrapper below keeps the upper bound and drops the lower one, so the compiler may use the registers
// instead of scratch. The text of r4d_hc_bf16.hip is not edited: the macro only changes how its attribute spells.
#include "bc_gfx11_compat.h"
#include "bc_e4m3.h"

// The unit's E4M3 dots call __builtin_amdgcn_cvt_pk_f32_fp8, which bc_gfx11_compat.h maps to a branchy software conversion. Point it at the
// branch-free exact one (bc_e4m3.h, checked against the reference on all 256 codes by bc_e4m3_test.cpp).
__device__ __forceinline__ bcg_v2f bc_cvt_pk_f32_fp8(int src, bool hi) {
    const uint32_t word = static_cast<uint32_t>(src) >> (hi ? 16 : 0);
    bcg_v2f out;
    out.x = bc_e4m3_to_f32(word & 0xffu);
    out.y = bc_e4m3_to_f32((word >> 8) & 0xffu);
    return out;
}
#undef __builtin_amdgcn_cvt_pk_f32_fp8
#define __builtin_amdgcn_cvt_pk_f32_fp8 bc_cvt_pk_f32_fp8
#define amdgpu_waves_per_eu(lo, hi) amdgpu_waves_per_eu(1, hi)
#include <r4d-src/r4d_hc_bf16.hip>

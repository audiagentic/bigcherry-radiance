// E4M3 to f32 for gfx11, which has no fp8 conversion instruction. Exact for every code, branch-free.
//
// A code's low seven bits placed in an f16's exponent and mantissa fields (b & 0x7f) << 7 read as an f16 of value
// 2^(e-15) * (1 + m/8) for e > 0 and m * 2^-17 for e == 0 (an f16 subnormal): exactly 2^-8 of the E4M3 value in both
// cases (E4M3 is 2^(e-7) * (1 + m/8) and m * 2^-9). So the f32 of that f16 times 256 is the E4M3 value, with no rounding and no
// subnormal normalisation. S.1111.111, the format's only NaN, reads as +-480 here instead of NaN; the quantisers clamp to +-448 and never write it, and a select to keep it NaN costs two VALU ops a code in a kernel that converts 160 codes a lane. libr3's
// compat conversion (bc_gfx11_compat.h bcg_e4m3_to_f32) is the reference: it normalises subnormals with branches, which in
// hc_read's E4M3 dot (16 codes a quarter, unrolled) costs about 2.5 times the registers of the gfx12 build and spills.
#pragma once
#include <cstdint>

#if defined(__HIP__)
#define BC_E4M3_FN __host__ __device__ __forceinline__
#else
#define BC_E4M3_FN inline
#endif

BC_E4M3_FN float bc_e4m3_to_f32(uint32_t b) {
    const uint16_t h = (uint16_t)(((b & 0x7fu) << 7) | ((b & 0x80u) << 8));
    const float v = (float)__builtin_bit_cast(_Float16, h) * 256.0f;
    return v;
}

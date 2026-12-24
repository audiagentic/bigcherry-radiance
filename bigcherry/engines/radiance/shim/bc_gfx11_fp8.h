// The gfx12 E4M3 x E4M3 WMMA on gfx11, for the owned fp8 GEMM unit (fp8a8.hip). Include-only addition to bc_gfx11_compat.h.
//
// gfx11 has no fp8 WMMA. Every E4M3 value is exactly a bf16 value (3 mantissa bits, exponents inside bf16's range), so each code is widened to
// bf16 and the bf16 form does the multiply: the same products, summed in f32. 8 codes a lane (2 dwords) become the gfx12 bf16 fragment's 8
// elements, in the same order.
#ifndef BC_GFX11_FP8_H
#define BC_GFX11_FP8_H
#include "bc_gfx11_compat.h"

typedef int bcg_f8c2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ bcg_u4 bcg_e4m3x8_to_bf16(bcg_f8c2 codes) {
    bcg_u4 out;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const unsigned word = static_cast<unsigned>(d < 2 ? codes.x : codes.y) >> ((d & 1) * 16);
        const unsigned lo = __float_as_uint(bcg_e4m3_to_f32(word & 0xffu)) >> 16;
        const unsigned hi = __float_as_uint(bcg_e4m3_to_f32((word >> 8) & 0xffu)) >> 16;
        out[d] = lo | (hi << 16);
    }
    return out;
}

template <class A, class B, class C>
__device__ __forceinline__ bcg_v8f bcg_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(A a, B b, C acc) {
    static_assert(sizeof(A) == 8 && sizeof(B) == 8 && sizeof(C) == 32, "gfx12 fp8 WMMA operands: 2 x 64 bits, 8 x f32");
    return bcg_wmma_f32_16x16x16_bf16_w32_gfx12(bcg_e4m3x8_to_bf16(__builtin_bit_cast(bcg_f8c2, a)),
                                                bcg_e4m3x8_to_bf16(__builtin_bit_cast(bcg_f8c2, b)), acc);
}

#define __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 bcg_wmma_f32_16x16x16_fp8_fp8_w32_gfx12
#endif

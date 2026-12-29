// The gfx12 8-bit integer WMMA on gfx11, for the owned int8 GEMM unit (i8a8.hip). Include bc_gfx11_compat.h first: this
// file builds on its lane exchange (bcg_from_lane, bcg_lane) and its accumulator move (bcg_acc_11_to_12).
//
// The integer forms have the same shape as the 16-bit ones one size down: gfx12 passes 8 bytes a lane (2 dwords), gfx11 the
// whole row of 16 bytes (4 dwords). The split of K between a lane and its partner follows the 16-bit fragments (lanes 0-15
// hold k 0-3 and 8-11, lanes 16-31 k 4-7 and 12-15). The int32 accumulator has the f32 one's layout, and adding the caller's
// accumulator afterwards is exact.
#ifndef BC_GFX11_I8_H
#define BC_GFX11_I8_H
#include "bc_gfx11_compat.h"

typedef int bcg_i2 __attribute__((ext_vector_type(2)));
typedef int bcg_i4 __attribute__((ext_vector_type(4)));
typedef int bcg_i8 __attribute__((ext_vector_type(8)));

// A or B, bytes: a gfx12 fragment (2 dwords) to the gfx11 row (4 dwords).
__device__ __forceinline__ bcg_i4 bcg_bytes_12_to_11(bcg_i2 own, unsigned lane) {
    const unsigned partner = lane ^ 16u;
    const bool hi = (lane >> 4) != 0;
    const int other0 = static_cast<int>(bcg_from_lane(partner, static_cast<unsigned>(own.x)));
    const int other1 = static_cast<int>(bcg_from_lane(partner, static_cast<unsigned>(own.y)));
    bcg_i4 row;
    row.x = hi ? other0 : own.x;   // k 0-3
    row.y = hi ? own.x : other0;   // k 4-7
    row.z = hi ? other1 : own.y;   // k 8-11
    row.w = hi ? own.y : other1;   // k 12-15
    return row;
}

__device__ __forceinline__ bcg_i8 bcg_acc_i32_11_to_12(bcg_i8 p, unsigned lane) {
    return __builtin_bit_cast(bcg_i8, bcg_acc_11_to_12(__builtin_bit_cast(bcg_v8f, p), lane));
}

// The sign flags are instruction immediates, so they are template arguments; every call site passes constants. `clamp` is
// false at every call site and is not implemented.
template <bool SA, bool SB, class A, class B, class C>
__device__ __forceinline__ bcg_i8 bcg_wmma_i32_16x16x16_iu8_w32_gfx12(A a, B b, C acc) {
    static_assert(sizeof(A) == 8 && sizeof(B) == 8 && sizeof(C) == 32, "gfx12 iu8 WMMA operands: 2 x 64 bits, 8 x i32");
    const unsigned lane = bcg_lane();
    const bcg_i4 a11 = bcg_bytes_12_to_11(__builtin_bit_cast(bcg_i2, a), lane);
    const bcg_i4 b11 = bcg_bytes_12_to_11(__builtin_bit_cast(bcg_i2, b), lane);
    const bcg_i8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    const bcg_i8 product = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(SA, a11, SB, b11, zero, false);
    return __builtin_bit_cast(bcg_i8, acc) + bcg_acc_i32_11_to_12(product, lane);
}

#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(sa, a, sb, b, c, clamp) \
    bcg_wmma_i32_16x16x16_iu8_w32_gfx12<(sa), (sb)>((a), (b), (c))
#endif

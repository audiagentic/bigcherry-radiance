// The gfx11 stand-ins libr3d-bc's HC read unit needs: the gfx12 instructions libr4d's r4d_hc_bf16.hip uses (fp8 pack conversions
// and dot, the split barrier, the 16-bit WMMA with gfx12 fragment layouts), supplied for RDNA3 so the unit's text is unchanged.
// Owned here, with no dependency on another component; the semantics are those of libr3's compatibility layer this was split from.
#ifndef BC_GFX11_COMPAT_H
#define BC_GFX11_COMPAT_H
#include <hip/hip_runtime.h>

#include <cstdint>

typedef float bcg_v2f __attribute__((ext_vector_type(2)));  // what v_cvt_pk_f32_fp8 returns

// One E4M3 code to f32: 1-4-3, bias 7, no infinity, S1111111 the only NaN (rad_plugin.h, rad_fp8e4m3_to_f32).
__device__ __forceinline__ float bcg_e4m3_to_f32(uint32_t b) {
    const uint32_t s = (b & 0x80u) << 24;
    const uint32_t e = (b >> 3) & 0xfu;
    uint32_t m = b & 0x7u;
    uint32_t u;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            // subnormal: m/8 * 2^-6; normalise the 3-bit mantissa
            const uint32_t sh = m >= 4u ? 1u : (m >= 2u ? 2u : 3u);
            m = (m << sh) & 0x7u;
            u = s | ((127u - 6u - sh) << 23) | (m << 20);
        }
    } else if (e == 0xfu && m == 0x7u) {
        u = s | 0x7fc00000u;
    } else {
        u = s | ((e - 7u + 127u) << 23) | (m << 20);
    }
    return __uint_as_float(u);
}

// f32 to one E4M3 code, round to nearest even. A NaN stays the NaN code. The instruction answers an out-of-range
// input with NaN and every caller clamps to +-448 first; here an out-of-range input saturates, which is what the
// reference conversion does (rad_plugin.h, rad_f32_to_fp8e4m3), so a clamped caller sees the same bytes.
__device__ __forceinline__ uint32_t bcg_f32_to_e4m3(float f) {
    const uint32_t u = __float_as_uint(f);
    const uint32_t s = (u >> 24) & 0x80u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return s | 0x7fu;
    if (a >= 0x43e00000u) return s | 0x7eu;  // >= 448
    const int e = static_cast<int>(a >> 23) - 127;
    uint32_t m = a & 0x7fffffu;
    if (e < -10) return s;
    if (e < -6) {  // subnormal code
        const uint32_t sh = static_cast<uint32_t>(-6 - e + 20);
        m |= 0x800000u;
        const uint32_t lo = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        const uint32_t half = 1u << (sh - 1u);
        if (lo > half || (lo == half && (q & 1u))) ++q;
        return s | q;
    }
    uint32_t q = m >> 20;
    const uint32_t lo = m & 0xfffffu;
    if (lo > 0x80000u || (lo == 0x80000u && (q & 1u))) ++q;
    int ee = e + 7;
    if (q == 0x8u) { q = 0; ++ee; }
    if (ee > 15 || (ee == 15 && q >= 7u)) return s | 0x7eu;
    return s | (static_cast<uint32_t>(ee) << 3) | q;
}

// v_cvt_pk_fp8_f32: x and y to two codes, x in the low byte, written into the low word of `old` (hi false) or the
// high word (hi true); the other word of `old` is kept.
__device__ __forceinline__ int bcg_cvt_pk_fp8_f32(float x, float y, int old, bool hi) {
    const uint32_t pair = bcg_f32_to_e4m3(x) | (bcg_f32_to_e4m3(y) << 8);
    const uint32_t keep = static_cast<uint32_t>(old);
    return static_cast<int>(hi ? ((keep & 0x0000ffffu) | (pair << 16)) : ((keep & 0xffff0000u) | pair));
}

// v_cvt_pk_f32_fp8: the two codes of the low word (hi false) or the high word (hi true) to two f32, low byte first.
__device__ __forceinline__ bcg_v2f bcg_cvt_pk_f32_fp8(int src, bool hi) {
    const uint32_t word = static_cast<uint32_t>(src) >> (hi ? 16 : 0);
    bcg_v2f out;
    out.x = bcg_e4m3_to_f32(word & 0xffu);
    out.y = bcg_e4m3_to_f32((word >> 8) & 0xffu);
    return out;
}

#define __builtin_amdgcn_cvt_pk_fp8_f32 bcg_cvt_pk_fp8_f32
#define __builtin_amdgcn_cvt_pk_f32_fp8 bcg_cvt_pk_f32_fp8

// v_dot4_f32_fp8_fp8 (gfx12, radiance 1.13.0's MXFP4 GEMV; LLVM has it for gfx11.7/gfx12, not gfx1100): the four
// E4M3 products of a and b, byte by byte, accumulated in f32 onto c in byte order, as the RDNA4 ISA's pseudocode
// describes. Finite E4M3 values and their products are exact in f32. Bit identity with the instruction (NaN and
// exceptional values included) is not yet measured against gfx1201.
__device__ __forceinline__ float bcg_dot4_f32_fp8_fp8(int a, int b, float c) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
        c = fmaf(bcg_e4m3_to_f32(((uint32_t)a >> (8 * i)) & 0xffu), bcg_e4m3_to_f32(((uint32_t)b >> (8 * i)) & 0xffu), c);
    return c;
}
#define __builtin_amdgcn_dot4_f32_fp8_fp8 bcg_dot4_f32_fp8_fp8

// ------------------------------------------------------------------ the workgroup barrier
//
// gfx12 splits the barrier into s_barrier_signal and s_barrier_wait. libr4d issues them as a pair on the workgroup
// barrier (-1), signal then wait, which is gfx11's one s_barrier (r4d_gemm_w4a8_prefill.hip). The signal becomes
// nothing and the wait becomes the barrier; a signal without its wait would be wrong and no unit has one.
#define __builtin_amdgcn_s_barrier_signal(id) ((void) 0)
#define __builtin_amdgcn_s_barrier_wait(id) __builtin_amdgcn_s_barrier()

// ------------------------------------------------------------------ WMMA, 16-bit floats
//
// libr4d builds gfx12 fragments and calls the gfx12 instruction. gfx11 has the instruction with other layouts
// (both probed on gfx1100 for BigCherry patch 1253, gated_delta_net_chunked_bf16_gfx11.cu):
//
//             gfx12                                        gfx11
//   A, B      8 elements a lane: row = lane & 15;          16 elements a lane: row = lane & 15, k = element;
//             lanes 0-15 hold k 0-3 and 8-11,              lanes 16-31 repeat lanes 0-15
//             lanes 16-31 hold k 4-7 and 12-15
//   C, D      column = lane & 15,                          column = lane & 15,
//             row = 8 * (lane >> 4) + element              row = 2 * element + (lane >> 4)
//
// The functions below take gfx12 fragments, exchange the missing half with the partner lane (lane ^ 16) through
// ds_bpermute, run the gfx11 instruction on a zero accumulator, bring the product back to the gfx12 layout and add
// the caller's accumulator in f32. That is 12 cross-lane moves a call: correct, not fast. The sum is rounded once
// more than the instruction rounds it (product, then add), so results agree with gfx12 to rounding, not bit for bit.

typedef unsigned bcg_u4 __attribute__((ext_vector_type(4)));
typedef unsigned bcg_u8 __attribute__((ext_vector_type(8)));
typedef float    bcg_v8f __attribute__((ext_vector_type(8)));
typedef __bf16   bcg_v8bf __attribute__((ext_vector_type(8)));
typedef __bf16   bcg_v16bf __attribute__((ext_vector_type(16)));
typedef __fp16   bcg_v8hf __attribute__((ext_vector_type(8)));
typedef _Float16 bcg_v16h __attribute__((ext_vector_type(16)));

// This thread's lane in its wave: threads fill waves in order of their flattened index.
__device__ __forceinline__ unsigned bcg_lane() {
    return (threadIdx.x + blockDim.x * (threadIdx.y + blockDim.y * threadIdx.z)) & 31u;
}

// The value `v` holds in lane `src`.
__device__ __forceinline__ unsigned bcg_from_lane(unsigned src, unsigned v) {
    return static_cast<unsigned>(__builtin_amdgcn_ds_bpermute(static_cast<int>(src << 2), static_cast<int>(v)));
}

__device__ __forceinline__ bcg_v8f bcg_mma16_f16(bcg_v16h a, bcg_v16h b, bcg_v8f acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
}
__device__ __forceinline__ bcg_v8f bcg_mma16_bf16(bcg_v16bf a, bcg_v16bf b, bcg_v8f acc) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
}


// A or B: a gfx12 fragment (4 dwords, 8 elements) to the gfx11 fragment (8 dwords, the whole row).
__device__ __forceinline__ bcg_u8 bcg_frag_12_to_11(bcg_u4 own, unsigned lane) {
    const unsigned partner = lane ^ 16u;
    const bool hi = (lane >> 4) != 0;
    bcg_u4 other;
    other.x = bcg_from_lane(partner, own.x);
    other.y = bcg_from_lane(partner, own.y);
    other.z = bcg_from_lane(partner, own.z);
    other.w = bcg_from_lane(partner, own.w);
    const bcg_u4 k_0_3_8_11 = hi ? other : own;
    const bcg_u4 k_4_7_12_15 = hi ? own : other;
    bcg_u8 row;
    row[0] = k_0_3_8_11.x;  row[1] = k_0_3_8_11.y;   // k 0-3
    row[2] = k_4_7_12_15.x; row[3] = k_4_7_12_15.y;  // k 4-7
    row[4] = k_0_3_8_11.z;  row[5] = k_0_3_8_11.w;   // k 8-11
    row[6] = k_4_7_12_15.z; row[7] = k_4_7_12_15.w;  // k 12-15
    return row;
}

// C or D: a gfx11 accumulator to the gfx12 layout.
__device__ __forceinline__ bcg_v8f bcg_acc_11_to_12(bcg_v8f p, unsigned lane) {
    const unsigned partner = lane ^ 16u;
    const bool hi = (lane >> 4) != 0;
    // A lower lane needs the partner's rows 1,3,5,7 (its elements 0-3); an upper lane the partner's rows
    // 8,10,12,14 (its elements 4-7). So an upper lane sends elements 0-3 and a lower lane elements 4-7.
    float got[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float send = hi ? p[i] : p[4 + i];
        got[i] = __uint_as_float(bcg_from_lane(partner, __float_as_uint(send)));
    }
    bcg_v8f out;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const int h = e >> 1;
        out[e] = hi ? ((e & 1) ? p[4 + h] : got[h])   // rows 8-15: even rows from the partner, odd rows own
                    : ((e & 1) ? got[h] : p[h]);      // rows 0-7:  even rows own, odd rows from the partner
    }
    return out;
}

// Templates on the operand types: libr4d passes the fragments as whichever 128-bit vector its unit built them in
// (bf16, fp16, shorts, dwords) and the accumulator as its own 8 x f32 typedef.
template <class A, class B, class C>
__device__ __forceinline__ bcg_v8f bcg_wmma_f32_16x16x16_bf16_w32_gfx12(A a, B b, C acc) {
    static_assert(sizeof(A) == 16 && sizeof(B) == 16 && sizeof(C) == 32, "gfx12 WMMA operands: 2 x 128 bits, 8 x f32");
    const bcg_v8f c = __builtin_bit_cast(bcg_v8f, acc);
    const unsigned lane = bcg_lane();
    const bcg_v16bf a11 = __builtin_bit_cast(bcg_v16bf, bcg_frag_12_to_11(__builtin_bit_cast(bcg_u4, a), lane));
    const bcg_v16bf b11 = __builtin_bit_cast(bcg_v16bf, bcg_frag_12_to_11(__builtin_bit_cast(bcg_u4, b), lane));
    const bcg_v8f zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    return c + bcg_acc_11_to_12(bcg_mma16_bf16(a11, b11, zero), lane);
}

template <class A, class B, class C>
__device__ __forceinline__ bcg_v8f bcg_wmma_f32_16x16x16_f16_w32_gfx12(A a, B b, C acc) {
    static_assert(sizeof(A) == 16 && sizeof(B) == 16 && sizeof(C) == 32, "gfx12 WMMA operands: 2 x 128 bits, 8 x f32");
    const bcg_v8f c = __builtin_bit_cast(bcg_v8f, acc);
    const unsigned lane = bcg_lane();
    const bcg_v16h a11 = __builtin_bit_cast(bcg_v16h, bcg_frag_12_to_11(__builtin_bit_cast(bcg_u4, a), lane));
    const bcg_v16h b11 = __builtin_bit_cast(bcg_v16h, bcg_frag_12_to_11(__builtin_bit_cast(bcg_u4, b), lane));
    const bcg_v8f zero = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    return c + bcg_acc_11_to_12(bcg_mma16_f16(a11, b11, zero), lane);
}

// ------------------------------------------------------------------ WMMA, 8-bit and 4-bit integers, and fp8
//
// The integer forms have the same shape one size down: gfx12 passes 8 bytes a lane (2 dwords), gfx11 the whole
// row of 16 bytes (4 dwords). The split of K between a lane and its partner is ASSUMED to follow the 16-bit
// fragments (lanes 0-15 hold k 0-3 and 8-11, lanes 16-31 k 4-7 and 12-15); no source states it for bytes, and
// rad-kbench decides: the integer sums are exact, so a wrong mapping fails every case rather than hiding.
// The gfx12 spellings the unit calls, mapped to the functions above.
#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 bcg_wmma_f32_16x16x16_bf16_w32_gfx12
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 bcg_wmma_f32_16x16x16_f16_w32_gfx12
// ------------------------------------------------------------------ the gfx12 transposed load
//
// global_load_tr_b128: every lane names 128 bits (8 x 16-bit) at its own address, and the instruction returns
// them transposed within each group of 8 lanes -- lane j of a group receives element j of each of the group's 8
// lanes, in lane order (libr4d r4d_common.h, load_tr_b128). gfx11 has no such load. Here each lane fetches the 8
// addresses of its group through ds_bpermute and reads its element from each: 16 cross-lane moves and 8 loads.
typedef short bcg_v8s __attribute__((ext_vector_type(8)));

__device__ __forceinline__ bcg_v8s bcg_global_load_tr_b128_v8i16(uint64_t address) {
    const unsigned lane = bcg_lane();
    const unsigned group = lane & ~7u, j = lane & 7u;
    const unsigned lo = static_cast<unsigned>(address), hi = static_cast<unsigned>(address >> 32);
    bcg_v8s out;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const uint64_t src = (static_cast<uint64_t>(bcg_from_lane(group + i, hi)) << 32) | bcg_from_lane(group + i, lo);
        out[i] = reinterpret_cast<const short*>(src)[j];
    }
    return out;
}

// The callers pass a global (address_space(1)) pointer, which only a C-style cast turns into an integer.
// The callers pass a global (address_space(1)) pointer, which only a C-style cast turns into an integer.
#define __builtin_amdgcn_global_load_tr_b128_v8i16(p) bcg_global_load_tr_b128_v8i16((uint64_t)(p))

#endif

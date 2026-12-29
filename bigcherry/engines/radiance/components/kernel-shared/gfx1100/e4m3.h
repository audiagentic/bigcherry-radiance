// E4M3 conversion on gfx1100. Preserve the rounding and packed word order of both paths.
#pragma once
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

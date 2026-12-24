// RCS29 S13: the r3_-named gfx11 helpers libr3's native E4M3 W4 form (components/libr3d-bc/native/r4d_moe.hip.rw) calls, beyond the ones
// bc_gfx11_attn.h supplies. The functions are libr3's r3_compat.h text, unchanged (tools/tests/release/test_moe_helper_rows_in_libr3d_bc.py);
// the types and the bf16 WMMA are the shim's bcg_ ones. Included only by the grouped MoE unit's wrapper, after bc_gfx11_compat.h.
#ifndef BC_MOE_NATIVE_H
#define BC_MOE_NATIVE_H

#include "bc_gfx11_attn.h"

typedef bcg_v16bf r3_v16bf;
typedef unsigned r3_u4u __attribute__((ext_vector_type(4), aligned(1)));

// D = A x B + C on gfx11 fragments, accumulator in the gfx11 layout.
__device__ __forceinline__ r3_v8f r3_wmma_bf16_native(r3_v16bf a, r3_v16bf b, r3_v8f acc) { return bcg_mma16_bf16(a, b, acc); }

constexpr float r3_fp8_f16_unscale = 65536.0f;

// One E4M3 code as the bf16 with the same value (exact: 3 mantissa bits, exponents inside bf16's range). Normal
// codes shift into place; the eight subnormal magnitudes m * 2^-9 come from a packed table. 0x7f / 0xff (NaN) are
// not special-cased: weights and activations never hold them.
__device__ __forceinline__ unsigned r3_e4m3_to_bf16_bits(unsigned code) {
    const unsigned mag = code & 0x7fu;
    const unsigned normal = (mag << 4) + (120u << 7);
    const unsigned long long sub = (mag & 4u) ? 0x3c603c403c203c00ull : 0x3bc03b803b000000ull;
    const unsigned subnormal = static_cast<unsigned>(sub >> ((mag & 3u) * 16)) & 0xffffu;
    return ((code & 0x80u) << 8) | (mag < 8u ? subnormal : normal);
}

// 16 E4M3 codes (four dwords, K ascending) as a gfx11 bf16 fragment.
__device__ __forceinline__ r3_v16bf r3_e4m3x16_to_bf16(r3_u4 codes) {
    r3_u8 out;
#pragma unroll
    for (int d = 0; d < 4; ++d) {
        const unsigned w = codes[d];
        out[2 * d] = r3_e4m3_to_bf16_bits(w & 0xffu) | (r3_e4m3_to_bf16_bits((w >> 8) & 0xffu) << 16);
        out[2 * d + 1] = r3_e4m3_to_bf16_bits((w >> 16) & 0xffu) | (r3_e4m3_to_bf16_bits(w >> 24) << 16);
    }
    return __builtin_bit_cast(r3_v16bf, out);
}

// 16 E4M3 codes at p (one fragment row, K ascending) as a gfx11 bf16 fragment.
__device__ __forceinline__ r3_v16bf r3_row16_e4m3_to_bf16(const unsigned char* p) {
    return r3_e4m3x16_to_bf16(r3_u4(*reinterpret_cast<const r3_u4u*>(p)));
}

// Four codes in a dword as four halves in two, K ascending.
__device__ __forceinline__ void r3_e4m3x4_to_f16(unsigned w, unsigned& a, unsigned& b) {
    const unsigned lo = (w & 0x01010101u) << 7;                           // each half's low byte
    const unsigned hi = (w & 0x80808080u) | ((w >> 1) & 0x3f3f3f3fu);     // and its high byte
    a = __builtin_amdgcn_perm(hi, lo, 0x05010400u);
    b = __builtin_amdgcn_perm(hi, lo, 0x07030602u);
}

// Row pitch in bytes of an operand staged in shared memory as halves, FK values a row. A fragment read is 16 lanes
// x 32 bytes over consecutive rows; 2 FK is a multiple of 128 bytes for every FK the kernel uses, so 32 more bytes
// step each row 8 words round the 32 banks and the read is four full bank cycles with no lane waiting on another.
template <unsigned FK>
__device__ __forceinline__ constexpr unsigned r3_fp8_f16_pitch() { return 2u * FK + 32u; }

// Stage 32 E4M3 codes (libr4d's Stage8: two uint4) as halves: four granules of 8 codes, granule i at K
// k0 + i * kstep of `row`. kstep is 8 for a row-major operand and 16 for a fragment-order one.
template <unsigned FK, class S>
__device__ __forceinline__ void r3_fp8_stage_f16(unsigned char* lds, unsigned row, unsigned k0, unsigned kstep,
                                                 const S& r) {
    typedef unsigned r3_u4h __attribute__((ext_vector_type(4), aligned(2)));
    const unsigned g[8] = {r.v.x, r.v.y, r.v.z, r.v.w, r.w.x, r.w.y, r.w.z, r.w.w};
    unsigned short* const base =
        reinterpret_cast<unsigned short*>(lds + static_cast<size_t>(row) * r3_fp8_f16_pitch<FK>()) + k0;
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        unsigned h0, h1, h2, h3;
        r3_e4m3x4_to_f16(g[2 * i], h0, h1);
        r3_e4m3x4_to_f16(g[2 * i + 1], h2, h3);
        const r3_u4 out = {h0, h1, h2, h3};
        *reinterpret_cast<r3_u4h*>(base + i * kstep) = out;
    }
}

// The gfx11 fragment of rows row0 .. row0 + 15 at K k0 .. k0 + 15, out of an operand staged as halves.
template <unsigned FK>
__device__ __forceinline__ r3_v16h r3_fp8_frag_f16(const unsigned char* lds, unsigned row0, unsigned k0,
                                                   unsigned lane) {
    typedef unsigned r3_u8u __attribute__((ext_vector_type(8), aligned(2)));
    const unsigned short* const p = reinterpret_cast<const unsigned short*>(
                                        lds + static_cast<size_t>(row0 + (lane & 15u)) * r3_fp8_f16_pitch<FK>()) + k0;
    return __builtin_bit_cast(r3_v16h, *reinterpret_cast<const r3_u8u*>(p));
}

// 16 codes in four dwords, K ascending, as a gfx11 half fragment.
__device__ __forceinline__ r3_v16h r3_e4m3x16_to_f16(unsigned w0, unsigned w1, unsigned w2, unsigned w3) {
    r3_u8 out;
    unsigned a, b;
    r3_e4m3x4_to_f16(w0, a, b); out[0] = a; out[1] = b;
    r3_e4m3x4_to_f16(w1, a, b); out[2] = a; out[3] = b;
    r3_e4m3x4_to_f16(w2, a, b); out[4] = a; out[5] = b;
    r3_e4m3x4_to_f16(w3, a, b); out[6] = a; out[7] = b;
    return __builtin_bit_cast(r3_v16h, out);
}

// The same fragment out of an operand staged as E4M3 bytes at `pitch` bytes a row: 16 codes read and widened here.
__device__ __forceinline__ r3_v16h r3_fp8_frag_bytes(const unsigned char* lds, unsigned pitch, unsigned row0,
                                                     unsigned k0, unsigned lane) {
    const r3_u4u c = *reinterpret_cast<const r3_u4u*>(lds + static_cast<size_t>(row0 + (lane & 15u)) * pitch + k0);
    return r3_e4m3x16_to_f16(c[0], c[1], c[2], c[3]);
}

#endif

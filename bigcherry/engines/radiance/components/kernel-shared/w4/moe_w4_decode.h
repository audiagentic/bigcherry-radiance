#pragma once

// E4M3 and w4nl level decode shared by the helper's lane GEMVs and libr2's W4 rows.
#include <hip/hip_runtime.h>

#include <cstdint>

namespace r3_moe_gpu {

__device__ __forceinline__ float gemv_e4m3(uint8_t v) {
    const uint32_t s = v >> 7, e = (v >> 3) & 15u, m = v & 7u;
    float f = e ? __uint_as_float(((e + 120u) << 23) | (m << 20)) : (float)m * 0x1p-9f;
    return s ? -f : f;
}

__constant__ float kGemvW4nl[16] = { 1.125f, 3.25f, 5.5f, 8.0f, 11.0f, 14.0f, 18.0f, 22.0f,
                                     -1.125f, -3.25f, -5.5f, -8.0f, -11.0f, -14.0f, -18.0f, -22.0f };

typedef _Float16 h2v __attribute__((ext_vector_type(2)));
__device__ __forceinline__ void w4nl_to_h2x2(uint32_t nib, h2v* p01, h2v* p23) {   /* four codes, one a byte (bits 0..3) */
    /* f16 of the levels 1.125 3.25 5.5 8 11 14 18 22: low bytes 80 80 80 00 80 00 80 80, high bytes 3C 42 45 48 49 4B 4C 4D */
    const uint32_t idx = nib & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0x80800080u, 0x00808080u, idx);   /* selector s < 4 reads src1, 4..7 src0 */
    const uint32_t hi = __builtin_amdgcn_perm(0x4D4C4B49u, 0x4845423Cu, idx);
    const uint32_t sg = __builtin_amdgcn_perm(0u, nib & 0x08080808u, 0x010C000Cu) << 4;   /* sign bits 3 -> 15 and 31 */
    const uint32_t sg2 = __builtin_amdgcn_perm(0u, nib & 0x08080808u, 0x030C020Cu) << 4;
    *p01 = __builtin_bit_cast(h2v, __builtin_amdgcn_perm(hi, lo, 0x05010400u) | sg);
    *p23 = __builtin_bit_cast(h2v, __builtin_amdgcn_perm(hi, lo, 0x07030602u) | sg2);
}

}  // namespace r3_moe_gpu

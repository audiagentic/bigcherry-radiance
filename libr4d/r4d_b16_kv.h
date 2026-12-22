/* Resident hybrid KV byte positions and shared store codecs. */
#pragma once

#include "rad_builder.h"
#include "r4d_common.h"

template<RadKVLayout Layout> struct R4dKvBytes {
    static constexpr int row16 = 0, value16 = 0, value_scale16 = 0, group = 32;
};
#define R4D_KV_BYTES(id, number, name, row, value, ks, vs, scale_group) \
    template<> struct R4dKvBytes<RAD_KVQ_##id> { \
        static constexpr int row16 = row, value16 = value, value_scale16 = vs, group = scale_group; \
    };
RAD_KV_LAYOUTS(R4D_KV_BYTES)
#undef R4D_KV_BYTES

constexpr bool r4d_b16_layout(RadKVLayout layout) {
    return layout == RAD_KVQ_B16I8;
}

/* v1.17 B16I8 quantization. Positive scales round upward to FP16 and stay
 * between 2^-14 and 515.5. fmaxf ignores NaNs in the maximum; the code clamp
 * maps a NaN to -127 when its group has a scale and to 0 otherwise. */
__device__ __forceinline__ uint32_t r4d_b16_scale_bits(float amax) {
    const _Float16 rn = (_Float16)fminf(amax / 127.0f, 515.5f);
    uint32_t b = (uint32_t)__builtin_bit_cast(uint16_t, rn);
    b += ((float)rn * 127.0f < amax) ? 1u : 0u;
    b = b < 0x0400u ? 0x0400u : b > 0x6007u ? 0x6007u : b;
    return amax > 0.0f ? b : 0u;
}

__device__ __forceinline__ uint32_t r4d_b16_i8_code(float v, float scale) {
    const float r = scale > 0.0f ? rintf(v / scale) : 0.0f;
    return (uint32_t)(int)fminf(fmaxf(r, -127.0f), 127.0f) & 0xffu;
}

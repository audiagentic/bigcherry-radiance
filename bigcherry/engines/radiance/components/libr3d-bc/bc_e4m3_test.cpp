// Host check: bc_e4m3_to_f32 equals the compat header's reference conversion on every code but the NaN codes.
#include <cmath>
#include <cstdio>
#include <cstring>
#include "bc_e4m3.h"

static float ref(uint32_t b) {   // bc_gfx11_compat.h bcg_e4m3_to_f32, verbatim
    const uint32_t s = (b & 0x80u) << 24, e = (b >> 3) & 0xfu;
    uint32_t m = b & 0x7u, u;
    if (e == 0u) {
        if (m == 0u) u = s;
        else { const uint32_t sh = m >= 4u ? 1u : (m >= 2u ? 2u : 3u); m = (m << sh) & 0x7u; u = s | ((127u - 6u - sh) << 23) | (m << 20); }
    } else if (e == 0xfu && m == 0x7u) u = s | 0x7fc00000u;
    else u = s | ((e - 7u + 127u) << 23) | (m << 20);
    float f; std::memcpy(&f, &u, 4); return f;
}
int main() {
    int bad = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        const float a = ref(b), c = bc_e4m3_to_f32(b);
        if ((b & 0x7fu) == 0x7fu) continue;   // the NaN code reads as +-480 here (see bc_e4m3.h)
        uint32_t ua, uc; std::memcpy(&ua, &a, 4); std::memcpy(&uc, &c, 4);
        if (ua != uc) { std::printf("code %u: ref %08x got %08x\n", b, ua, uc); ++bad; }
    }
    std::printf("%s (%d mismatches of 254)\n", bad ? "FAIL" : "ok", bad);
    return bad != 0;
}

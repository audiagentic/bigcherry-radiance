// RCS29 S08a: the r3_-named gfx11 helpers that patch rad0056's attention headers (bc_b16_prefill_impl.h, bc_b16_decode_impl.h; their native
// forms, folded in from libr3's rewrite by #2370) call. The names are fixed by those headers; each is the shim's bcg_ primitive (bc_gfx11_compat.h)
// or, where the shim has none, the same few lines libr3's r3_compat.h carries (r3_pair8_f16_native, r3_ld16_f16). Included only by the paged
// attention unit's wrapper, after bc_gfx11_compat.h. A unit that includes libr3's r3_compat.h instead gets these names from there.
#ifndef BC_GFX11_ATTN_H
#define BC_GFX11_ATTN_H

typedef bcg_u4  r3_u4;
typedef bcg_u8  r3_u8;
typedef bcg_v8f r3_v8f;
typedef bcg_v16h r3_v16h;

__device__ __forceinline__ r3_u8 r3_frag_12_to_11(r3_u4 own, unsigned lane) { return bcg_frag_12_to_11(own, lane); }

// D = A x B + C on gfx11 half fragments, accumulator in the gfx11 layout.
__device__ __forceinline__ r3_v8f r3_wmma_f16_native(r3_v16h a, r3_v16h b, r3_v8f acc) { return bcg_mma16_f16(a, b, acc); }

// A gfx11-layout accumulator to the gfx12 layout the kernel's epilogue reads.
template <class C>
__device__ __forceinline__ r3_v8f r3_acc_native_to_gfx12(C acc) {
    static_assert(sizeof(C) == 32, "accumulator: 8 x f32");
    return bcg_acc_11_to_12(__builtin_bit_cast(bcg_v8f, acc), bcg_lane());
}

// Full 16-half row used by native gfx11 attention forms. `aligned(2)` is deliberate: Radiance's LDS row pitches are not all 32-byte aligned, while
// gfx11 WMMA only requires the values in registers to have the full-row layout.
__device__ __forceinline__ r3_v16h r3_ld16_f16(const unsigned short* p) {
    typedef unsigned r3_u8h __attribute__((ext_vector_type(8), aligned(2)));
    return __builtin_bit_cast(r3_v16h, *reinterpret_cast<const r3_u8h*>(p));
}

// A native attention QK leaves a lane-pair holding alternating keys: lower-half lanes own 0,2,...,14 and upper-half lanes own 1,3,...,15. Rebuild the
// 16-value P row once before PV rather than translating both operands around every WMMA.
__device__ __forceinline__ r3_v16h r3_pair8_f16_native(r3_u4 own, unsigned lane) {
    r3_u4 other;
    const unsigned partner = lane ^ 16u;
    other.x = bcg_from_lane(partner, own.x);
    other.y = bcg_from_lane(partner, own.y);
    other.z = bcg_from_lane(partner, own.z);
    other.w = bcg_from_lane(partner, own.w);
    const bool hi = (lane >> 4) != 0;
    r3_u8 row;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        const unsigned sh = (unsigned)(e & 1) * 16u;
        const unsigned a = (own[e >> 1] >> sh) & 0xffffu;
        const unsigned b = (other[e >> 1] >> sh) & 0xffffu;
        const unsigned even = hi ? b : a;
        const unsigned odd  = hi ? a : b;
        row[e] = even | (odd << 16);
    }
    return __builtin_bit_cast(r3_v16h, row);
}

// The order the gfx12 -> gfx11 operand conversion gives a CONTIG fragment (keys or dims 0-3, 8-11, 4-7, 12-15). Dword moves only.
__device__ __forceinline__ r3_v16h r3_perm16(r3_v16h x) {
    const r3_u8 w = __builtin_bit_cast(r3_u8, x);
    return __builtin_bit_cast(r3_v16h, r3_u8{w[0], w[1], w[4], w[5], w[2], w[3], w[6], w[7]});
}

#endif

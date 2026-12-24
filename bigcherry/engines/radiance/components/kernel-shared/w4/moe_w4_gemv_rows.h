// The W4NL64 streaming Gemv form shared by the owned moe_gemm_q rows.
// r2_w4_rows_contract admits the operands and chooses the card's M band.
// The kernel selector below is shared by the plugin launcher and lab harnesses.
#pragma once

#include <array>
#include <utility>

#include <hip/hip_runtime.h>

#include "moe_w4_decode.h"

namespace r3_moe_gpu {

/* One block a (routed row, 64 outputs) over the same operands and stored weights as the many-row kernels, so its output is bit for bit the
 * helper's. */
/* E4M3 to f32 without a branch (RAD14): the seven magnitude bits placed in the float's exponent and mantissa fields read as 2^(e-127) (1+m/8) for a
 * normal code and as the denormal (m/8) 2^-126 for e = 0; times 2^120 both become the code's value (bias 7, subnormal m 2^-9). The sign moves to bit 31. */
__device__ __forceinline__ float w4_gemv_e4m3_fast(uint32_t b) {
    return __uint_as_float(((b << 20) & 0x07F00000u) | ((b << 24) & 0x80000000u)) * 0x1p120f;
}
constexpr uint32_t kRowsGemvTile = 64;        /* outputs a block */
constexpr uint32_t kRowsGemvThreads = 256;
constexpr uint32_t kRowsGemvGroup = 128;     /* one activation scale */
constexpr uint32_t kRowsGemvCodes = 32;      /* one uint4 of W4 */
constexpr uint32_t kRowsGemvLoads = 4;       /* prefetched uint4s per lane */

// All plugin targets use wave32. Size the host table for one prefetch batch
// on the narrowest RDNA wave. The device folds its own warpSize below.
constexpr uint32_t kRowsGemvMinWave = 32;
constexpr uint32_t kRowsGemvMaxK = kRowsGemvLoads * kRowsGemvCodes * kRowsGemvMinWave;

__host__ __device__ constexpr uint32_t rows_gemv_rounds(uint32_t k, uint32_t wave) {
    return (k / kRowsGemvCodes + wave - 1u) / wave;
}

/* PACKED-FP16 W4 DECODE GEMV (RAD14, Flash-Next). lane_moe_gemv<TOKEN> rebuilt: one block a (routed
 * row, 64 outputs), one wave an output, sixteen-byte weight loads (32 codes) four in flight a lane, and the dot product on v_dot2_f32_f16.
 * A nonlinear level (1.125 .. 22) and an E4M3 activation are both exact in f16 and so is their product, so nothing rounds before the f32
 * accumulation; the per-64 E4M3 weight scale (times 2^-13) and the activation's per-128 scale are applied to each 32-element partial sum.
 * The level lookup is two byte permutes over the f16 table held in registers, not a per-lane load from a constant table.
 * The weight layout is the relayout's (moew4_permute): in a dword, byte b holds element b in its low nibble and element b+4 in its high
 * nibble, so a dword is elements 0..7 and the low nibbles are 0..3. The activation row is staged as f16 in element order, so a dword's
 * eight activations are one sixteen-byte LDS read. Each admitted K spans whole activation groups. */
// A nonzero K fixes both classes. Wave zero can publish the expert's
// pointers while the other waves stage the row. K=0 reads class geometry
// after lookup and walks as many prefetch batches as the row requires.
template <bool TOKEN, uint32_t StaticK>
__global__ __launch_bounds__(kRowsGemvThreads) void lane_moe_rows_w4_gemv(
    const uint8_t* aq, const float* as, const int32_t* sorted, const int32_t* off, uint32_t top_k,
    void* const* code0, void* const* scale0, void* const* code1, void* const* scale1,
    uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1, uint32_t a_stride, uint32_t out_stride, uint16_t* out,
    uint32_t part_pitch, uint32_t n_expert) {
    // The helper's kernel this one replaces was built with the toolchain default, which contracts a multiply and an add into an FMA. The plugins that carry this kernel as an owned row build with
    // -ffp-contract=off (rad_hipify), which would round the epilogue differently: a bf16 output a unit in the last place away on a few elements. The pragma keeps the kernel's own arithmetic what it
    // was whatever the including library's flag is; tools/tests/release/test_w4_gemv_contract_isa.py compares the code with and without the flag.
#pragma clang fp contract(fast)
    static_assert(StaticK % kRowsGemvGroup == 0 && StaticK <= kRowsGemvMaxK);
    constexpr bool fixed = StaticK != 0;
    /* Blocks are dispatched in linear order, x fastest. Taking the grid as (row, tile) with the row slowest puts every block of a routed
     * row ahead of every block of an unrouted one, so a pass recorded at a larger row capacity than the step's live rows runs its live work
     * first instead of behind one dead block per row slot for each earlier column tile. Same blocks, same arithmetic, a different map. */
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x, tiles = gridDim.y;
    const uint32_t r = lin / tiles, tile = lin - r * tiles;
    if (r >= (uint32_t)off[n_expert]) {
        /* A slot no route filled. With one output width this kernel writes the op's zero rows itself (finish_zero_fill
         * launches nothing then): a decode step pays no second dispatch for them. */
        const uint32_t n = tile * kRowsGemvTile + threadIdx.x;
        if (n0 == n1 && threadIdx.x < kRowsGemvTile && n < n0) out[(uint64_t)r * out_stride + n] = 0u;
        return;
    }
    extern __shared__ __align__(16) unsigned char gemv_lds[];
    __shared__ uint32_t sh_e;
    __shared__ const uint8_t *sh_codes, *sh_scales;
    if (threadIdx.x == 0) {
        uint32_t lo = 0, hi = n_expert;
        while (hi - lo > 1) { const uint32_t mid = (lo + hi) / 2; if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid; }
        if constexpr (fixed) {
            const uint32_t ix = lo >> 1;
            sh_codes = static_cast<const uint8_t*>((lo & 1u) ? code1[ix] : code0[ix]);
            sh_scales = static_cast<const uint8_t*>((lo & 1u) ? scale1[ix] : scale0[ix]);
        } else {
            sh_e = lo;
        }
    }
    if constexpr (!fixed) __syncthreads();
    const uint32_t e = fixed ? 0 : sh_e, cls = e & 1u, ix = e >> 1;
    const uint32_t N = cls ? n1 : n0, K = fixed ? StaticK : (cls ? k1 : k0);
    const uint32_t n_base = tile * kRowsGemvTile;
    if (n_base >= N || (K & 63u)) return;
    uint16_t* a = reinterpret_cast<uint16_t*>(gemv_lds);
    float* asc = reinterpret_cast<float*>(gemv_lds + (uint64_t)K * sizeof(uint16_t));
    const uint32_t reserved = fixed ? warpSize : 0;
    if (threadIdx.x >= reserved) {
        const uint32_t first = threadIdx.x - reserved;
        const uint32_t stride = kRowsGemvThreads - reserved;
        const uint32_t arow = TOKEN ? (uint32_t)sorted[r] / top_k : r;
        const uint8_t* ar = aq + (uint64_t)arow * a_stride;
        const float* asr = as + (uint64_t)arow * (a_stride / kRowsGemvGroup);
        auto stage = [&](uint32_t k) {
            const uint32_t h = (((uint32_t)ar[k] & 0x7Fu) << 7) | (((uint32_t)ar[k] & 0x80u) << 8);
            a[k] = __builtin_bit_cast(uint16_t, (_Float16)(__builtin_bit_cast(_Float16, (uint16_t)h) * (_Float16)256.0f));
        };
        if constexpr (fixed) {
#pragma unroll
            for (uint32_t base = 0; base < K; base += stride) {
                if (base + stride <= K || base + first < K) stage(base + first);
            }
        } else {
            for (uint32_t k = first; k < K; k += blockDim.x) stage(k);
        }
        for (uint32_t g = first; g < K / kRowsGemvGroup; g += fixed ? stride : blockDim.x) asc[g] = asr[g];
    }
    __syncthreads();

    const uint8_t* codes = fixed ? sh_codes : static_cast<const uint8_t*>(cls ? code1[ix] : code0[ix]);
    const uint8_t* scales = fixed ? sh_scales : static_cast<const uint8_t*>(cls ? scale1[ix] : scale0[ix]);
    if (!codes || !scales) return;
    const uint32_t lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, waves = blockDim.x / warpSize;
    const uint32_t k32 = K / kRowsGemvCodes;
    const uint32_t batch = fixed ? rows_gemv_rounds(StaticK, warpSize) : kRowsGemvLoads;
    const uint4* a4 = reinterpret_cast<const uint4*>(a);   /* eight f16 activations a uint4 */
    for (uint32_t j = wave; j < kRowsGemvTile; j += waves) {
        const uint32_t n = n_base + j;
        if (n >= N) break;
        const uint4* crow = reinterpret_cast<const uint4*>(codes + (uint64_t)n * (K / 2u));
        const uint8_t* srow = scales + (uint64_t)n * (K / 64u);
        float acc = 0.0f;
        for (uint32_t d0 = lane; d0 < k32; d0 += kRowsGemvLoads * warpSize) {
            uint4 v[kRowsGemvLoads];
#pragma unroll
            for (uint32_t u = 0; u < batch; ++u) {
                const uint32_t d = d0 + u * warpSize;
                v[u] = d < k32 ? crow[d] : make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (uint32_t u = 0; u < batch; ++u) {
                const uint32_t d = d0 + u * warpSize;
                if (d >= k32) break;
                // Keep the prefetched weights in flight, but limit live decode
                // temporaries to one round. This constrains scheduling only.
                if (fixed && u != 0) __builtin_amdgcn_sched_barrier(0);
                const uint32_t ws[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
                float part = 0.0f;
#pragma unroll
                for (uint32_t q = 0; q < 4; ++q) {        /* dword q: elements 32d + 8q .. +7 */
                    const uint4 x = a4[4u * d + q];       /* activations e0..e7 as four half2 */
                    h2v w01, w23, w45, w67;
                    w4nl_to_h2x2(ws[q] & 0x0F0F0F0Fu, &w01, &w23);
                    w4nl_to_h2x2((ws[q] >> 4) & 0x0F0F0F0Fu, &w45, &w67);
                    part = __builtin_amdgcn_fdot2(w01, __builtin_bit_cast(h2v, x.x), part, false);
                    part = __builtin_amdgcn_fdot2(w23, __builtin_bit_cast(h2v, x.y), part, false);
                    part = __builtin_amdgcn_fdot2(w45, __builtin_bit_cast(h2v, x.z), part, false);
                    part = __builtin_amdgcn_fdot2(w67, __builtin_bit_cast(h2v, x.w), part, false);
                }
                acc += part * (w4_gemv_e4m3_fast(srow[(kRowsGemvCodes * d) / 64u]) * asc[(kRowsGemvCodes * d) / kRowsGemvGroup]);
            }
        }
        for (uint32_t o = warpSize / 2; o; o >>= 1) acc += __shfl_down(acc, o);
        if (lane == 0) {
            uint32_t u = __float_as_uint(acc * 0x1p-13f);
            u += 0x7fffu + ((u >> 16) & 1u);
            const uint32_t col = TOKEN && part_pitch && n >= N / 2 ? n - N / 2 + part_pitch : n;
            out[(uint64_t)r * out_stride + col] = (uint16_t)(u >> 16);
        }
    }
}

// One entry per complete activation group that fits in a single batch.
// Entry zero is the general kernel. Different class widths require lookup
// before staging, even when their maximum dimensions fit the table.
template <bool TOKEN, uint32_t... Groups>
constexpr auto rows_gemv_kernels(std::integer_sequence<uint32_t, Groups...>) {
    return std::array{lane_moe_rows_w4_gemv<TOKEN, Groups * kRowsGemvGroup>...};
}

template <bool TOKEN>
constexpr auto select_rows_gemv(uint32_t n0, uint32_t n1, uint32_t k0, uint32_t k1) {
    using Groups = std::make_integer_sequence<uint32_t, 1 + kRowsGemvMaxK / kRowsGemvGroup>;
    constexpr auto kernels = rows_gemv_kernels<TOKEN>(Groups{});
    const bool fixed = n0 == n1 && k0 == k1 && k0 <= kRowsGemvMaxK && k0 % kRowsGemvGroup == 0;
    return kernels[fixed ? k0 / kRowsGemvGroup : 0];
}

/* The op's zero fill around the row kernels: the columns a narrower class leaves unwritten, and the rows past the routed count. */
constexpr uint32_t kZeroRows = 16;

__global__ __launch_bounds__(256) void r2_w4_zero_fill(const int32_t* off, uint32_t n_expert, uint32_t n0, uint32_t n1,
                                                       uint32_t parts, uint32_t out_stride, uint32_t out_rows, uint16_t* out) {
    const uint32_t nmax = n0 > n1 ? n0 : n1, routed = (uint32_t)off[n_expert];
    const uint32_t first = blockIdx.x * kZeroRows, end = first + kZeroRows < out_rows ? first + kZeroRows : out_rows;
    for (uint32_t r = first; r < end; ++r) {
        uint32_t pitch = nmax, from = 0u;   /* zero [p * pitch + from, (p + 1) * pitch) of every part p */
        if (r < routed) {
            if (n0 == n1) continue;
            uint32_t lo = 0, hi = n_expert;
            while (hi - lo > 1u) {
                const uint32_t mid = (lo + hi) / 2u;
                if ((uint32_t)off[mid] <= r) lo = mid; else hi = mid;
            }
            pitch = nmax / parts;
            from = ((lo & 1u) ? n1 : n0) / parts;
        }
        uint16_t* row = out + (uint64_t)r * out_stride;
        for (uint32_t base = from; base < nmax; base += pitch)
            for (uint32_t col = base + threadIdx.x; col < base + pitch - from; col += blockDim.x) row[col] = 0u;
    }
}

}  // namespace r3_moe_gpu

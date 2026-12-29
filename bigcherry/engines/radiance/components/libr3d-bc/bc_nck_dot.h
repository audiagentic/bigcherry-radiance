// Included inside the anonymous namespace of the gfx1100 Nano MXFP4 wrapper.
// Small steps leave most of each expert's 16-row matrix tile empty. Instead,
// assign L lanes to one output, one 32-value scale group per lane per pass.
// Keep E2M1 packed in memory. Each magnitude fits in the high byte of a half.
// Re-bias normal E4M3 codes into FP16. A table handles magnitudes 0..7
// exactly, avoiding subnormal FP16 operands in the dot product.
#include "nck_limits.h"
namespace nck_dot {
using HalfPair = _Float16 __attribute__((ext_vector_type(2)));
template <bool shift>
__device__ __forceinline__ float two(unsigned a, unsigned w, float sum) {
  unsigned b =
      __builtin_amdgcn_perm(a, a, 0x0c010c00u + (shift ? 0x00020002u : 0));
  const unsigned m = b & 0x007f007fu;
  // Adding 120 sets bit 7 iff the magnitude is at least 8. Expand it
  // through bit 15 of each half. Subnormal codes denote 0..7 times 2^-9.
  const unsigned normal = ((m + 0x00780078u) & 0x00800080u) * 511u;
  const unsigned tiny =
      __builtin_amdgcn_perm(0x23222120u, 0x1e1c1800u, m & 0x00070007u);
  const unsigned f = ((b & 0x00800080u) << 8) |
                     (normal & ((m << 7) + 0x20002000u)) |
                     (~normal & (tiny << 8) & 0xff00ff00u);
  unsigned h =
      __builtin_amdgcn_perm(w, w, 0x010c000cu + (shift ? 0x02000200u : 0));
  return __builtin_amdgcn_fdot2(__builtin_bit_cast(HalfPair, f),
                                __builtin_bit_cast(HalfPair, h), sum, false);
}
template <int K, int L, bool F>
__global__ __launch_bounds__(256) void dot_decode(
    const uint8_t *aq, const float *as, const void *w0, const void *s0,
    const void *w1, const void *s1, const int *sorted, const int *off, void *y,
    float *qs, MxMeta m) {
  constexpr int C = 256 / L;
  int r = blockIdx.y, tid = threadIdx.x, lane = tid % L,
      n = blockIdx.x * C + tid / L;
  bool valid = r < off[m.experts] && sorted[r] >= 0 &&
               (m.sorted_a || sorted[r] / 10 < m.Arows);
  float sum = 0;
  if (valid) {
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (off[mid] <= r)
        lo = mid;
      else
        hi = mid;
    }
    int cls = lo & 1;
    auto w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2) + (long)n * m.wrow[cls];
    auto e = entry(cls ? s1 : s0, m.sstep[cls], lo / 2) + (long)n * m.srow[cls];
    int ar = m.sorted_a ? r : sorted[r] / 10;
    auto a = aq + (long)ar * m.ar;
    auto sc = as + (long)ar * m.asr;
#pragma unroll 1
    for (int i = lane; i < K / 32; i += L) {
      auto bits = mx_ldg16(w + i * 16);
      auto a0 = mx_ldg16(a + i * 32), a1 = mx_ldg16(a + i * 32 + 16);
      unsigned exp = e[i];
      float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                    : exp      ? (exp << 23)
                                               : 0x00400000u);
      float group = 0;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        unsigned x, z;
        r4d_mxfp4_unpack8_t(bits[j], 0x3e3c3800u, 0x46444240u, &x, &z);
        unsigned l = j < 2 ? a0[(j & 1) * 2] : a1[(j & 1) * 2];
        unsigned h = j < 2 ? a0[(j & 1) * 2 + 1] : a1[(j & 1) * 2 + 1];
        group = two<0>(l, x, group);
        group = two<1>(l, x, group);
        group = two<0>(h, z, group);
        group = two<1>(h, z, group);
      }
      sum += group * sc[i] * scale;
    }
#pragma unroll
    for (int i = L / 2; i; i >>= 1)
      sum += __shfl_xor(sum, i, L);
  }
  if constexpr (!F) {
    if (!lane)
      ((uint16_t *)y)[r * m.yr + n] = bf16_hi_rne(sum) >> 16;
  } else {
    static_assert(C == 32);
    __shared__ float vals[32];
    if (!lane) {
      vals[tid / L] = mx_relu2c_f32(sum, m.limit, m.inv_limit, m.relu2_round);
    }
    __syncthreads();
    if (tid < 8) {
      float v[4], am = 0;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] = vals[tid * 4 + i];
        am = fmaxf(am, v[i]);
      }
#pragma unroll
      for (int i = 4; i; i >>= 1)
        am = fmaxf(am, __shfl_xor(am, i, 8));
      float sc = am > 0 ? mx_ue8m0_ceil(am * (1.f / 448.f)) : 1.f;
      if (!tid)
        qs[r * m.qsr + blockIdx.x] = sc;
      ((unsigned *)((uint8_t *)y + r * m.yr))[blockIdx.x * 8 + tid] =
          q8_pack4<false>(v[0], v[1], v[2], v[3], mx_ue8m0_inv(sc));
    }
  }
}

// Each lane reuses one activation group across independent output columns.
// Keep the reductions inside each column in exactly the original order.
constexpr int up_outputs = 8;
// NCK26 cold replay crossed over near 40 local rows. Estimate the share
// from the graph, without a device read of the live sorted offsets.
constexpr int wide_min_rows = 40;
constexpr bool use_wide(int routes, int local, int64_t total) {
  return local > 0 && total >= local &&
         int64_t(routes) * local / total >= wide_min_rows;
}
template <int K, int L>
__global__ __launch_bounds__(256) void dot_decode_wide(
    const uint8_t *aq, const float *as, const void *w0, const void *s0,
    const void *w1, const void *s1, const int *sorted, const int *off, void *y,
    float *qs, MxMeta m) {
  constexpr int M = up_outputs;
  constexpr int C = 256 / L;
  static_assert(C == 32 && 8 * M <= 256);
  int r = blockIdx.y, tid = threadIdx.x, lane = tid % L,
      n = blockIdx.x * C * M + tid / L;
  bool valid = r < off[m.experts] && sorted[r] >= 0 &&
               (m.sorted_a || sorted[r] / 10 < m.Arows);
  float sums[M] = {};
  if (valid) {
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (off[mid] <= r)
        lo = mid;
      else
        hi = mid;
    }
    int cls = lo & 1;
    auto w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2) + (long)n * m.wrow[cls];
    auto e = entry(cls ? s1 : s0, m.sstep[cls], lo / 2) + (long)n * m.srow[cls];
    int ar = m.sorted_a ? r : sorted[r] / 10;
    auto a = aq + (long)ar * m.ar;
    auto sc = as + (long)ar * m.asr;
#pragma unroll 1
    for (int i = lane; i < K / 32; i += L) {
      auto a0 = mx_ldg16(a + i * 32), a1 = mx_ldg16(a + i * 32 + 16);
      // Issue the independent weight reads together before consuming any.
      decltype(mx_ldg16(w)) packed[M];
      unsigned exponents[M];
#pragma unroll
      for (int u = 0; u < M; ++u) {
        packed[u] = mx_ldg16(w + (long)u * C * m.wrow[cls] + i * 16);
        exponents[u] = e[(long)u * C * m.srow[cls] + i];
      }
      // Keep the scheduler from sinking later reads behind the first dot.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int u = 0; u < M; ++u) {
        auto bits = packed[u];
        unsigned exp = exponents[u];
        float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                      : exp      ? (exp << 23)
                                                 : 0x00400000u);
        float group = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          unsigned x, z;
          r4d_mxfp4_unpack8_t(bits[j], 0x3e3c3800u, 0x46444240u, &x, &z);
          unsigned l = j < 2 ? a0[(j & 1) * 2] : a1[(j & 1) * 2];
          unsigned h = j < 2 ? a0[(j & 1) * 2 + 1] : a1[(j & 1) * 2 + 1];
          group = two<0>(l, x, group);
          group = two<1>(l, x, group);
          group = two<0>(h, z, group);
          group = two<1>(h, z, group);
        }
        sums[u] += group * sc[i] * scale;
      }
    }
#pragma unroll
    for (int u = 0; u < M; u++)
#pragma unroll
      for (int i = L / 2; i; i >>= 1)
        sums[u] += __shfl_xor(sums[u], i, L);
  }
  // Each eight-lane subgroup packs one group of 32 columns.
  // Tail rows still write zero codes and a unit scale.
  __shared__ float vals[32 * M];
  if (!lane)
#pragma unroll
    for (int u = 0; u < M; u++)
      vals[u * 32 + tid / L] =
          mx_relu2c_f32(sums[u], m.limit, m.inv_limit, m.relu2_round);
  __syncthreads();
  if (tid < 8 * M) {
    int col = blockIdx.x * M + tid / 8;
    float v[4], am = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
      v[i] = vals[tid * 4 + i];
      am = fmaxf(am, v[i]);
    }
#pragma unroll
    for (int i = 4; i; i >>= 1)
      am = fmaxf(am, __shfl_xor(am, i, 8));
    float sc = am > 0 ? mx_ue8m0_ceil(am * (1.f / 448.f)) : 1.f;
    if (!(tid % 8))
      qs[r * m.qsr + col] = sc;
    ((unsigned *)((uint8_t *)y + r * m.yr))[col * 8 + tid % 8] =
        q8_pack4<false>(v[0], v[1], v[2], v[3], mx_ue8m0_inv(sc));
  }
}

// Each wave reuses weights on two adjacent sorted rows within one expert.
// Cold generated routes broke even near 70 local rows. At 76 both table
// layouts won on both samples. Estimate from ownership without a host sync.
constexpr int down_outputs = 4;
constexpr int pair_min_rows = 76;
constexpr bool use_pair(int routes, int local, int64_t total) {
  return local > 0 && total >= local &&
         int64_t(routes) * local / total >= pair_min_rows;
}
// A hole or a leading slot cannot suppress its neighbour's output.
__host__ __device__ constexpr int down_span(int r, int begin, int end, const int *sorted) {
  if (r < begin)
    return 1;
  if ((r - begin) & 1)
    return sorted[r - 1] >= 0 ? 0 : 1;
  return r + 1 < end && sorted[r + 1] >= 0 ? 2 : 1;
}
__global__ __launch_bounds__(256) void dot_decode_pair(
    const uint8_t *aq, const float *as, const void *w0, const void *s0,
    const void *w1, const void *s1, const int *sorted, const int *off, void *y,
    MxMeta m) {
  constexpr int M = down_outputs;
  constexpr int L = 32, K = 4096, C = 256 / L;
  int r = blockIdx.y, tid = threadIdx.x, lane = tid % L,
      n = blockIdx.x * C * M + tid / L;
  bool valid = r < off[m.experts] && sorted[r] >= 0;
  float sums[M] = {}, sums2[M] = {};
  bool pair = false;
  if (valid) {
    int lo = 0, hi = m.experts;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (off[mid] <= r)
        lo = mid;
      else
        hi = mid;
    }
    int span = down_span(r, off[lo], off[lo + 1], sorted);
    if (!span)
      return;
    pair = span == 2;
    int cls = lo & 1;
    auto w = entry(cls ? w1 : w0, m.wstep[cls], lo / 2) + (long)n * m.wrow[cls];
    auto e = entry(cls ? s1 : s0, m.sstep[cls], lo / 2) + (long)n * m.srow[cls];
    auto a = aq + (long)r * m.ar;
    auto sc = as + (long)r * m.asr;
#pragma unroll 1
    for (int i = lane; i < K / 32; i += L) {

      auto a0 = mx_ldg16(a + i * 32), a1 = mx_ldg16(a + i * 32 + 16);
      auto a2 = pair ? a + m.ar : a;
      auto b0 = mx_ldg16(a2 + i * 32), b1 = mx_ldg16(a2 + i * 32 + 16);
      decltype(mx_ldg16(w)) packed[M];
      unsigned scale_codes[M];
#pragma unroll
      for (int u = 0; u < M; ++u) {
        packed[u] = mx_ldg16(w + (long)u * C * m.wrow[cls] + i * 16);
        scale_codes[u] = e[(long)u * C * m.srow[cls] + i];
      }
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int u = 0; u < M; ++u) {
        auto bits = packed[u];
        unsigned exp = scale_codes[u];
        float scale = __uint_as_float(exp == 255 ? 0x7fc00000u
                                      : exp      ? (exp << 23)
                                                 : 0x00400000u);
        float group = 0, other = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          unsigned x, z;
          r4d_mxfp4_unpack8_t(bits[j], 0x3e3c3800u, 0x46444240u, &x, &z);
          unsigned l = j < 2 ? a0[(j & 1) * 2] : a1[(j & 1) * 2];
          unsigned h = j < 2 ? a0[(j & 1) * 2 + 1] : a1[(j & 1) * 2 + 1];
          group = two<0>(l, x, group);
          group = two<1>(l, x, group);
          group = two<0>(h, z, group);
          group = two<1>(h, z, group);
          {
            unsigned l = j < 2 ? b0[(j & 1) * 2] : b1[(j & 1) * 2];
            unsigned h = j < 2 ? b0[(j & 1) * 2 + 1] : b1[(j & 1) * 2 + 1];
            other = two<0>(l, x, other);
            other = two<1>(l, x, other);
            other = two<0>(h, z, other);
            other = two<1>(h, z, other);
          }
        }
        sums[u] += group * sc[i] * scale;
        sums2[u] += other * sc[i + (pair ? m.asr : 0)] * scale;
      }
    }
#pragma unroll
    for (int u = 0; u < M; u++)
#pragma unroll
      for (int i = L / 2; i; i >>= 1) {
        sums[u] += __shfl_xor(sums[u], i, L);
        sums2[u] += __shfl_xor(sums2[u], i, L);
      }
  }
  if (!lane) {
#pragma unroll
    for (int u = 0; u < M; u++)
      ((uint16_t *)y)[r * m.yr + n + u * C] = bf16_hi_rne(sums[u]) >> 16;
    if (pair)
#pragma unroll
      for (int u = 0; u < M; u++)
        ((uint16_t *)y)[(r + 1) * m.yr + n + u * C] =
            bf16_hi_rne(sums2[u]) >> 16;
  }
}
} // namespace nck_dot

// Fused expert expansion on gfx1100. The existing grouped row retains decode,
// chained execution and layouts outside this prefill tile's contract.
#include <climits>
#include <hip/hip_runtime.h>
#include <libr3d/r3d_args.h>
#include <libr3d/r3d_codecs.h>

extern "C" int r4d_rad_moe_mxfp4_relu2_fp8(const RadArgs *, RadStream);

namespace {
struct Plane {
    const uint8_t *data;
    long step, row;
    __device__ const uint8_t *at(int e, int col) const {
        const auto *p = step ? data + step * (e / 2) : reinterpret_cast<const uint8_t *const *>(data)[e / 2];
        return p + col * row;
    }
};
struct Gate {
    Plane weights[2], scales[2];
    int T, K, Arows, experts, topk;
    long ar, asr, yr, qsr;
    float limit, inv_limit;
};

// Validate the byte pitches required by the vector loads. A zero outer
// stride denotes an array of device pointers, one per expert of this parity.
bool plane(Plane &p, const RadTensor *x, int count, int n, int k, int packing) {
    if (x->rank != 3 || x->shape[0] < count || x->shape[1] != n || x->shape[2] != k || x->stride[2] != 1 ||
        x->stride[1] < k || x->stride[1] > INT_MAX || (x->stride[0] && x->stride[0] < n * x->stride[1]))
        return false;
    const int align = packing == 2 ? 16 : 4;
    if (x->stride[1] % (packing * align) || x->stride[0] % (packing * align) ||
        reinterpret_cast<uintptr_t>(x->data) % (x->stride[0] ? align : alignof(void *)))
        return false;
    p = {static_cast<const uint8_t *>(x->data), x->stride[0] / packing, x->stride[1] / packing};
    return true;
}
bool eligible(const RadArgs *args, Gate &m, const RadTensor **x) {
    if (!args || args->n_t < 10 || !args->t || args->t[8].shape[0] < 512)
        return false;
    auto param = [&](const char *key, long d = 0) { return r3d_geti_or(args, key, d); };
    const auto experts = param("n_expert"), top = param("top_k"), n = param("N"), k = param("K");
    // Only wide prefill. At N <= 1024 the existing 32-row kernel groups columns differently.
    if (experts < 2 || experts > 512 || top < 1 || top > 32 || n <= 1024 || n % 128 || n > INT_MAX || k < 128 ||
        k % 128 || k > INT_MAX || param("N_odd", n) != n || param("K_odd", k) != k ||
        param("a_group") != 32 || param("group") != 128 || param("out_group", 32) != 32 ||
        param("parts", 1) != 1 || param("chain") || !param("round", 1) || !param("ue8m0", 1) ||
        !param("no_zero_tail"))
        return false;
    const char *order = r3d_gets(args, "a_order");
    if (!order || strcmp(order, "token"))
        return false;
    m.limit = r3d_getf(args, "limit", 0.);
    int exp;
    if (std::frexp(m.limit, &exp) != .5f || exp <= -125 || exp >= 126)
        return false;
    m.inv_limit = std::ldexp(1.f, 1 - exp);
    for (int i = 0; i < 10; i++) {
        x[i] = rad_arg_in(args, i);
        if (!x[i] || !x[i]->data)
            return false;
    }
    long rows = x[8]->shape[0], tokens = x[0]->shape[0];
    if (rows < 4 * experts || rows % top || tokens < rows / top || tokens > INT_MAX ||
        rows > 16 * (65535 - experts))
        return false;
    auto matrix = [](const RadTensor *t, unsigned type, long h, long w, int align) {
        return t->rank == 2 && t->dtype == type && t->shape[0] == h && t->shape[1] >= w &&
               t->stride[0] >= w && !(t->stride[0] % align) &&
               !(reinterpret_cast<uintptr_t>(t->data) % align) && t->stride[1] == 1;
    };
    if (!matrix(x[0], RAD_F8E4M3, tokens, k, 32) || !matrix(x[1], RAD_F32, tokens, k / 32, 1) ||
        !matrix(x[8], RAD_F8E4M3, rows, n, 8) || !matrix(x[9], RAD_F32, rows, n / 32, 1))
        return false;
    for (int i = 4; i <= 5; i++)
        if (x[i]->dtype != RAD_I32 || x[i]->rank != 1 || x[i]->stride[0] != 1 ||
            x[i]->shape[0] < (i == 4 ? rows : experts + 1))
            return false;
    for (int i = 0; i < 2; i++) {
        auto w = x[2 + 4 * i], s = x[3 + 4 * i];
        int count = (experts + 1 - i) / 2;
        if (w->dtype != RAD_FP4E2M1 || (s->dtype != RAD_U8 && s->dtype != RAD_E8M0) ||
            !plane(m.weights[i], w, count, n, k, 2) || !plane(m.scales[i], s, count, n, k / 32, 1))
            return false;
    }
    m.T = rows;
    m.K = k;
    m.Arows = tokens;
    m.experts = experts;
    m.topk = top;
    m.ar = x[0]->stride[0];
    m.asr = x[1]->stride[0];
    m.yr = x[8]->stride[0];
    m.qsr = x[9]->stride[0];
    return true;
}
using V16 = __bf16 __attribute__((ext_vector_type(16)));
using V8 = float __attribute__((ext_vector_type(8)));
using W8 = unsigned __attribute__((ext_vector_type(8)));
using H16 = unsigned short __attribute__((ext_vector_type(16)));
__global__ __launch_bounds__(256) void moe_mxfp4_gate_wmma(const uint8_t *a, const float *as, const int *ids,
                                                           const int *off, uint8_t *q, float *qs, Gate m) {
    // Each expert gets one extra job for its partial tile. Invert the prefix counts without a host read.
    int job = blockIdx.y, lo = 0, hi = m.experts;
    // Offsets index the whole output. Jobs start at zero even for a later cohort.
    const int origin = off[0];
    auto first_job = [&](int i) { return ((off[i] - origin) >> 4) + i; };
    if (job >= first_job(hi))
        return;
    while (hi - lo > 1) {
        int mid = (lo + hi) >> 1;
        if (first_job(mid) <= job)
            lo = mid;
        else
            hi = mid;
    }
    int base = off[lo] + (job - first_job(lo)) * 16;
    int live = min(16, off[lo + 1] - base);
    if (live <= 0)
        return;
    __shared__ unsigned table[9][256];
    __shared__ unsigned short act[256];
    __shared__ __align__(16) unsigned short buf[16 * 128];
    int t = threadIdx.x, l = t & 15, col = blockIdx.x * 128 + t / 32 * 16 + l;
    // Packed E2M1 pairs widened to BF16. A shift of up to eight powers of two
    // is exact even for the smallest nonzero magnitude in the E4M3 staging path.
    auto cv = [] __device__(int code) -> unsigned {
        unsigned v[8] = {0, 0x3f00, 0x3f80, 0x3fc0, 0x4000, 0x4040, 0x4080, 0x40c0};
        return v[code & 7] | ((code & 8) << 12);
    };
    for (int delta = 0; delta <= 8; delta++) {
        unsigned x = cv(t), y = cv(t >> 4);
        if (t & 7)
            x -= delta * 128;
        if ((t >> 4) & 7)
            y -= delta * 128;
        table[delta][t] = x | (y << 16);
    }
    act[t] = f32_to_bf16(e4m3_to_f32(t));
    __syncthreads();
    int flat = l < live ? ids[base + l] : -1;
    long ar = flat < 0 ? 0 : flat / m.topk;
    if (ar >= m.Arows)
        ar = 0;
    V8 acc = {};
    const uint8_t *wp = m.weights[lo & 1].at(lo, col);
    const uint8_t *sp = m.scales[lo & 1].at(lo, col);
    for (int start = 0; start < m.K; start += 128) {
        unsigned ex = *reinterpret_cast<const unsigned *>(sp + start / 32);
        unsigned mx = 0, mn = 255;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned e = (ex >> (j * 8)) & 255;
            mx = max(mx, e);
            mn = min(mn, e);
        }
        float peak = __uint_as_float(mx ? mx << 23 : 0x400000u);
        bool ok = mx != 255 && mx - mn <= 8;
        __shared__ int good[8];
        int wave = t / 32;
        bool all_ok = __all(ok);
        __syncthreads();
        if (!(t & 31))
            good[wave] = all_ok;
        __syncthreads();
        // Preserve the reduction domain (16, 32 or 64 columns) of the original grouped prefill tile.
        int density = m.T / m.experts;
        bool fold =
            all_ok && (density < 8 || good[wave ^ 1]) && (density < 24 || (good[wave ^ 2] && good[wave ^ 3]));
        V8 partial = {};
#pragma unroll
        for (int group = 0; group < 4; ++group) {
            int k = start + group * 32;
            V8 tmp = {};
            auto bytes = *reinterpret_cast<const uint4 *>(wp + k / 2);
            auto av = *reinterpret_cast<const W8 *>(a + ar * m.ar + k);
            float sc = as[ar * m.asr + k / 32];
            unsigned e = (ex >> (group * 8)) & 255;
            unsigned delta = ok ? mx - e : 0;
            float sw = fold ? 1.f
                       : ok ? peak
                            : __uint_as_float(e == 255 ? 0x7fc00000u
                                              : e      ? e << 23
                                                       : 0x400000u);
#pragma unroll
            for (int b = 0; b < 2; b++) {
                // Match the original summation order within a fragment: 0-3, 8-11, 4-7, 12-15.
                W8 x;
                H16 y;
#pragma unroll
                for (int i = 0; i < 8; i++)
                    x[(i & 1) | ((i & 2) << 1) | ((i & 4) >> 1)] =
                        table[delta][((const uint8_t *)&bytes)[8 * b + i]];
#pragma unroll
                for (int i = 0; i < 16; i++)
                    y[(i & 3) | ((i & 4) << 1) | ((i & 8) >> 1)] =
                        act[(av[b * 4 + i / 4] >> (i % 4 * 8)) & 255];
                tmp += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(V16, y),
                                                                   __builtin_bit_cast(V16, x), V8{});
            }
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float gain = __shfl(sc, 2 * i + ((t >> 4) & 1), 32) * sw;
                partial[i] = fmaf(tmp[i], gain, group == 0 ? (fold ? 0.f : acc[i]) : partial[i]);
            }
        }
#pragma unroll
        for (int i = 0; i < 8; i++)
            acc[i] = fold ? fmaf(partial[i], peak, acc[i]) : partial[i];
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int r = 2 * i + ((t >> 4) & 1);
        int c = (col & 127) ^ ((r & 1) << 4) ^ ((r & 8) << 2);
        int route = r < live ? ids[base + r] : -1;
        buf[128 * r + c] = route >= 0 && route / m.topk < m.Arows && !(acc[i] <= 0) ? f32_to_bf16(acc[i]) : 0;
    }
    __syncthreads();
    int r = t / 16;
    if (r >= live)
        return;
    int chunk = (t & 15) * 8;
    int phys = chunk ^ ((r & 1) << 4) ^ ((r & 8) << 2);
    float v[8], peak = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a = bf16_to_f32(buf[128 * r + phys + j]);
        float e = __builtin_amdgcn_exp2f(a * (m.inv_limit * (-2.8853900817779268147f)));
        float clipped = a < .004f * m.limit ? a : fmaf(-m.limit, e, m.limit) * __builtin_amdgcn_rcpf(1.f + e);
        float b = bf16_to_f32(f32_to_bf16(clipped));
        v[j] = bf16_to_f32(f32_to_bf16(b * b));
        peak = fmaxf(peak, v[j]);
    }
    peak = fmaxf(peak, __shfl_xor(peak, 2));
    peak = fmaxf(peak, __shfl_xor(peak, 1));
    unsigned power =
        peak > 0 ? ((min(max(__float_as_uint(peak * (1.f / 448.f)), 0x800000u), 0x7f000000u) + 0x7fffffu) &
                    0x7f800000u)
                 : 0x3f800000u;
    int n = blockIdx.x * 128 + chunk;
    if (!(t & 3))
        qs[(base + r) * m.qsr + n / 32] = __uint_as_float(power);
    float inv = __uint_as_float(power == 0x7f000000 ? 0x400000 : 0x7f000000 - power);
    // Match the grouped quantizer before E4M3 conversion. In particular an E8M0
    // NaN passes through fmaxf as the lower saturation bound.
    unsigned long long packed = 0;
#pragma unroll
    for (int j = 0; j < 8; j++)
        packed |= (unsigned long long)f32_to_e4m3(fminf(fmaxf(v[j] * inv, -448.f), 448.f)) << (8 * j);
    *reinterpret_cast<unsigned long long *>(q + (base + r) * m.yr + n) = packed;
}
} // namespace

extern "C" int bc_moe_mxfp4_gate(const RadArgs *args, RadStream stream) {
    const RadTensor *x[10];
    Gate m{};
    if (!eligible(args, m, x))
        return r4d_rad_moe_mxfp4_relu2_fp8(args, stream);
    dim3 grid(x[2]->shape[1] / 128, (m.T + 15) / 16 + m.experts);
    moe_mxfp4_gate_wmma<<<grid, 256, 0, (hipStream_t)stream>>>(
        (const uint8_t *)x[0]->data, (const float *)x[1]->data, (const int *)x[4]->data,
        (const int *)x[5]->data, (uint8_t *)x[8]->data, (float *)x[9]->data, m);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

// GLM11 byte harness for the Glimmer attention rows: loads a libr3d-bc.so, finds one attention row by name, launches it on seeded inputs and prints an
// FNV-1a hash of the output bytes per case (optionally dumps them), so two builds (shim form and native form) can be compared byte for byte, which rad-kbench
// (error against a reference) cannot do. Inputs are generated here (own LCG), never read from a model. One card, set by the caller (HIP_VISIBLE_DEVICES).
//   hipcc -O2 -std=c++17 -I<radiance>/abi -I../../serving -rdynamic attn_bytes.cpp -o attn_bytes -ldl
//   attn_bytes <libr3d-bc.so> <row name> <window> [dump_dir] [shim]      cases: q_len x context below, head_dim 128, 16 query heads over 1 kv head (8 for a gqa8 row), page 16, i8 cache
#include <dlfcn.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include "rad_abi.h"
#include "bc_engine_settings.h"   // ../../serving

static uint64_t g_s = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() { g_s = g_s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(g_s >> 33); }
static uint16_t bf16_of(float f) { uint32_t u; std::memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1)) >> 16); }
static uint16_t f16_of(float f) {  // finite positive values only (cache scales)
    uint32_t u; std::memcpy(&u, &f, 4);
    const int e = (int)((u >> 23) & 0xff) - 127 + 15;
    return (uint16_t)((e << 10) | ((u >> 13) & 0x3ff));
}
#define HC(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); return 2; } } while (0)

// The settings symbol the engine exports, so one build can run both forms of a kernel: a trailing word `shim` launches the shim form (link with -rdynamic).
static bool g_shim = false;
extern "C" __attribute__((visibility("default"))) int bc_serving_engine_settings(BcEngineSettings* out) {
    BcEngineSettings s{};
    s.manifest = 1;
    s.attn_native = g_shim ? 0u : 1u;
    *out = s;
    return 1;
}

// The write side of the packed 16/8 row at head_dim 128: launch the store row on seeded bf16 K and V and read the pool back through the layout the attention
// cases above are written for (bf16 K, int8 V codes at byte 2 * HD, one f16 V scale per 32 values at byte 3 * HD). The reader is measured against that layout,
// so this closes store -> read. K must be the input's bytes; every V value must be its code times its group's scale, within half a code.
static int store_check(const RadKernelInfo* row) {
    constexpr int HD = 128, BS = 16, ROW = 3 * HD + HD / 16, HEADS = 2, T = 5 * BS;
    std::vector<uint16_t> k((size_t)T * HEADS * HD), v(k.size());
    g_s = 0x51093ull;
    for (auto& x : k) x = bf16_of(((int)(rnd() % 2001) - 1000) / 400.f);
    for (auto& x : v) x = bf16_of(((int)(rnd() % 2001) - 1000) / 700.f);
    std::vector<int> slot(T); for (int t = 0; t < T; ++t) slot[t] = T - 1 - t;       // not the identity: the slot table must be honoured
    std::vector<uint8_t> kv((size_t)T * HEADS * ROW, 0);
    void *dk, *dv, *ds, *dkv;
    HC(hipMalloc(&dk, k.size() * 2)); HC(hipMalloc(&dv, v.size() * 2)); HC(hipMalloc(&ds, T * 4)); HC(hipMalloc(&dkv, kv.size()));
    HC(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice)); HC(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice));
    HC(hipMemcpy(ds, slot.data(), T * 4, hipMemcpyHostToDevice)); HC(hipMemset(dkv, 0, kv.size()));
    RadTensor t[4]; std::memset(t, 0, sizeof t);
    auto set = [&](int i, void* p, uint32_t dt, std::vector<long long> sh, std::vector<long long> st) {
        t[i].data = p; t[i].dtype = dt; t[i].rank = (uint32_t)sh.size();
        for (size_t d = 0; d < sh.size(); ++d) { t[i].shape[d] = sh[d]; t[i].stride[d] = st[d]; }
    };
    set(0, dk, RAD_BF16, {T, HEADS, HD}, {HEADS * HD, HD, 1});
    set(1, dv, RAD_BF16, {T, HEADS, HD}, {HEADS * HD, HD, 1});
    set(2, ds, RAD_I32, {T}, {1});
    set(3, dkv, RAD_U8, {T / BS, HEADS, BS, ROW}, {(long long)HEADS * BS * ROW, (long long)BS * ROW, ROW, 1});
    RadParam p[4]; std::memset(p, 0, sizeof p); int np = 0;
    auto pi = [&](const char* key, long long x) { p[np].key = key; p[np].kind = RAD_P_INT; p[np].ival = x; p[np].ihi = x; ++np; };
    pi("head_dim", HD); pi("block_size", BS); pi("n_head_kv", HEADS);
    RadArgs a; std::memset(&a, 0, sizeof a);
    a.t = t; a.n_t = 4; a.p = p; a.n_p = np; a.world_size = 1; a.wgp_count = 48;
    const int rc = row->launch(&a, nullptr);
    HC(hipDeviceSynchronize());
    HC(hipMemcpy(kv.data(), dkv, kv.size(), hipMemcpyDeviceToHost));
    auto bf = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return (double)f; };
    auto hf = [](uint16_t h) { const int e = (h >> 10) & 31, m = h & 1023; return std::ldexp((double)(e ? (m | 1024) : m), (e ? e : 1) - 25); };
    long long bad_k = 0, bad_v = 0; double worst = 0;
    for (int tk = 0; tk < T; ++tk) for (int h = 0; h < HEADS; ++h) {
        const int sl = slot[tk];
        const uint8_t* r = kv.data() + ((size_t)(sl / BS * HEADS + h) * BS + sl % BS) * ROW;
        const size_t at = ((size_t)tk * HEADS + h) * HD;
        if (std::memcmp(r, k.data() + at, 2 * HD)) ++bad_k;
        for (int e = 0; e < HD; ++e) {
            uint16_t sb; std::memcpy(&sb, r + 3 * HD + 2 * (e / 32), 2);
            const double sc = hf(sb), err = sc > 0 ? std::fabs((double)(int8_t)r[2 * HD + e] * sc - bf(v[at + e])) / sc : 1e9;
            worst = std::max(worst, err);
            if (err > 0.51) ++bad_v;
        }
    }
    std::printf("STORE %s rc=%d rows=%d bad_k_rows=%lld bad_v_values=%lld worst_v_error_in_codes=%.3f %s\n", row->name, rc, T * HEADS, bad_k, bad_v, worst,
                rc == 0 && !bad_k && !bad_v ? "PASS" : "FAIL");
    return rc == 0 && !bad_k && !bad_v ? 0 : 3;
}

int main(int argc, char** argv) {
    if (argc > 1 && !std::strcmp(argv[argc - 1], "shim")) { g_shim = true; --argc; }
    if (argc < 4) { std::fprintf(stderr, "usage: attn_bytes <so> <row> <window> [dump_dir]\n"); return 1; }
    void* h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 1; }
    auto count = (int (*)())dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!count || !at) { std::fprintf(stderr, "no kernel table\n"); return 1; }
    const RadKernelInfo* row = nullptr;
    for (int i = 0; i < count(); ++i) if (!std::strcmp(at(i)->name, argv[2])) { row = at(i); break; }
    if (!row || !row->launch) { std::fprintf(stderr, "row %s not found\n", argv[2]); return 1; }
    if (!std::strncmp(argv[2], "kv_store", 8)) return store_check(row);
    const long long window = std::atoll(argv[3]);
    const char* dump = argc > 4 ? argv[4] : nullptr;
    // Query heads over the one KV head: eight for a gqa8 row, sixteen otherwise.
    const int QH = std::strstr(argv[2], "gqa8") ? 8 : 16;
    constexpr int HD = 128, BS = 16;
    // The cache row: int8 (K and V codes, one f16 scale each) or, for a b16i8 row, packed 16/8 (bf16 K, int8 V, one f16 V scale per 32 values).
    const bool b16 = std::strstr(argv[2], "b16i8") != nullptr;
    const int ROW = b16 ? 2 * HD + HD + HD / 16 : 2 * HD + 4;
    struct Case { int q_len, ctx; };
    std::vector<Case> cases = {{16, 64}, {16, 4096}, {1373, 1373}, {1373, 32768}, {2048, 2048}, {2048, 32768}, {2048, 131072}, {37, 5000}};
    // A decode row takes a few query rows (q_len * heads <= 128) and may ask for scratch.
    const std::vector<Case> dec = {{1, 64}, {1, 4096}, {4, 1373}, {8, 32768}, {8, 2048}, {1, 131072}, {4, 131072}, {5, 5000}};
    if (std::strstr(argv[2], "decode")) cases = dec;
    // A window row serves both: prefill-sized chunks (the WMMA kernel) and decode-sized ones (the split scalar kernel).
    if (std::strstr(argv[2], "window")) cases.insert(cases.end(), dec.begin(), dec.end());
    void* scratch = nullptr;
    uint64_t all = 0xcbf29ce484222325ull;
    for (const Case& c : cases) {
        g_s = 0x1234567ull * (uint64_t)(c.q_len * 131 + c.ctx);
        const int nblk = (c.ctx + BS - 1) / BS;
        std::vector<int8_t> kv((size_t)nblk * BS * ROW);
        for (int b = 0; b < nblk * BS; ++b) {
            int8_t* r = kv.data() + (size_t)b * ROW;
            if (b16) {
                for (int d = 0; d < HD; ++d) { const uint16_t k = bf16_of(((int)(rnd() % 255) - 127) * 0.01f); std::memcpy(r + 2 * d, &k, 2); r[2 * HD + d] = (int8_t)((int)(rnd() % 255) - 127); }
                for (int g = 0; g < HD / 32; ++g) { const uint16_t vs = f16_of(0.004f + 0.01f * (rnd() % 100) / 100.f); std::memcpy(r + 3 * HD + 2 * g, &vs, 2); }
                continue;
            }
            for (int d = 0; d < 2 * HD; ++d) r[d] = (int8_t)((int)(rnd() % 255) - 127);
            const uint16_t ks = f16_of(0.004f + 0.01f * (rnd() % 100) / 100.f), vs = f16_of(0.004f + 0.01f * (rnd() % 100) / 100.f);
            std::memcpy(r + 2 * HD, &ks, 2); std::memcpy(r + 2 * HD + 2, &vs, 2);
        }
        std::vector<uint16_t> q((size_t)c.q_len * QH * HD);
        for (auto& x : q) x = bf16_of(((int)(rnd() % 2001) - 1000) / 400.f);
        std::vector<int> bt(nblk); for (int i = 0; i < nblk; ++i) bt[i] = i;
        int su = c.ctx;
        void *dq, *dkv, *dbt, *dsu, *dout;
        const size_t out_bytes = q.size() * 2;
        HC(hipMalloc(&dq, q.size() * 2)); HC(hipMalloc(&dkv, kv.size())); HC(hipMalloc(&dbt, bt.size() * 4)); HC(hipMalloc(&dsu, 4)); HC(hipMalloc(&dout, out_bytes));
        HC(hipMemcpy(dq, q.data(), q.size() * 2, hipMemcpyHostToDevice)); HC(hipMemcpy(dkv, kv.data(), kv.size(), hipMemcpyHostToDevice));
        HC(hipMemcpy(dbt, bt.data(), bt.size() * 4, hipMemcpyHostToDevice)); HC(hipMemcpy(dsu, &su, 4, hipMemcpyHostToDevice));
        HC(hipMemset(dout, 0, out_bytes));
        RadTensor t[8]; std::memset(t, 0, sizeof t);
        auto set = [&](int i, void* p, uint32_t dt, std::vector<long long> sh, std::vector<long long> st) {
            t[i].data = p; t[i].dtype = dt; t[i].rank = (uint32_t)sh.size();
            for (size_t k = 0; k < sh.size(); ++k) { t[i].shape[k] = sh[k]; t[i].stride[k] = st[k]; }
        };
        set(0, dq, RAD_BF16, {c.q_len, QH, HD}, {QH * HD, HD, 1});
        set(1, dkv, b16 ? RAD_U8 : RAD_I8, {nblk, 1, BS, ROW}, {(long long)BS * ROW, (long long)BS * ROW, ROW, 1});
        set(2, dbt, RAD_I32, {1, nblk}, {nblk, 1});
        set(3, dsu, RAD_I32, {1}, {1});
        set(7, dout, RAD_BF16, {c.q_len, QH, HD}, {QH * HD, HD, 1});
        RadParam p[12]; std::memset(p, 0, sizeof p); int np = 0;
        auto pi = [&](const char* k, long long v) { p[np].key = k; p[np].kind = RAD_P_INT; p[np].ival = v; p[np].ihi = v; ++np; };
        pi("head_dim", HD); pi("gqa", QH); pi("causal", 1); pi("window", window); pi("n_head", QH); pi("block_size", BS);
        pi("max_seqs", 8); pi("max_ctx", c.ctx); pi("q_len", c.q_len);
        RadArgs a; std::memset(&a, 0, sizeof a);
        a.t = t; a.n_t = 8; a.p = p; a.n_p = np; a.world_size = 1; a.kv_used_max_h = c.ctx; a.wgp_count = 48;
        if (row->scratch) {
            const long long need = row->scratch(&a);
            if (need > 0) { if (scratch) (void)hipFree(scratch); HC(hipMalloc(&scratch, (size_t)need)); a.scratch = scratch; a.scratch_bytes = need; }
        }
        const int rc = row->launch(&a, nullptr);
        HC(hipDeviceSynchronize());
        // Speed of the same launch: 3 warm-up launches, then the median of 9 timed ones (device events), and the attention FLOPs it does (4 * heads * head_dim a visible key).
        double ms_med = 0, tflops = 0;
        {
            hipEvent_t e0, e1; HC(hipEventCreate(&e0)); HC(hipEventCreate(&e1));
            for (int w = 0; w < 3; ++w) row->launch(&a, nullptr);
            HC(hipDeviceSynchronize());
            std::vector<float> ts;
            for (int it = 0; it < 9; ++it) {
                HC(hipEventRecord(e0, nullptr)); row->launch(&a, nullptr); HC(hipEventRecord(e1, nullptr)); HC(hipEventSynchronize(e1));
                float ms = 0; HC(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end()); ms_med = ts[ts.size() / 2];
            double keys = 0;
            for (int i = 0; i < c.q_len; ++i) {
                const long long pos = c.ctx - c.q_len + i; long long lo = window > 0 ? pos - window + 1 : 0; if (lo < 0) lo = 0;
                keys += (double)(pos + 1 - lo);
            }
            tflops = 4.0 * QH * HD * keys / (ms_med * 1e-3) / 1e12;
            (void)hipEventDestroy(e0); (void)hipEventDestroy(e1);
        }
        // The timed launches rewrite the same output with the same inputs: read it back after them (a differing byte would also show in the hash below).
        std::vector<uint8_t> out(out_bytes);
        HC(hipMemcpy(out.data(), dout, out_bytes, hipMemcpyDeviceToHost));
        uint64_t hsh = 0xcbf29ce484222325ull; size_t nz = 0;
        for (uint8_t b : out) { hsh = (hsh ^ b) * 0x100000001b3ull; nz += b != 0; }
        all = (all ^ hsh) * 0x100000001b3ull;
        std::printf("%s window=%lld q_len=%d ctx=%d rc=%d nonzero_bytes=%zu hash=%016llx\n", argv[2], window, c.q_len, c.ctx, rc, nz, (unsigned long long)hsh);
        // Accuracy against a double-precision host reference on sampled query rows (dequantised cache, softmax scale 1/sqrt(head_dim), window mask): the same
        // inputs, so two builds can be compared by their error, not only by their bytes. Rows sampled: first, last and four more spread over the chunk.
        {
            auto bf = [](uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return (double)f; };
            auto hf = [](uint16_t h) { const int e = (h >> 10) & 31, m = h & 1023; return std::ldexp((double)(e ? (m | 1024) : m), (e ? e : 1) - 25); };
            const int rows[6] = {0, c.q_len - 1, c.q_len / 5, 2 * c.q_len / 5, 3 * c.q_len / 5, 4 * c.q_len / 5};
            double max_abs = 0, num = 0, den = 0;
            for (int ri = 0; ri < 6; ++ri) {
                const int i = rows[ri];
                const long long pos = c.ctx - c.q_len + i; long long lo = window > 0 ? pos - window + 1 : 0; if (lo < 0) lo = 0;
                const long long n = pos + 1 - lo;
                for (int hh = 0; hh < QH; ++hh) {
                    std::vector<double> sc((size_t)n); double mx = -1e300;
                    const uint16_t* qr = q.data() + ((size_t)i * QH + hh) * HD;
                    for (long long j = 0; j < n; ++j) {
                        const int8_t* r = kv.data() + (size_t)(lo + j) * ROW;
                        double d = 0, ks = 1.0;
                        if (b16) for (int e = 0; e < HD; ++e) { uint16_t k; std::memcpy(&k, r + 2 * e, 2); d += bf(qr[e]) * bf(k); }
                        else { uint16_t ksb; std::memcpy(&ksb, r + 2 * HD, 2); ks = hf(ksb); for (int e = 0; e < HD; ++e) d += bf(qr[e]) * (double)r[e]; }
                        sc[(size_t)j] = d * ks / std::sqrt((double)HD); mx = std::max(mx, sc[(size_t)j]);
                    }
                    double sum = 0; for (auto& x : sc) { x = std::exp(x - mx); sum += x; }
                    std::vector<double> o(HD, 0.0);
                    for (long long j = 0; j < n; ++j) {
                        const int8_t* row_j = kv.data() + (size_t)(lo + j) * ROW;
                        const int8_t* r = row_j + (b16 ? 2 * HD : HD);
                        const double w = sc[(size_t)j] / sum;
                        for (int e = 0; e < HD; ++e) {
                            uint16_t vsb; std::memcpy(&vsb, row_j + (b16 ? 3 * HD + 2 * (e / 32) : 2 * HD + 2), 2);
                            o[e] += w * hf(vsb) * (double)r[e];
                        }
                    }
                    const uint16_t* got = (const uint16_t*)out.data() + ((size_t)i * QH + hh) * HD;
                    for (int e = 0; e < HD; ++e) { const double d = bf(got[e]) - o[e]; max_abs = std::max(max_abs, std::fabs(d)); num += d * d; den += o[e] * o[e]; }
                }
            }
            std::printf("  REF q_len=%d ctx=%d sampled_rows=6 max_abs=%.4e rel_l2=%.4e\n", c.q_len, c.ctx, max_abs, den > 0 ? std::sqrt(num / den) : 0.0);
        }
        std::fprintf(stderr, "TIME %s window=%lld q_len=%d ctx=%d ms=%.3f tflops=%.1f\n", argv[2], window, c.q_len, c.ctx, ms_med, tflops);
        if (dump) { char f[512]; std::snprintf(f, sizeof f, "%s/%s_w%lld_q%d_c%d.bin", dump, argv[2], window, c.q_len, c.ctx); if (FILE* fp = std::fopen(f, "wb")) { std::fwrite(out.data(), 1, out.size(), fp); std::fclose(fp); } }
        (void)hipFree(dq); (void)hipFree(dkv); (void)hipFree(dbt); (void)hipFree(dsu); (void)hipFree(dout);
    }
    std::printf("ALL hash=%016llx\n", (unsigned long long)all);
    return 0;
}

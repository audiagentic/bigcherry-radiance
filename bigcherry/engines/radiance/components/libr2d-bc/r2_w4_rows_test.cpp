// Host contract test for libr2's W4NL64 prefill rows (W4 prefill design, Slice 1).
//
// Card-free: it exercises r2_w4_rows_contract.{h,cpp} only -- the parameter validation, the
// explicit moe_gemm_q schema positions, the overflow checks, the part mapping and the band
// decisions, against the admission envelope and live tensor bounds of the design (section 3).
// Every check is named; the mutation checks are named "mutation-a/b/c" after the design's
// required mutations (swapping token versus routed rows, changing the GU split pitch, admitting
// K=127) and must each fail their assertion under that mutation.
#include "../kernel-shared/w4/r2_w4_rows_contract.h"

#include "rad_abi.h"
#include "rad_plugin.h"

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <string>
#include <initializer_list>

using r2_w4::Geometry;
using r2_w4::W4Class;
using r2_w4::W4Form;

// A synthetic card: GU Gemv over M 3..24, DN over 2..9 (the real bands are derived data, kernel-shared/w4/w4_gemv_bands.h).
static const w4_gemv::ArchBands kBands{"test", {3, 24}, {2, 9}};

static int g_failed = 0;
static void check(bool ok, const char* name) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", name);
    if (!ok) ++g_failed;
}

// ---------------------------------------------------------------- the parameter profile
struct P {
    long long M = 4, N = 256, K = 256, n_expert = 4, top_k = 2, group = 128;
    const char* a_order = "token";
    const char* dtype = "w4nl64a8h";
    bool N_odd_on = true;
    long long N_odd = 256;
    bool K_odd_on = true;
    long long K_odd = 256;
    bool parts_on = true;
    long long parts = 2;
    bool a_group_on = false;
    long long a_group = 128;
    bool M_on = true, N_on = true, K_on = true, ne_on = true, tk_on = true, gr_on = true;
    bool ao_on = true, dt_on = true;
};

static int param_list(const P& p, RadParam* out) {
    int n = 0;
    if (p.M_on) out[n++] = RAD_INT("M", p.M);
    if (p.N_on) out[n++] = RAD_INT("N", p.N);
    if (p.K_on) out[n++] = RAD_INT("K", p.K);
    if (p.ne_on) out[n++] = RAD_INT("n_expert", p.n_expert);
    if (p.tk_on) out[n++] = RAD_INT("top_k", p.top_k);
    if (p.gr_on) out[n++] = RAD_INT("group", p.group);
    if (p.ao_on) out[n++] = RAD_STR("a_order", p.a_order);
    if (p.dt_on) out[n++] = RAD_STR("dtype", p.dtype);
    if (p.N_odd_on) out[n++] = RAD_INT("N_odd", p.N_odd);
    if (p.K_odd_on) out[n++] = RAD_INT("K_odd", p.K_odd);
    if (p.parts_on) out[n++] = RAD_INT("parts", p.parts);
    if (p.a_group_on) out[n++] = RAD_INT("a_group", p.a_group);
    return n;
}

static int geom(const P& p, Geometry* g) {
    static RadParam plist[16];
    return r2_w4::geometry(plist, param_list(p, plist), &kBands, g);
}

// ---------------------------------------------------------------- the launch fixtures
// One aligned block the fixture tensors live in; the contract never dereferences device tables,
// so the pointer entries are fake (host) addresses.
alignas(16) static unsigned char g_block[1u << 20];
static size_t g_off = 0;
static void* alloc(size_t bytes, size_t align = 16) {
    size_t off = (g_off + align - 1) & ~(align - 1);
    if (off > sizeof g_block || bytes > sizeof g_block - off) std::abort();
    g_off = off + bytes;
    return g_block + off;
}
static void reset_block() { g_off = 0; }

// The deviations from the class defaults a refusal test wants; a negative extent takes the
// default, a zero dtype takes the class dtype.
struct Spec {
    long long a_rows = -1, a_width = -1, a_pitch = -1, as_rows = -1, as_absent = 0;
    long long y_rows = -1, y_width = -1;
    long long st_n = -1, eo_n = -1;
    uint32_t a_dtype = 0, st_dtype = 0;
    int a_inner = 1, a_off = 0, w_rank2 = 0, w_cnt = -1, wsc_cols = -1, split_present = 0;
    int stacked = 0, stride0_code = 0, stride0_scale = 0;
};

static void wtab_fill(RadTensor& d, long long cnt, long long n, long long k, int bits,
                      const Spec& s) {
    if (bits == 8) {
        d.data = alloc(cnt * (size_t)(n * k));
        d.dtype = RAD_F8E4M3;
    } else {
        d.data = alloc(cnt * (size_t)(n * k / 2));
        d.dtype = RAD_U4;
    }
    d.rank = 3;
    d.shape[0] = cnt;
    d.shape[1] = n;
    d.shape[2] = k;
    d.stride[1] = k;
    d.stride[2] = 1;
    if (s.stacked) {
        d.stride[0] = (bits == 8) ? s.stride0_scale : s.stride0_code;
    } else {
        void* tab = alloc(cnt * sizeof(void*));
        for (long long i = 0; i < cnt; ++i) ((void**)tab)[i] = (char*)d.data + i * 16;
        d.data = tab;
        d.stride[0] = 0;  // the zero leading stride marks the pointer table
    }
}

// The full ten-operand argument set for a profile, sized for the class (defaults) or per Spec.
static RadArgs make_args(const P& p, const Spec& s) {
    reset_block();
    static RadParam plist[16];
    static RadTensor t[10];
    static RadArgs a;
    const int n_p = param_list(p, plist);
    Geometry g;
    if (r2_w4::geometry(plist, n_p, &kBands, &g) != 0) {
        std::fprintf(stderr, "r2_w4_rows_test: fixture profile not admitted: %s\n",
                     rad_strerror(r2_w4::geometry(plist, n_p, &kBands, &g)));
        std::exit(2);
    }
    const long long even = (g.n_expert + 1) / 2, odd = g.n_expert / 2;
    const long long a_rows = s.a_rows >= 0 ? s.a_rows : g.Arows;
    const long long a_w = s.a_width >= 0 ? s.a_width : g.Kmax;
    const long long a_p = s.a_pitch >= 0 ? s.a_pitch : a_w;
    const long long as_r = s.as_rows >= 0 ? s.as_rows : g.Arows;
    const long long y_r = s.y_rows >= 0 ? s.y_rows : g.T;
    const long long y_w = s.y_width >= 0 ? s.y_width : g.Nmax;
    const long long st_n = s.st_n >= 0 ? s.st_n : g.T;
    const long long eo_n = s.eo_n >= 0 ? s.eo_n : g.n_expert + 1;
    std::memset(t, 0, sizeof t);
    t[0].data = (char*)alloc(a_rows * (size_t)a_p) + s.a_off;
    t[0].dtype = s.a_dtype ? s.a_dtype : RAD_F8E4M3;
    t[0].rank = 2;
    t[0].shape[0] = a_rows;
    t[0].shape[1] = a_w;
    t[0].stride[0] = a_p;
    t[0].stride[1] = s.a_inner;
    if (s.as_absent) {
        // the entry is still emitted; a null data marks the absence (rad_abi.h)
    } else {
        t[1].data = alloc(as_r * g.Kmax_groups * sizeof(float));
        t[1].dtype = RAD_F32;
        t[1].rank = 2;
        t[1].shape[0] = as_r;
        t[1].shape[1] = g.Kmax_groups;
        t[1].stride[0] = g.Kmax_groups;
        t[1].stride[1] = 1;
    }
    if (s.w_rank2) {
        t[2].data = alloc(even * 16);
        t[2].dtype = RAD_U4;
        t[2].rank = 2;
        t[2].shape[0] = even;
        t[2].shape[1] = g.N * g.K / 2;
        t[2].stride[0] = g.N * g.K / 2;
        t[2].stride[1] = 1;
    } else {
        wtab_fill(t[2], s.w_cnt >= 0 ? s.w_cnt : even, g.N, g.K, 4, s);
    }
    wtab_fill(t[3], even, g.N, s.wsc_cols >= 0 ? s.wsc_cols : g.K / 64, 8, s);
    t[4].data = alloc(st_n * sizeof(int32_t));
    t[4].dtype = s.st_dtype ? s.st_dtype : RAD_I32;
    t[4].rank = 1;
    t[4].shape[0] = st_n;
    t[4].stride[0] = 1;
    t[5].data = alloc(eo_n * sizeof(int32_t));
    t[5].dtype = RAD_I32;
    t[5].rank = 1;
    t[5].shape[0] = eo_n;
    t[5].stride[0] = 1;
    wtab_fill(t[6], odd, g.N_odd, g.K_odd, 4, s);
    wtab_fill(t[7], odd, g.N_odd, g.K_odd / 64, 8, s);
    t[8].data = alloc(y_r * (size_t)y_w * 2);
    t[8].dtype = RAD_BF16;
    t[8].rank = 2;
    t[8].shape[0] = y_r;
    t[8].shape[1] = y_w;
    t[8].stride[0] = y_w;
    t[8].stride[1] = 1;
    if (s.split_present) {
        t[9].data = alloc(64);
        t[9].dtype = RAD_F32;
        t[9].rank = 1;
        t[9].shape[0] = 16;
        t[9].stride[0] = 1;
    }
    a.t = t;
    a.n_t = 10;
    a.p = plist;
    a.n_p = n_p;
    a.scratch = 0;
    a.scratch_bytes = 0;
    a.instance = 0;
    a.rank = 0;
    a.world_size = 1;
    a.kv_used_max_h = -1;
    a.wgp_count = 0;
    return a;
}

// ---------------------------------------------------------------- main

// Each refusal has a stable name used by the copied-source mutation driver.
// Keep all other parameters valid so divisibility cannot mask a missing floor.
static void parameter_matrix() {
    Geometry g;
    P base;
    base.a_group_on = true;
    RadParam good[16];
    const int n = param_list(base, good);
    for (int i = 0; i < n; ++i) {
        RadParam q[16];
        char name[160];
        const bool explicit_geometry = i >= 8 && i <= 10;
        const int status = explicit_geometry ? RAD_E_SCHEMA : RAD_E_INVAL;
        if (i != 11) {
            int count = 0;
            for (int j = 0; j < n; ++j) if (j != i) q[count++] = good[j];
            std::snprintf(name, sizeof name, "parameter/%s/missing", good[i].key);
            check(r2_w4::geometry(q, count, &kBands, &g) == status, name);
        }
        std::memcpy(q, good, sizeof good);
        q[i].kind = good[i].kind == RAD_P_INT ? RAD_P_STR : RAD_P_INT;
        std::snprintf(name, sizeof name, "parameter/%s/mistyped", good[i].key);
        check(r2_w4::geometry(q, n, &kBands, &g) == status, name);
        if (good[i].kind == RAD_P_STR) {
            std::memcpy(q, good, sizeof good);
            q[i].sval = nullptr;
            std::snprintf(name, sizeof name, "parameter/%s/null", good[i].key);
            check(r2_w4::geometry(q, n, &kBands, &g) == RAD_E_INVAL, name);
        }
    }
    struct Bound { const char* key; long long P::*field; long long low, high; };
    const Bound bounds[] = {
        {"M", &P::M, 1, r2_w4::kMaxM},
        {"n_expert", &P::n_expert, 1, r2_w4::kMaxExpert},
        {"top_k", &P::top_k, 1, r2_w4::kMaxTopK},
        {"N", &P::N, r2_w4::kNDiv, 0},
        {"N_odd", &P::N_odd, r2_w4::kNDiv, 0},
        {"K", &P::K, r2_w4::kKDiv, 0},
        {"K_odd", &P::K_odd, r2_w4::kKDiv, 0},
    };
    for (const auto& b : bounds) {
        const long long values[] = {-b.low, 0, b.low - 1, b.low, b.low + 1,
                                    b.high ? b.high : 2 * b.low,
                                    b.high ? b.high + 1 : (1LL << 31) - b.low,
                                    b.high ? -1 : (1LL << 31)};
        const char* labels[] = {"negative", "zero", "below", "floor", "above",
                                "upper", "upper-neighbor", "overflow-or-negative"};
        for (int i = 0; i < 8; ++i) {
            P q;
            q.*(b.field) = values[i];
            const bool admitted = b.high ? values[i] >= b.low && values[i] <= b.high :
                values[i] >= b.low && values[i] < (1LL << 31) && values[i] % b.low == 0;
            char name[160];
            std::snprintf(name, sizeof name, "boundary/%s/%s", b.key, labels[i]);
            check(geom(q, &g) == (admitted ? RAD_OK : RAD_E_SHAPE), name);
        }
    }
    for (bool dn : {false, true}) {
        for (long long value : {-256LL, -1LL, 0LL, 1LL, 2LL, 3LL, 64LL, 128LL, 256LL}) {
            for (int field = 0; field < 3; ++field) {
                P q;
                if (dn) { q.a_order = "sorted"; q.parts = 1; }
                if (field == 0) q.parts = value;
                if (field == 1) q.group = value;
                if (field == 2) { q.a_group_on = true; q.a_group = value; }
                bool admitted = value == (field == 0 ? (dn ? 1 : 2) : 128);
                char name[160];
                std::snprintf(name, sizeof name, "fixed/%s/%s/%lld", dn ? "DN" : "GU",
                              field == 0 ? "parts" : field == 1 ? "group" : "a_group", value);
                check(geom(q, &g) == (admitted ? RAD_OK :
                      field == 2 ? RAD_E_UNSUPPORTED : RAD_E_SHAPE), name);
            }
        }
    }
}

int main() {
    parameter_matrix();
    char nm[160];
    Geometry g;
    P p;

    // ---- the explicit schema positions
    check(r2_w4::n_operands() == 10, "schema: ten operands, the parity schema, not a nine-operand approximation");
    const char* names[10] = {"a", "a_scale", "w", "w_scale", "sorted_tok", "expert_offset",
                             "w_odd", "w_odd_scale", "y", "split"};
    int roles[10] = {RAD_OPD_IN, RAD_OPD_IN, RAD_OPD_WTAB, RAD_OPD_WTAB, RAD_OPD_IN, RAD_OPD_IN,
                     RAD_OPD_WTAB, RAD_OPD_WTAB, RAD_OPD_OUT, RAD_OPD_IN};
    int optionals[10] = {0, 1, 0, 0, 0, 0, 0, 0, 0, 1};
    bool pos_ok = true;
    for (int i = 0; i < 10; ++i) {
        const r2_w4::OperandSpec* o = r2_w4::operand_at(i);
        if (!o || std::strcmp(o->name, names[i]) || o->role != roles[i] || o->optional != optionals[i])
            pos_ok = false;
    }
    check(pos_ok, "schema: operand positions 0-9 match oMoeGemmQ (r4d_rows.cpp) name, role, optionality");
    check(r2_w4::n_params() == 12 &&
              !std::strcmp(r2_w4::param_at(0)->key, "M") &&
              !std::strcmp(r2_w4::param_at(2)->key, "K") &&
              !std::strcmp(r2_w4::param_at(6)->key, "a_order") &&
              !std::strcmp(r2_w4::param_at(7)->key, "dtype") &&
              !std::strcmp(r2_w4::param_at(8)->key, "N_odd") &&
              !std::strcmp(r2_w4::param_at(9)->key, "K_odd") &&
              !std::strcmp(r2_w4::param_at(10)->key, "parts") &&
              !std::strcmp(r2_w4::param_at(11)->key, "a_group"),
          "schema: 12 parameters in the op's order, N_odd/K_odd/parts at positions 8-10");
    check(r2_w4::param_at(8)->required == RAD_OPTIONAL && r2_w4::param_at(9)->required == RAD_OPTIONAL &&
              r2_w4::param_at(10)->required == RAD_OPTIONAL,
          "schema: optional geometry stays optional in the op schema");
    check(r2_w4::param_at(11)->required == RAD_OPTIONAL, "schema: a_group stays optional");

    RadArgs a9 = make_args(p, Spec{});
    a9.n_t = 9;
    check(r2_w4::validate(&a9, &kBands, &g) == RAD_OK, "schema: the trailing split operand may be left off");
    a9.n_t = 8;
    check(r2_w4::validate(&a9, &kBands, &g) == RAD_E_INVAL, "schema: a missing required operand is refused (RAD_E_INVAL)");

    // ---- dtype admission: exactly w4nl64a8h
    check(geom(p, &g) == RAD_OK, "dtype: w4nl64a8h admitted");
    p.dtype = "w4nl64a8i8h";
    check(geom(p, &g) == RAD_E_DTYPE, "dtype: the INT8 form w4nl64a8i8h is refused (RAD_E_DTYPE)");
    p.dtype = "w4nl32a8h";
    check(geom(p, &g) == RAD_E_DTYPE, "dtype: w4nl32a8h is refused (RAD_E_DTYPE)");
    p.dtype = "w5nl64a8h";
    check(geom(p, &g) == RAD_E_DTYPE, "dtype: w5nl64a8h is refused (RAD_E_DTYPE)");
    p.dtype = "w4a8";
    check(geom(p, &g) == RAD_E_DTYPE, "dtype: w4a8 is refused (RAD_E_DTYPE)");
    p = P{};
    p.dt_on = false;
    check(geom(p, &g) == RAD_E_INVAL, "dtype: a missing dtype parameter is refused (RAD_E_INVAL)");

    // ---- class and mixed classes
    p = P{};
    check(geom(p, &g) == RAD_OK && g.cls == W4Class::Gu && g.parts == 2,
          "class: token rows are the two-part GU");
    p.a_order = "sorted";
    p.parts = 1;
    check(geom(p, &g) == RAD_OK && g.cls == W4Class::Dn && g.parts == 1,
          "class: sorted rows are the one-part DN");
    p = P{};
    p.a_order = "rows";
    check(geom(p, &g) == RAD_E_UNSUPPORTED, "class: an unknown a_order is refused (RAD_E_UNSUPPORTED)");
    p = P{};
    p.parts = 1;
    check(geom(p, &g) == RAD_E_SHAPE, "mixed class: token rows with parts=1 are refused (RAD_E_SHAPE)");
    p = P{};
    p.a_order = "sorted";
    p.parts = 2;
    check(geom(p, &g) == RAD_E_SHAPE, "mixed class: sorted rows with parts=2 are refused (RAD_E_SHAPE)");
    p = P{};
    p.parts = 3;
    check(geom(p, &g) == RAD_E_SHAPE, "mixed class: token rows with parts=3 are refused (RAD_E_SHAPE)");

    // ---- the explicit optionals
    p = P{};
    p.parts_on = false;
    check(geom(p, &g) == RAD_E_SCHEMA, "explicit: a missing parts is refused (RAD_E_SCHEMA)");
    p = P{};
    p.N_odd_on = false;
    check(geom(p, &g) == RAD_E_SCHEMA, "explicit: a missing N_odd is refused (RAD_E_SCHEMA)");
    p = P{};
    p.K_odd_on = false;
    check(geom(p, &g) == RAD_E_SCHEMA, "explicit: a missing K_odd is refused (RAD_E_SCHEMA)");
    p = P{};
    p.a_group_on = true;
    p.a_group = 256;
    check(geom(p, &g) == RAD_E_UNSUPPORTED, "explicit: a_group=256 fails preflight (RAD_E_UNSUPPORTED)");
    p.a_group = 128;
    check(geom(p, &g) == RAD_OK && g.a_group == 128, "explicit: a supplied a_group=128 is admitted");
    p = P{};
    check(geom(p, &g) == RAD_OK && g.a_group == 128, "explicit: an absent a_group means 128");

    // ---- the envelope
    p = P{};
    p.group = 64;
    check(geom(p, &g) == RAD_E_SHAPE, "envelope: group=64 is refused (RAD_E_SHAPE)");
    p = P{};
    p.M = 0;
    check(geom(p, &g) == RAD_E_SHAPE, "envelope: M=0 is refused");
    p.M = 4096;
    check(geom(p, &g) == RAD_OK, "envelope: M=4096 is admitted (the top of the band)");
    p.M = 4097;
    check(geom(p, &g) == RAD_E_SHAPE, "envelope: M=4097 is refused");
    p = P{};
    p.n_expert = 512;
    check(geom(p, &g) == RAD_OK, "envelope: n_expert=512 is admitted");
    p.n_expert = 513;
    check(geom(p, &g) == RAD_E_SHAPE, "envelope: n_expert=513 is refused");
    p = P{};
    p.top_k = 16;
    check(geom(p, &g) == RAD_OK, "envelope: top_k=16 is admitted");
    p.top_k = 17;
    check(geom(p, &g) == RAD_E_SHAPE, "envelope: top_k=17 is refused");
    p = P{};
    p.N = 255;
    check(geom(p, &g) == RAD_E_SHAPE, "envelope: N=255 is refused (divisible by 256)");
    p = P{};
    p.N_odd = 255;
    check(geom(p, &g) == RAD_E_SHAPE, "envelope: N_odd=255 is refused (divisible by 256)");
    p = P{};
    p.K = 128;
    check(geom(p, &g) == RAD_OK, "envelope: K=128 is admitted (the floor)");
    p.K = 127;
    check(geom(p, &g) == RAD_E_SHAPE, "mutation-c: K=127 is refused (RAD_E_SHAPE): K must be divisible by 128");
    p = P{};
    p.K_odd = 127;
    check(geom(p, &g) == RAD_E_SHAPE, "mutation-c: K_odd=127 is refused (RAD_E_SHAPE)");
    p = P{};
    p.N = 1ULL << 32;  // divisible by 256, far above a 32-bit grid
    check(geom(p, &g) == RAD_E_SHAPE, "overflow: Nmax=2^32 is refused at the 32-bit narrowing");
    p = P{};
    p.N = 512;
    p.N_odd = 256;
    p.K = 512;
    p.K_odd = 256;
    check(geom(p, &g) == RAD_OK && g.Nmax == 512 && g.Kmax == 512 && g.Kmax_groups == 4,
          "derived: Nmax/Kmax/Kmax_groups take the wider class");
    p = P{};
    check(geom(p, &g) == RAD_OK && g.T == 8 && g.Arows == 4, "derived: GU T=M*top_k=8, Arows=M=4");
    p.a_order = "sorted";
    p.parts = 1;
    check(geom(p, &g) == RAD_OK && g.T == 8 && g.Arows == 8, "derived: DN Arows=T=8 routed rows");

    // ---- the band decisions: crossovers and their neighbours
    check(r2_w4::kGuCrossover == 309, "pin: the GU crossover is 309: OutputLane 1-309, Quad16 310-4096");
    check(r2_w4::kDnCrossover == 922, "pin: the DN crossover is 922: OutputLane 1-922, Quad16 923-4096");
    struct { W4Class cls; long long edge; const char* who; } edges[] = {
        {W4Class::Gu, r2_w4::kGuCrossover, "GU"},
        {W4Class::Dn, r2_w4::kDnCrossover, "DN"},
    };
    for (const auto& e : edges) {
        for (long long d = -2; d <= 2; ++d) {
            std::snprintf(nm, sizeof nm, "band %s: M=%lld is %s", e.who, e.edge + d,
                          r2_w4::form_for(e.cls, e.edge + d, 256, &kBands) == W4Form::OutputLane ? "OutputLane"
                                                                                   : "Quad16");
            const bool want = (e.edge + d) <= e.edge;
            check(r2_w4::form_for(e.cls, e.edge + d, 256, &kBands) ==
                      (want ? W4Form::OutputLane : W4Form::Quad16),
                  nm);
        }
    }
    check(r2_w4::form_for(W4Class::Gu, 3, 256, &kBands) == W4Form::Gemv && r2_w4::form_for(W4Class::Gu, 24, 256, &kBands) == W4Form::Gemv &&
              r2_w4::form_for(W4Class::Gu, 2, 256, &kBands) == W4Form::OutputLane && r2_w4::form_for(W4Class::Gu, 25, 256, &kBands) == W4Form::OutputLane,
          "band: the GU Gemv band is exactly [3, 24]");
    check(r2_w4::form_for(W4Class::Dn, 2, 256, &kBands) == W4Form::Gemv && r2_w4::form_for(W4Class::Dn, 9, 256, &kBands) == W4Form::Gemv &&
              r2_w4::form_for(W4Class::Dn, 1, 256, &kBands) == W4Form::OutputLane && r2_w4::form_for(W4Class::Dn, 10, 256, &kBands) == W4Form::OutputLane,
          "band: the DN Gemv band is exactly [2, 9], a class of its own");
    check(r2_w4::form_for(W4Class::Gu, 4, 256, nullptr) == W4Form::OutputLane && r2_w4::form_for(W4Class::Dn, 4, 256, nullptr) == W4Form::OutputLane,
          "band: a card without bands takes no Gemv form");
    const w4_gemv::ArchBands empty{"empty", {1, 0}, {1, 0}};
    check(r2_w4::form_for(W4Class::Gu, 1, 256, &empty) == W4Form::OutputLane, "band: an empty band (hi < lo) takes no Gemv form");
    check(r2_w4::gemv_lds_bytes(2048) == 2 * 2048 + 16 * 4 && r2_w4::gemv_lds_bytes(128) == 256 + 4,
          "gemv: the LDS row is the f16 activation plus one f32 scale a 128 of K");
    check(r2_w4::form_for(W4Class::Gu, 4, 16128, &kBands) == W4Form::Gemv && r2_w4::form_for(W4Class::Gu, 4, 16256, &kBands) == W4Form::OutputLane,
          "gemv: a K whose LDS row exceeds the 32 KiB budget takes OutputLane");
    check(w4_gemv::bands_for("gfx1030") && std::string(w4_gemv::bands_for("gfx1030")->arch) == "gfx1030" &&
              w4_gemv::bands_for("gfx1201:sramecc+:xnack-") && std::string(w4_gemv::bands_for("gfx1201:sramecc+:xnack-")->arch) == "gfx1201" &&
              !w4_gemv::bands_for("gfx900") && !w4_gemv::bands_for(nullptr),
          "bands: the arch name selects its entry by prefix, and an unknown card has none");
    for (const w4_gemv::ArchBands& e : w4_gemv::kArchBands)
        check(e.gu.lo >= 1 && e.dn.lo >= 1 && e.gu.hi <= 4096 && e.dn.hi <= 4096, "bands: every derived band lies inside 1..4096");
    check(r2_w4::form_for(W4Class::Gu, 4096, 256, &kBands) == W4Form::Quad16 &&
              r2_w4::form_for(W4Class::Dn, 4096, 256, &kBands) == W4Form::Quad16,
          "band: M=4096 is Quad16 in both classes");
    p = P{};
    p.M = 310;
    check(geom(p, &g) == RAD_OK && g.form == W4Form::Quad16, "band: geometry records the form (GU M=310 -> Quad16)");
    p.M = 309;
    check(geom(p, &g) == RAD_OK && g.form == W4Form::OutputLane, "band: geometry records the form (GU M=309 -> OutputLane)");

    // ---- the part mapping
    bool ok = true;
    check(r2_w4::part_column(0, 0, 512, 512, 2, &ok) == 0 && ok, "part: GU part 0 origin is column 0");
    check(r2_w4::part_column(1, 0, 512, 512, 2, &ok) == 256 && ok,
          "mutation-b: the GU split pitch is Nmax/2 in the wider output (part 1 origin 256)");
    check(r2_w4::part_column(1, 0, 512, 256, 2, &ok) == 256 && ok,
          "mutation-b: the narrower class's part 1 origin is Nmax/2, not Nclass/2");
    check(r2_w4::part_column(1, 127, 512, 256, 2, &ok) == 383 && ok,
          "part: the narrower class fills to column Nmax/2 + Nclass/2 - 1");
    check(r2_w4::part_pad(512, 256, 2, &ok) == 128 && ok, "part: the narrower class pads (Nmax-Nclass)/2 per part");
    check(r2_w4::part_pad(512, 512, 2, &ok) == 0 && ok, "part: matching classes pad nothing");
    ok = true;
    check(r2_w4::part_column(0, 0, 512, 256, 1, &ok) == 0 && ok, "part: DN (parts=1) origin is column 0");
    check(r2_w4::part_pad(512, 256, 1, &ok) == 256 && ok, "part: DN pads the whole tail, Nmax-Nclass");
    ok = true;
    check(!r2_w4::part_column(2, 0, 512, 512, 2, &ok) && !ok, "part: p beyond the parts is refused");
    check(!r2_w4::part_column(0, 256, 512, 512, 2, &ok) && !ok, "part: j beyond the class half is refused");
    check(!r2_w4::part_column(1, 0, 1ULL << 40, 1ULL << 40, 2, &ok) && !ok,
          "part: a column beyond the 32-bit narrowing is refused");

    // ---- validate: admitted launches
    p = P{};
    {
        RadArgs a = make_args(p, Spec{});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK, "validate: the GU token launch is admitted");
        check(g.T == 8 && g.Arows == 4 && g.Nmax == 256 && g.Kmax == 256 && g.y_rows == 8 &&
                  g.a_rows == 4,
              "validate: the live extents are recorded (y 8 rows, a 4 rows, T=8)");
        check(g.form == W4Form::Gemv && g.cls == W4Class::Gu, "validate: the form and class are recorded (M=4 -> Gemv)");
    }
    p.a_order = "sorted";
    p.parts = 1;
    {
        RadArgs a = make_args(p, Spec{});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK, "validate: the DN sorted launch is admitted");
        check(g.Arows == 8 && g.a_rows == 8, "validate: the DN activation carries the T routed rows");
    }
    p = P{};
    p.N = 512;
    p.N_odd = 256;
    p.K = 512;
    p.K_odd = 256;
    {
        RadArgs a = make_args(p, Spec{});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.Nmax == 512 && g.Kmax == 512 &&
                  g.Kmax_groups == 4,
              "validate: the mixed widths take the wider class (Nmax=512, Kmax=512)");
    }
    p = P{};
    {
        RadArgs a = make_args(p, Spec{.a_rows = 8, .as_rows = 8, .y_rows = 16, .st_n = 16});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.y_rows == 16,
              "validate: a live y view with rows >= T is admitted (16 for T=8)");
        a = make_args(p, Spec{.a_width = 384});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.a_width == 384,
              "validate: a live a view with width >= Kmax is admitted (384 for 256)");
        a = make_args(p, Spec{.split_present = 1});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_UNSUPPORTED,
              "validate: unsupported split is refused");
        // contiguous stacked planes: the codes in 4-bit elements (N*K per entry), the scales in
        // bytes (N*K/64 per entry)
        a = make_args(p, Spec{.stacked = 1, .stride0_code = 256 * 256, .stride0_scale = 256 * 4});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK, "validate: stacked weight planes are admitted");
    }

    // ---- validate: refusals
    p = P{};
    {
        RadArgs a = make_args(p, Spec{.y_rows = 4});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.T == 4, "validate: live y may be smaller than nominal M*top_k");
        a = make_args(p, Spec{.y_width = 384});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE,
              "validate: the y live width is exactly Nmax (384 for 256 refused)");
        a = make_args(p, Spec{.a_rows = 2});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE,
              "validate: the GU activation is checked against the token rows (2 < 4 refused)");
        a = make_args(p, Spec{.as_rows = 2});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE, "validate: a_scale rows below Arows are refused (2 < 4)");
        a = make_args(p, Spec{.as_absent = 1});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_INVAL,
              "validate: an absent a_scale is refused (optional in the schema, required by the rows)");
        a = make_args(p, Spec{.a_dtype = RAD_BF16});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_DTYPE, "validate: the activation dtype is E4M3 (BF16 refused)");
        a = make_args(p, Spec{.st_dtype = RAD_F32});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_DTYPE, "validate: sorted_tok is I32 (F32 refused)");
        a = make_args(p, Spec{.st_n = 7});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE, "validate: sorted_tok must hold T entries (7 < 8 refused)");
        a = make_args(p, Spec{.eo_n = 4});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE,
              "validate: expert_offset must hold n_expert+1 (4 < 5 refused)");
        a = make_args(p, Spec{.a_inner = 2});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE, "validate: the activation keeps a unit inner stride (2 refused)");
        a = make_args(p, Spec{.a_pitch = 24});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE,
              "validate: a row pitch shorter than its width is refused");
        a = make_args(p, Spec{.a_off = 1});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_ALIGN,
              "validate: the activation base is 16-byte aligned (misaligned refused)");
        a = make_args(p, Spec{.a_pitch = 0});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE, "validate: a zero row pitch is refused");
        a = make_args(p, Spec{.w_rank2 = 1});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE, "validate: a weight table is rank 3 (rank 2 refused)");
        a = make_args(p, Spec{.w_cnt = 1});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE,
              "validate: a weight table holds its class's experts (1 < 2 refused)");
        a = make_args(p, Spec{.stacked = 1, .stride0_code = 1, .stride0_scale = 1024});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE,
              "validate: a stacked 4-bit leading stride stays even (1 refused)");
        a = make_args(p, Spec{.wsc_cols = 3});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE,
              "validate: a scale table holds K/64 per row (3 < 4 refused)");
    }
    // mutation-a: the sorted (routed) activation is checked against T, not against the token
    // rows. A contract that used the token formula for both classes admits this: the gate/up
    // projection's buffer handed to the down projection.
    p.a_order = "sorted";
    p.parts = 1;
    {
        RadArgs a = make_args(p, Spec{.a_rows = 4});  // token rows, where T=8 routed rows are owed
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE,
              "mutation-a: the sorted activation is checked against the T routed rows (4 < 8 refused), not the token rows");
    }

    // Adversarial descriptor arithmetic uses metadata only; never allocate huge tensors.
    p = P{};
    {
        RadArgs a = make_args(p, Spec{});
        RadTensor t[10];
        std::memcpy(t, a.t, sizeof t);
        a.t = t;
        t[0].rank = RAD_MAX_RANK + 1;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE, "bounds: rank beyond ABI capacity refused");
        t[0] = make_args(p, Spec{}).t[0];
        t[0].rank = 3;
        t[0].shape[0] = std::numeric_limits<long long>::max();
        t[0].shape[1] = 2;
        t[0].shape[2] = 256;
        t[0].stride[0] = 512; t[0].stride[1] = 256; t[0].stride[2] = 1;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE, "overflow: leading row product refused before multiplication");
        t[0].shape[0] = 2;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.a_rows == 4 && g.a_pitch == 256,
              "rows: rank-three consecutive pitched rows flatten correctly");
        t[0].stride[0] = 768;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE, "rows: a gap between row groups refused");
        std::memcpy(t, make_args(p, Spec{}).t, sizeof t);
        t[4].stride[0] = 2;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE, "routes: nonunit sorted stride refused");
        t[4].stride[0] = 1;
        t[5].rank = RAD_MAX_RANK + 1;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE, "routes: malformed offset rank refused");
        std::memcpy(t, make_args(p, Spec{}).t, sizeof t);
        t[2].stride[0] = std::numeric_limits<long long>::max() - 1;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE, "overflow: huge packed table stride refused without signed overflow");
        t[2].stride[0] = 16;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE, "weights: overlapping stacked planes refused");
        t[2].stride[0] = 0; t[2].stride[1] = 2;
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_STRIDE, "weights: short weight row pitch refused");
        a = make_args(p, Spec{.a_pitch = 272});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK, "rows: padded activation pitch admitted");
        a = make_args(p, Spec{.a_pitch = 264});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_ALIGN, "rows: sufficient but unaligned activation pitch refused");
        a = make_args(p, Spec{.y_rows = 16});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_E_SHAPE, "live T: extended y requires matching activation and routes");
        a = make_args(p, Spec{.a_rows = 8, .as_rows = 8, .y_rows = 16, .st_n = 16});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.T == 16 && g.Arows == 8,
              "live T: launch bounds come from live y, not nominal M");
    }
    p = P{};
    p.M = 129;
    {
        RadArgs a = make_args(p, Spec{.a_rows = 1, .as_rows = 1, .y_rows = 1, .st_n = 1});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.T == 1 && g.Arows == 1,
              "M129: one-row live GU tail uses live bounds, preserving M for band choice");
        p.a_order = "sorted"; p.parts = 1;
        a = make_args(p, Spec{.a_rows = 1, .as_rows = 1, .y_rows = 1, .st_n = 1});
        check(r2_w4::validate(&a, &kBands, &g) == RAD_OK && g.T == 1 && g.Arows == 1,
              "M129: one-row live DN tail uses live bounds");
    }
    p = P{}; p.N = 1280; p.N_odd = 1024; p.K = p.K_odd = 2560;
    check(geom(p, &g) == RAD_OK && g.Nmax == 1280 && g.Kmax == 2560,
          "mixed: design GU parameter geometry admitted");
    p.a_order = "sorted"; p.parts = 1; p.N = p.N_odd = 2560; p.K = 640; p.K_odd = 512;
    check(geom(p, &g) == RAD_OK && g.Kmax == 640 && g.Kmax_groups == 5,
          "mixed: design DN parameter geometry admitted");
    check(r2_w4::part_pad(256, 512, 2, &ok) == 0 && !ok, "part: invalid padding reports failure");
    check(r2_w4::geometry(nullptr, 0, &kBands, &g) == RAD_E_INVAL, "params: null parameter array refused");
    check(r2_w4::validate(nullptr, &kBands, &g) == RAD_E_INVAL, "args: null arguments refused");

    std::printf("r2_w4_rows_contract_test: %s (%d check(s) failed)\n",
                g_failed ? "FAILED" : "ok", g_failed);
    return g_failed ? 1 : 0;
}

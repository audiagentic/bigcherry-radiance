// The W4NL64 prefill rows' host contract: the admission envelope, the explicit moe_gemm_q
// schema positions, the live-operand preflight, the part mapping and the band decisions.
//
// Pure host code. The checks mirror the native moe_gemm_q launcher's host preflight
// (libr4d/r4d_moe.hip, moe_gemm_launch) so a launch the native rows would refuse on shape or
// stride grounds is refused here too, with the same status class.
#include "r2_w4_rows_contract.h"

#include "rad_plugin.h"  // rad_param_find, rad_arg_in

#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

namespace r2_w4 {

namespace {

constexpr long long kInt32Max = std::numeric_limits<int32_t>::max();
constexpr unsigned long long kUInt32Max = 0xFFFFFFFFull;

// A required int parameter: present, an int (a range reaching a launch is a selection bug), and
// copied out.
int need_int(const RadParam* p, int n_p, const char* key, long long* out) {
    const RadParam* f = rad_param_find(p, n_p, key);
    if (!f || f->kind != RAD_P_INT) return RAD_E_INVAL;
    *out = f->ival;
    return RAD_OK;
}

// A required string parameter.
int need_str(const RadParam* p, int n_p, const char* key, const char** out) {
    const RadParam* f = rad_param_find(p, n_p, key);
    if (!f || f->kind != RAD_P_STR || !f->sval) return RAD_E_INVAL;
    *out = f->sval;
    return RAD_OK;
}

// Flatten leading axes only when their strides describe consecutive pitched rows.
// Check every multiplication before it happens, including address spans.
int rows_pitch_ge(const RadTensor* t, long long min_width, long long max_width,
                  long long* rows, long long* pitch, long long* width) {
    if (t->rank < 2 || t->rank > RAD_MAX_RANK) return RAD_E_SHAPE;
    *width = t->shape[t->rank - 1];
    if (*width < min_width || *width > max_width) return RAD_E_SHAPE;
    if (t->stride[t->rank - 1] != 1) return RAD_E_STRIDE;
    *pitch = t->stride[t->rank - 2];
    if (*pitch < *width) return RAD_E_STRIDE;
    *rows = 1;
    long long span = *pitch;
    for (int i = int(t->rank) - 2; i >= 0; --i) {
        if (t->shape[i] <= 0 || t->shape[i] > kInt32Max / *rows) return RAD_E_SHAPE;
        if (t->shape[i] > 1 && t->stride[i] != span) return RAD_E_STRIDE;
        *rows *= t->shape[i];
        if (span > std::numeric_limits<long long>::max() / t->shape[i]) return RAD_E_SHAPE;
        span *= t->shape[i];
    }
    return RAD_OK;
}

int route_extent(const RadTensor* t, long long count) {
    if (t->rank != 1 || t->shape[0] < count) return RAD_E_SHAPE;
    return t->stride[0] == 1 ? RAD_OK : RAD_E_STRIDE;
}

bool aligned16(const void* p) { return p && ((uintptr_t)p & 15u) == 0; }

// The weight-table operand of one class (the native wtab_of, for the W4 form): rank 3
// [class, Nclass, Kclass] with unit inner stride; a zero leading stride marks a pointer array,
// a positive one a stacked plane. The codes are 4-bit, so a stacked leading stride is in
// half-byte units and must stay even. min_cols: the codes in the logical K view, the scales in
// E4M3 per 64 of K.
int wtab_extent(const RadTensor* t, long long cnt, long long n, long long min_cols, int bits) {
    if (!t || t->rank != 3) return RAD_E_SHAPE;
    if (t->shape[0] < cnt || t->shape[1] < n || t->shape[2] < min_cols) return RAD_E_SHAPE;
    if (t->stride[2] != 1) return RAD_E_STRIDE;
    if (t->stride[0] < 0) return RAD_E_STRIDE;
    if (t->stride[1] < min_cols || t->stride[1] > kInt32Max) return RAD_E_STRIDE;
    if (bits != 8 && ((t->stride[0] | t->stride[1]) & 1)) return RAD_E_STRIDE;  // half-byte collapse
    const unsigned long long byte_stride =
        (bits == 8) ? (unsigned long long)t->stride[0]
                    : (unsigned long long)(t->stride[0] / 2);
    if (t->stride[0] && (t->shape[1] > std::numeric_limits<long long>::max() / t->stride[1] ||
        t->stride[0] < t->shape[1] * t->stride[1])) return RAD_E_STRIDE;
    if (byte_stride > kUInt32Max) return RAD_E_STRIDE;  // a stacked entry is one expert's plane
    return RAD_OK;
}

// The unchanged op schema (libr4d/r4d_rows.cpp, pMoeGemmQ). Admission separately
// requires explicit N_odd, K_odd and parts. The positions must stay in lockstep with the op's declaration.
const ParamSpec kParams[12] = {
    { "M", RAD_P_INT, RAD_REQUIRED },
    { "N", RAD_P_INT, RAD_REQUIRED },
    { "K", RAD_P_INT, RAD_REQUIRED },
    { "n_expert", RAD_P_INT, RAD_REQUIRED },
    { "top_k", RAD_P_INT, RAD_REQUIRED },
    { "group", RAD_P_INT, RAD_REQUIRED },
    { "a_order", RAD_P_STR, RAD_REQUIRED },
    { "dtype", RAD_P_STR, RAD_REQUIRED },
    { "N_odd", RAD_P_INT, RAD_OPTIONAL },
    { "K_odd", RAD_P_INT, RAD_OPTIONAL },
    { "parts", RAD_P_INT, RAD_OPTIONAL },
    { "a_group", RAD_P_INT, RAD_OPTIONAL },
};
// oMoeGemmQ, position for position: a, a_scale (optional in the schema, required by these rows),
// w, w_scale, sorted_tok, expert_offset, w_odd, w_odd_scale, y, split (optional, unconsumed).
const OperandSpec kOperands[10] = {
    { "a", RAD_OPD_IN, 0 },
    { "a_scale", RAD_OPD_IN, 1 },
    { "w", RAD_OPD_WTAB, 0 },
    { "w_scale", RAD_OPD_WTAB, 0 },
    { "sorted_tok", RAD_OPD_IN, 0 },
    { "expert_offset", RAD_OPD_IN, 0 },
    { "w_odd", RAD_OPD_WTAB, 0 },
    { "w_odd_scale", RAD_OPD_WTAB, 0 },
    { "y", RAD_OPD_OUT, 0 },
    { "split", RAD_OPD_IN, 1 },
};

}  // namespace

int n_params() { return (int)(sizeof kParams / sizeof kParams[0]); }
const ParamSpec* param_at(int i) { return (i >= 0 && i < n_params()) ? &kParams[i] : 0; }
int n_operands() { return (int)(sizeof kOperands / sizeof kOperands[0]); }
const OperandSpec* operand_at(int i) { return (i >= 0 && i < n_operands()) ? &kOperands[i] : 0; }

long long gemv_lds_bytes(long long K) { return 2 * K + (K / kGroup) * 4; }

W4Form form_for(W4Class cls, long long M, long long K, const w4_gemv::ArchBands* bands) {
    if (bands) {
        const w4_gemv::Band& b = cls == W4Class::Gu ? bands->gu : bands->dn;
        if (M >= b.lo && M <= b.hi && gemv_lds_bytes(K) <= kGemvLdsBudget) return W4Form::Gemv;
    }
    const long long edge = (cls == W4Class::Gu) ? kGuCrossover : kDnCrossover;
    return M <= edge ? W4Form::OutputLane : W4Form::Quad16;
}

long long part_column(long long p, long long j, long long Nmax, long long Nclass, int parts,
                      bool* ok) {
    if (ok) *ok = true;
    if (parts <= 0 || p < 0 || p >= parts || j < 0) {
        if (ok) *ok = false;
        return 0;
    }
    if (Nmax <= 0 || Nmax % parts || Nclass <= 0 || Nclass % parts || Nclass > Nmax) {
        if (ok) *ok = false;
        return 0;
    }
    const long long clsp = Nclass / parts;  // the class's rows per part
    if (j >= clsp) {
        if (ok) *ok = false;
        return 0;
    }
    const long long pitch = Nmax / parts;  // the split pitch: the part's width in the wider output
    if (pitch > kInt32Max || p > kInt32Max / pitch) {
        if (ok) *ok = false;
        return 0;
    }
    const long long col = p * pitch + j;
    if (col > kInt32Max) {
        if (ok) *ok = false;
        return 0;
    }
    return col;
}

long long part_pad(long long Nmax, long long Nclass, int parts, bool* ok) {
    if (ok) *ok = true;
    if (parts <= 0 || Nmax <= 0 || Nmax % parts || Nclass <= 0 || Nclass % parts ||
        Nclass > Nmax)
    {
        if (ok) *ok = false;
        return 0;
    }
    return Nmax / parts - Nclass / parts;
}

int geometry(const RadParam* p, int n_p, const w4_gemv::ArchBands* bands, Geometry* out) {
    if (!out) return RAD_E_INVAL;
    Geometry g{};
    int rc;
    rc = need_int(p, n_p, "M", &g.M);  if (rc) return rc;
    rc = need_int(p, n_p, "N", &g.N);  if (rc) return rc;
    rc = need_int(p, n_p, "K", &g.K);  if (rc) return rc;
    rc = need_int(p, n_p, "n_expert", &g.n_expert);  if (rc) return rc;
    rc = need_int(p, n_p, "top_k", &g.top_k);  if (rc) return rc;
    rc = need_int(p, n_p, "group", &g.group);  if (rc) return rc;
    rc = need_str(p, n_p, "a_order", &g.a_order);  if (rc) return rc;
    rc = need_str(p, n_p, "dtype", &g.dtype);  if (rc) return rc;
    // The explicit optionals: these rows take no defaults for the odd-class geometry.
    rc = need_int(p, n_p, "N_odd", &g.N_odd);  if (rc) return RAD_E_SCHEMA;
    rc = need_int(p, n_p, "K_odd", &g.K_odd);  if (rc) return RAD_E_SCHEMA;
    rc = need_int(p, n_p, "parts", &g.parts);  if (rc) return RAD_E_SCHEMA;
    // a_group: absent means 128; a supplied value other than 128 fails preflight.
    g.a_group = kGroup;
    const RadParam* ag = rad_param_find(p, n_p, "a_group");
    if (ag) {
        if (ag->kind != RAD_P_INT) return RAD_E_INVAL;
        g.a_group = ag->ival;
        if (g.a_group != kGroup) return RAD_E_UNSUPPORTED;
    }
    // The dtype: exactly the W4NL64 E4M3 form. The INT8 form (w4nl64a8i8h) and the other
    // codebooks are refused; on gfx1030 INT8 cells refuse before reservation.
    if (std::strcmp(g.dtype, "w4nl64a8h") != 0) return RAD_E_DTYPE;
    // The class: token rows are the fused GU, routed rows the DN.
    if (std::strcmp(g.a_order, "token") == 0) {
        g.cls = W4Class::Gu;
    } else if (std::strcmp(g.a_order, "sorted") == 0) {
        g.cls = W4Class::Dn;
    } else {
        return RAD_E_UNSUPPORTED;
    }
    // The mixed classes: the row's part count must match its class.
    if (g.parts != (g.cls == W4Class::Gu ? kGuParts : kDnParts)) return RAD_E_SHAPE;
    if (g.group != kGroup) return RAD_E_SHAPE;
    if (g.M < 1 || g.M > kMaxM) return RAD_E_SHAPE;
    if (g.n_expert < 1 || g.n_expert > kMaxExpert) return RAD_E_SHAPE;
    if (g.top_k < 1 || g.top_k > kMaxTopK) return RAD_E_SHAPE;
    if (g.N < kNDiv || g.N % kNDiv) return RAD_E_SHAPE;
    if (g.N_odd < kNDiv || g.N_odd % kNDiv) return RAD_E_SHAPE;
    if (g.K < kKDiv || g.K % kKDiv) return RAD_E_SHAPE;
    if (g.K_odd < kKDiv || g.K_odd % kKDiv) return RAD_E_SHAPE;
    g.Nmax = g.N > g.N_odd ? g.N : g.N_odd;
    g.Kmax = g.K > g.K_odd ? g.K : g.K_odd;
    // Checked arithmetic before the grid values narrow to 32 bits.
    if (g.Nmax > kInt32Max || g.Kmax > kInt32Max) return RAD_E_SHAPE;
    g.Kmax_groups = g.Kmax / kGroup;  // a_group is 128 here, and Kmax divides it
    if (g.M > kInt32Max / g.top_k) return RAD_E_SHAPE;
    g.T = g.M * g.top_k;
    g.Arows = (g.cls == W4Class::Gu) ? g.M : g.T;
    g.form = form_for(g.cls, g.M, g.Kmax, bands);
    *out = g;
    return RAD_OK;
}

int validate(const RadArgs* a, const w4_gemv::ArchBands* bands, Geometry* out) {
    if (!a || !out) return RAD_E_INVAL;
    Geometry g;
    const int rc0 = geometry(a->p, a->n_p, bands, &g);
    if (rc0) return rc0;
    // The op's operand positions. The ten-entry schema ends in the optional split operand, which a
    // caller may leave off (the ABI reads a missing trailing entry as absent; the helper passes nine).
    if (a->n_t < n_operands() - 1 || a->n_t > n_operands()) return RAD_E_INVAL;
    const RadTensor* a_t = rad_arg_in(a, 0);
    const RadTensor* as_t = rad_arg_in(a, 1);  // optional in the schema; required by these rows
    const RadTensor* w = rad_arg_in(a, 2);
    const RadTensor* ws = rad_arg_in(a, 3);
    const RadTensor* st = rad_arg_in(a, 4);
    const RadTensor* eo = rad_arg_in(a, 5);
    const RadTensor* wo = rad_arg_in(a, 6);
    const RadTensor* wso = rad_arg_in(a, 7);
    const RadTensor* y = rad_arg_in(a, 8);
    // This pilot does not implement split semantics.
    if (rad_arg_in(a, 9)) return RAD_E_UNSUPPORTED;
    if (!a_t || !as_t || !w || !ws || !st || !eo || !wo || !wso || !y) return RAD_E_INVAL;
    if (a_t->dtype != RAD_F8E4M3 || as_t->dtype != RAD_F32 || y->dtype != RAD_BF16)
        return RAD_E_DTYPE;
    if (st->dtype != RAD_I32 || eo->dtype != RAD_I32) return RAD_E_DTYPE;
    int rc;
    rc = rows_pitch_ge(a_t, g.Kmax, std::numeric_limits<long long>::max(), &g.a_rows, &g.a_pitch,
                       &g.a_width);
    if (rc) return rc;
    if (!aligned16(a_t->data) || g.a_pitch % 16) return RAD_E_ALIGN;
    long long as_pitch = 0;
    rc = rows_pitch_ge(as_t, g.Kmax_groups, std::numeric_limits<long long>::max(), &g.as_rows,
                       &as_pitch, &g.as_width);
    if (rc) return rc;
    long long y_width = 0;
    rc = rows_pitch_ge(y, g.Nmax, g.Nmax, &g.y_rows, &g.y_pitch, &y_width);
    if (rc) return rc;
    const long long live_arows = g.cls == W4Class::Gu ?
        (g.y_rows + g.top_k - 1) / g.top_k : g.y_rows;
    if (g.a_rows < live_arows || g.as_rows < live_arows) return RAD_E_SHAPE;
    rc = route_extent(st, g.y_rows); if (rc) return rc;
    rc = route_extent(eo, g.n_expert + 1); if (rc) return rc;
    // The live extents become 32-bit grid values.
    if (g.y_rows > kInt32Max || g.y_pitch > kInt32Max || g.a_rows > kInt32Max ||
        g.a_pitch > kInt32Max || g.a_width > kInt32Max || g.as_rows > kInt32Max ||
        g.as_width > kInt32Max)
        return RAD_E_SHAPE;
    // The weight tables, per class: the even experts (w / w_scale, width N, K) hold
    // ceil(n_expert / 2), the odd ones (w_odd / w_odd_scale, width N_odd, K_odd) the rest.
    const long long even_cnt = (g.n_expert + 1) / 2;
    const long long odd_cnt = g.n_expert / 2;
    rc = wtab_extent(w, even_cnt, g.N, g.K, 4);
    if (rc) return rc;
    rc = wtab_extent(ws, even_cnt, g.N, g.K / 64, 8);
    if (rc) return rc;
    rc = wtab_extent(wo, odd_cnt, g.N_odd, g.K_odd, 4);
    if (rc) return rc;
    rc = wtab_extent(wso, odd_cnt, g.N_odd, g.K_odd / 64, 8);
    if (rc) return rc;
    g.T = g.y_rows;
    g.Arows = live_arows;
    *out = g;
    return RAD_OK;
}

bool takes(const RadArgs* a, const w4_gemv::ArchBands* bands, Geometry* g) {
    if (validate(a, bands, g) != RAD_OK) return false;
    /* the kernels read the weights through pointer tables and the activation's scales at the activation's own pitch */
    for (int i : {2, 3, 6, 7})
        if (a->t[i].stride[0] != 0) return false;
    const RadTensor& as = a->t[1];
    return as.stride[as.rank - 2] * kGroup == g->a_pitch;
}

}  // namespace r2_w4

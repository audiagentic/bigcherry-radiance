// libr3d-bc's registry: the plugin ABI, its own rows and the rows of its other tables.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "r3d_plugin.h"  // upstream quantiser priority and operand shape
#include "r4d_plugin.h"  // upstream hc_read launchers, scratch size, layout and shape hooks

#include <vector>

#ifdef BC_GROUPED_QUANT_AND_GDP
#include "grouped_quant_and_gdp_rows.h"
#endif
#include "bc_schema_ops.inc"  // generated: the ops of libr4d's row table

namespace {

// hc_read over E4M3 mixing matrices, the row Qwen4's decode graph selects (n 2048, hc 4, lowrank 256, mix e4m3). The launcher, scratch,
// layout and shape hooks are upstream's, unchanged; the row differs from upstream's hc_read_e4m3 in the register cap of
// its kernels (hc_read.hip) and in a gfx1100 geometry bound, n 2048 with hc 4 (Qwen4), where the decode form is the G pair of kernels (hc_read_g_down, hc_up_w): the E4M3 conversion
// below removes hc_up_w's spills there, while the fused kernel the n 2560 shapes use spills more with it, so those stay on libr3, as does inject 0, which takes hc_read_a and spills with it.
const RadConstraint kHcConstraints[] = {
    RAD_CGE("M", 1), RAD_CEQ("n", 2048), RAD_CEQ("hc", 4),
    RAD_CDIV("lowrank", 64), RAD_CLE("lowrank", 512), RAD_CLE("group", 128), RAD_CEQ("inject", 1),
    RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "e4m3"),
};

constexpr RadKernelInfo hc_row(const char* name, const char* op, RadLaunchFn launch, RadShapeFn shape) {
    return {
        name, op, "norm",
        "hc_read with E4M3 mixing matrices (libr4d's unit, register cap set for gfx11)",
        "any M; n 2048; hc 4; inject gains present; lowrank a multiple of 64 up to 512; group 0 or 128",
        "bf16 stream, E4M3 mixing matrices with f32 scales in each row, f32 gain, bf16 out, E4M3 + f32 scale for the twin",
        RAD_DOMAIN_DEVICE, R3D_PRIO_ONLY,
        kHcConstraints, (int)(sizeof(kHcConstraints) / sizeof(kHcConstraints[0])),
        nullptr, 0, nullptr,
        nullptr, nullptr, launch, r4d_rad_hc_read_scratch, r4d_rad_layout_hc_e4m3, r4d_rad_relayout_hc_e4m3,
        shape, r4d_rad_unrelayout_hc_e4m3, nullptr, 0,
    };
}
const RadKernelInfo kHcReadRow = hc_row("hc_read_e4m3_bc", "hc_read", r4d_rad_hc_read, r4d_shape_hc_read);

}  // namespace

// i8a8_rows.cpp: the libr4d int8 GEMM rows (RCS29 S06).
int bc_i8a8_row_count();
const RadKernelInfo* bc_i8a8_row_at(int);
int bc_i8a8_chain(const RadKernelInfo*);
int bc_i8a8_concurrent(const RadKernelInfo*);
// moe_iqr_rows.cpp: the libr4d routed-experts IQR rows (RCS29 S07).
int bc_moe_iqr_row_count();
const RadKernelInfo* bc_moe_iqr_row_at(int);
int bc_moe_iqr_owns(const RadKernelInfo*);
// moe_w4i8_rows.cpp: the libr4d int8-activation routed-experts rows (RCS29 S07c).
int bc_moe_w4i8_row_count();
const RadKernelInfo* bc_moe_w4i8_row_at(int);
int bc_moe_w4i8_owns(const RadKernelInfo*);
// attn_prefill_rows.cpp: the libr4d paged-prefill attention rows of r4d_attn_paged_h256_gqa6 (RCS29 S08a).
int bc_attn_prefill_row_count();
const RadKernelInfo* bc_attn_prefill_row_at(int);
int bc_attn_prefill_owns(const RadKernelInfo*);
// attn_gqa8_bs4_rows.cpp: the libr4d Qwen4 attention rows of r4d_attn_paged_h256_gqa8_bs4 (RCS29 S08d).
int bc_attn_gqa8_row_count();
const RadKernelInfo* bc_attn_gqa8_row_at(int);
int bc_attn_gqa8_owns(const RadKernelInfo*);
// attn_h128_gqa8_rows.cpp: the libr4d h128 gqa-8 attention rows (global and window prefill, global decode) and the query-row body under attn_paged (GLM05).
int bc_attn_h128_gqa8_row_count();
const RadKernelInfo* bc_attn_h128_gqa8_row_at(int);
int bc_attn_h128_gqa8_owns(const RadKernelInfo*);
int bc_attn_h128_gqa8_chain(const RadKernelInfo*);
// attn_h128_gqa16_rows.cpp: the libr4d h128 gqa-16 attention rows (global prefill and decode, and the any-window row), Muse Glimmer at two ranks (GLM02).
int bc_attn_h128_gqa16_row_count();
const RadKernelInfo* bc_attn_h128_gqa16_row_at(int);
int bc_attn_h128_gqa16_owns(const RadKernelInfo*);
int bc_attn_h128_gqa16_chain(const RadKernelInfo*);
// quant_vit_rows.cpp: libr4d's vision-tower attention row and int8 activation quantiser rows (RCS29 S08e part 2).
int bc_quant_vit_row_count();
const RadKernelInfo* bc_quant_vit_row_at(int);
int bc_quant_vit_owns(const RadKernelInfo*);
int bc_quant_vit_chain(const RadKernelInfo*);
// kv_store_rows.cpp: libr4d's KV-store rows kv_store_fp8, kv_store_page16_b16i8 and the fused qk_norm_rope_gate_kv_store_page16_b16i8 (RCS29 S08e part 3).
int bc_kv_store_row_count();
const RadKernelInfo* bc_kv_store_row_at(int);
int bc_kv_store_owns(const RadKernelInfo*);
int bc_kv_store_chain(const RadKernelInfo*);
// moe_bf16_rows.cpp: libr4d's bf16 routed-experts rows router_gemm_topk_scatter_bf16, moe_scatter_i32, moe_gemm_bf16 and moe_gather_bf16 (RCS29 S11).
int bc_moe_bf16_row_count();
const RadKernelInfo* bc_moe_bf16_row_at(int);
int bc_moe_bf16_owns(const RadKernelInfo*);
int bc_moe_bf16_chain(const RadKernelInfo*);
// fused_quant_rows.cpp: libr4d's fused gate / norm quantiser rows (RCS29 S10).
int bc_fused_quant_row_count();
const RadKernelInfo* bc_fused_quant_row_at(int);
int bc_fused_quant_owns(const RadKernelInfo*);
int bc_fused_quant_chain(const RadKernelInfo*);
// dense_gdn_rows.cpp: libr4d's dense bf16 / w2a8 GEMM rows, gdn rows, qsa_score and prefetch (RCS29 S09).
int bc_dense_gdn_row_count();
const RadKernelInfo* bc_dense_gdn_row_at(int);
int bc_dense_gdn_owns(const RadKernelInfo*);
int bc_dense_gdn_chain(const RadKernelInfo*);
// hc_rows.cpp: libr4d's gated-residual rows from a plain-shim copy of the unit (RCS29 S12).
int bc_hc_row_count();
const RadKernelInfo* bc_hc_row_at(int);
int bc_hc_owns(const RadKernelInfo*);
int bc_hc_chain(const RadKernelInfo*);
int bc_attn_decode_row_count();
const RadKernelInfo* bc_attn_decode_row_at(int);
int bc_attn_decode_owns(const RadKernelInfo*);
int bc_attn_decode_chain(const RadKernelInfo*);
// collectives_rows.cpp: libr4d's host-mailbox collective rows (RCS29 collectives).
int bc_collectives_row_count();
const RadKernelInfo* bc_collectives_row_at(int);
int bc_collectives_owns(const RadKernelInfo*);
int bc_collectives_chain(const RadKernelInfo*);
// moe_helper_rows.cpp: the rows the gfx1100 MoE helper selects (RCS29 S13).
int bc_moe_helper_row_count();
const RadKernelInfo* bc_moe_helper_row_at(int);
int bc_moe_helper_owns(const RadKernelInfo*);
int bc_moe_helper_chain(const RadKernelInfo*);
// wfmt_rows.cpp: the Hadamard E4M3 quantiser row the gfx1100 MoE helper selects (RCS29).
int bc_wfmt_row_count();
const RadKernelInfo* bc_wfmt_row_at(int);
int bc_wfmt_owns(const RadKernelInfo*);
int bc_wfmt_chain(const RadKernelInfo*);
// w4_gemv_row.hip: the owned W4NL64 Gemv row over moe_gemm_w4a8_bc (RUM26 S3c); the last table.
int bc_w4_gemv_row_count();
const RadKernelInfo* bc_w4_gemv_row_at(int);
int bc_w4_gemv_owns(const RadKernelInfo*);
int bc_w4_gemv_chain(const RadKernelInfo*);
int bc_iqr_row_count();                  // ../kernel-shared/iqr/iqr_rows.cpp: the owned IQR GEMM rows, gfx1100's here
const RadKernelInfo* bc_iqr_row_at(int);
#ifdef BC_GROUPED_QUANT_AND_GDP
constexpr int kOwnRows = 1 + grouped_quant_and_gdp::count;
#else
constexpr int kOwnRows = 1;
#endif
extern "C" int rad_kernel_count(void);
// The rows moved from libr4d, after the own row (and the grouped rows, where built): the int8 GEMM rows, then the routed-experts IQR rows, then the int8 routed-experts rows, then the paged-prefill attention rows, then the Qwen4 gqa-8 attention rows, then the attention decode rows, then the Flash-Next gqa-12 attention rows, then the vision attention and int8 quantiser rows, then the KV-store rows, then the bf16 routed-experts rows, then the fused quantiser rows, then the dense GEMM / gdn / qsa_score / prefetch rows, then the gated-residual rows.
const RadKernelInfo* moved_row_at(int j) {
    // The last three tables are the helper's rows, the S13 audit's rows and the DeepSeek rows: everything before them is the chain below.
    const int before = rad_kernel_count() - kOwnRows - bc_moe_helper_row_count() - bc_wfmt_row_count() - bc_w4_gemv_row_count() - bc_iqr_row_count();
    if (j >= before + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_w4_gemv_row_count()) return bc_iqr_row_at(j - before - bc_moe_helper_row_count() - bc_wfmt_row_count() - bc_w4_gemv_row_count());
    if (j >= before + bc_moe_helper_row_count() + bc_wfmt_row_count()) return bc_w4_gemv_row_at(j - before - bc_moe_helper_row_count() - bc_wfmt_row_count());
    if (j >= before + bc_moe_helper_row_count()) return bc_wfmt_row_at(j - before - bc_moe_helper_row_count());
    if (j >= before) return bc_moe_helper_row_at(j - before);
    const int n8 = bc_i8a8_row_count();
    const int ni = bc_moe_iqr_row_count();
    const int nw = bc_moe_w4i8_row_count();
    const int na = bc_attn_prefill_row_count();
    const int ng = bc_attn_gqa8_row_count();
    const int nd = bc_attn_decode_row_count();
    const int nh = bc_attn_h128_gqa8_row_count();
    const int n16 = bc_attn_h128_gqa16_row_count();
    const int nv = bc_quant_vit_row_count();
    const int nk = bc_kv_store_row_count();
    const int nm = bc_moe_bf16_row_count();
    const int nq = bc_fused_quant_row_count();
    const int nx = bc_dense_gdn_row_count();
    return j < n8 ? bc_i8a8_row_at(j) : j < n8 + ni ? bc_moe_iqr_row_at(j - n8)
         : j < n8 + ni + nw ? bc_moe_w4i8_row_at(j - n8 - ni)
         : j < n8 + ni + nw + na ? bc_attn_prefill_row_at(j - n8 - ni - nw) : j < n8 + ni + nw + na + ng ? bc_attn_gqa8_row_at(j - n8 - ni - nw - na) : j < n8 + ni + nw + na + ng + nd ? bc_attn_decode_row_at(j - n8 - ni - nw - na - ng) : j < n8 + ni + nw + na + ng + nd + nv ? bc_quant_vit_row_at(j - n8 - ni - nw - na - ng - nd) : j < n8 + ni + nw + na + ng + nd + nv + nk ? bc_kv_store_row_at(j - n8 - ni - nw - na - ng - nd - nv) : j < n8 + ni + nw + na + ng + nd + nv + nk + nm ? bc_moe_bf16_row_at(j - n8 - ni - nw - na - ng - nd - nv - nk) : j < n8 + ni + nw + na + ng + nd + nv + nk + nm + nq ? bc_fused_quant_row_at(j - n8 - ni - nw - na - ng - nd - nv - nk - nm) : j < n8 + ni + nw + na + ng + nd + nv + nk + nm + nq + nx ? bc_dense_gdn_row_at(j - n8 - ni - nw - na - ng - nd - nv - nk - nm - nq) : j < n8 + ni + nw + na + ng + nd + nv + nk + nm + nq + nx + bc_hc_row_count() ? bc_hc_row_at(j - n8 - ni - nw - na - ng - nd - nv - nk - nm - nq - nx) : j < n8 + ni + nw + na + ng + nd + nv + nk + nm + nq + nx + bc_hc_row_count() + nh ? bc_attn_h128_gqa8_row_at(j - n8 - ni - nw - na - ng - nd - nv - nk - nm - nq - nx - bc_hc_row_count()) : j < n8 + ni + nw + na + ng + nd + nv + nk + nm + nq + nx + bc_hc_row_count() + nh + n16 ? bc_attn_h128_gqa16_row_at(j - n8 - ni - nw - na - ng - nd - nv - nk - nm - nq - nx - bc_hc_row_count() - nh) : bc_collectives_row_at(j - n8 - ni - nw - na - ng - nd - nv - nk - nm - nq - nx - bc_hc_row_count() - nh - n16);
}

// Expose only the plugin ABI; the source-included r3dh_* functions remain
// internal.
#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr3d-bc", "0.0.1",
        "BigCherry RDNA3 IQ8R tiled row built from pristine native libr3d sources", "gfx1100",
    };
    return &info;
}
// Upstream's schemas for the ops libr4d's row table names (what libr3 declared) and for any op only a row here names, so that this plugin
// can stand where libr3 stood in a kernel list. Not the whole catalogue: an architecture picks graph forms by whether an op is declared.
static const RadKernelSchemaSubset& bc_schemas() {
    static const RadKernelSchemaSubset sub = [] {
        std::vector<RadKernelInfo> named;
        for (const char* op : kBcLibr4dOps) {
            RadKernelInfo row{};
            row.name = row.op = op;
            named.push_back(row);
        }
        for (int i = 0; i < rad_kernel_count(); ++i) named.push_back(*rad_kernel_at(i));
        return rad_build_kernel_schema_subset(named.data(), static_cast<int>(named.size()));
    }();
    return sub;
}
extern "C" int rad_kernel_schema_count(void) { return bc_schemas().count; }
// As libr4d does: this library leaves ops to the generic GPU library (rope, cast, the samplers and the like), so the loader brings
// one in under a --kernels list that names none. Without this, a list with no libr3 resolves those bands to no kernel.
extern "C" int rad_plugin_uses_generic(void) { return 1; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i >= 0 && i < bc_schemas().count ? bc_schemas().items[i] : nullptr; }
extern "C" int rad_kernel_count(void) { return kOwnRows + bc_i8a8_row_count() + bc_moe_iqr_row_count() + bc_moe_w4i8_row_count() + bc_attn_prefill_row_count() + bc_attn_gqa8_row_count() + bc_attn_decode_row_count() + bc_attn_h128_gqa8_row_count() + bc_attn_h128_gqa16_row_count() + bc_quant_vit_row_count() + bc_kv_store_row_count() + bc_moe_bf16_row_count() + bc_fused_quant_row_count() + bc_dense_gdn_row_count() + bc_hc_row_count() + bc_collectives_row_count() + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_w4_gemv_row_count() + bc_iqr_row_count(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef BC_GROUPED_QUANT_AND_GDP
    if (i >= 1 && i < kOwnRows) return &grouped_quant_and_gdp::rows[i-1];
#endif
    return i == 0 ? &kHcReadRow : moved_row_at(i - kOwnRows); }
// Concurrent: 1 for the rows that replace libr3's rows of the same job and carry their answer (the libr4d rule: a row that touches only its
// operands and its scratch): the moved rows. The own hc_read row answers 0 as before, since it is served in
// production already and a change needs its own measurement (S13 checklist: compare every row's concurrent and chain answer with the libr3 row it
// replaces). Chain: only the rows whose libr4d launch emits chained kernel forms (i8a8_rows.cpp, hc_read_e4m3_bc: Qwen4 decode
// 253.0 -> 263.8 tok/s with chain 2, text identical, docs/evidence/2026-12-08-rcs29-hc-read-chain). Which shipped configurations reach a row is not written in comments: tools/tests/release/test_libr3d_bc_own_rows.py
// derives it from the served graphs.
extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && (bc_i8a8_concurrent(k) || bc_moe_iqr_owns(k) || bc_moe_w4i8_owns(k) || bc_attn_prefill_owns(k) || bc_attn_gqa8_owns(k) || bc_attn_decode_owns(k) || bc_attn_h128_gqa8_owns(k) || bc_attn_h128_gqa16_owns(k) || bc_quant_vit_owns(k) || bc_kv_store_owns(k) || bc_moe_bf16_owns(k) || bc_fused_quant_owns(k) || bc_dense_gdn_owns(k) || bc_moe_helper_owns(k) || bc_wfmt_owns(k) || bc_w4_gemv_owns(k)) ? 1 : 0;
}
extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && bc_collectives_owns(k);
}
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k == &kHcReadRow ? 2 : bc_moe_helper_chain(k) || bc_w4_gemv_chain(k) ? 2 : bc_wfmt_chain(k) ? 2 : bc_i8a8_chain(k) ? 2 : bc_moe_iqr_owns(k) || bc_moe_w4i8_owns(k) ? 2 : bc_attn_h128_gqa8_chain(k) || bc_attn_h128_gqa16_chain(k) || bc_attn_decode_chain(k) || bc_quant_vit_chain(k) || bc_kv_store_chain(k) || bc_moe_bf16_chain(k) || bc_fused_quant_chain(k) || bc_dense_gdn_chain(k) || bc_hc_chain(k) || bc_collectives_chain(k) ? 2 : 0;
}
#pragma GCC visibility pop

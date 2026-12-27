// libr3d-bc's registry: the plugin ABI, its own rows and the rows of its other tables.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "r3d_plugin.h"  // upstream quantiser priority and operand shape
#include "r4d_plugin.h"  // libr4d's priority names

#include <vector>

#ifdef BC_GROUPED_QUANT_AND_GDP
#include "grouped_quant_and_gdp_rows.h"
#endif
#include "bc_schema_ops.inc"  // generated: the ops of libr4d's row table

// dense/i8a8_rows.cpp: the libr4d int8 GEMM rows (RCS29 S06).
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
// dense/fused_quant_rows.cpp: libr4d's fused gate / norm quantiser rows (RCS29 S10).
int bc_fused_quant_row_count();
const RadKernelInfo* bc_fused_quant_row_at(int);
int bc_fused_quant_owns(const RadKernelInfo*);
int bc_fused_quant_chain(const RadKernelInfo*);
// dense/dense_gdn_rows.cpp: libr4d's dense bf16 / w2a8 GEMM rows, gdn rows, qsa_score and prefetch (RCS29 S09).
int bc_dense_gdn_row_count();
const RadKernelInfo* bc_dense_gdn_row_at(int);
int bc_dense_gdn_owns(const RadKernelInfo*);
int bc_dense_gdn_chain(const RadKernelInfo*);
// residual/hc_rows.cpp: libr4d's gated-residual rows from a plain-shim copy of the unit (RCS29 S12).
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
// packed_rows.cpp: the packed 16/8 cache rows at head 256, page 4 (RSC46); after the IQR rows.
int bc_packed_row_count();
const RadKernelInfo* bc_packed_row_at(int);
int bc_packed_owns(const RadKernelInfo*);
int bc_packed_chain(const RadKernelInfo*);
int bc_iqr_row_count();                  // ../kernel-shared/iqr/iqr_rows.cpp: the owned IQR GEMM rows, gfx1100's here
const RadKernelInfo* bc_iqr_row_at(int);
#ifdef BC_GROUPED_QUANT_AND_GDP
constexpr int kOwnRows = grouped_quant_and_gdp::count;
#else
constexpr int kOwnRows = 0;
#endif
extern "C" int rad_kernel_count(void);
// The rows moved from libr4d, after the own row (and the grouped rows, where built): the int8 GEMM rows, then the routed-experts IQR rows, then the int8 routed-experts rows, then the paged-prefill attention rows, then the attention decode rows, then the Flash-Next gqa-12 attention rows, then the vision attention and int8 quantiser rows, then the KV-store rows, then the bf16 routed-experts rows, then the fused quantiser rows, then the dense GEMM / gdn / qsa_score / prefetch rows, then the gated-residual rows.
const RadKernelInfo* moved_row_at(int j) {
    // The last three tables are the helper's rows, the S13 audit's rows and the DeepSeek rows: everything before them is the chain below.
    const int before = rad_kernel_count() - kOwnRows - bc_moe_helper_row_count() - bc_wfmt_row_count() - bc_w4_gemv_row_count() - bc_iqr_row_count() - bc_packed_row_count();
    if (j >= rad_kernel_count() - kOwnRows - bc_packed_row_count()) return bc_packed_row_at(j - (rad_kernel_count() - kOwnRows - bc_packed_row_count()));
    if (j >= before + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_w4_gemv_row_count()) return bc_iqr_row_at(j - before - bc_moe_helper_row_count() - bc_wfmt_row_count() - bc_w4_gemv_row_count());
    if (j >= before + bc_moe_helper_row_count() + bc_wfmt_row_count()) return bc_w4_gemv_row_at(j - before - bc_moe_helper_row_count() - bc_wfmt_row_count());
    if (j >= before + bc_moe_helper_row_count()) return bc_wfmt_row_at(j - before - bc_moe_helper_row_count());
    if (j >= before) return bc_moe_helper_row_at(j - before);
    const int n8 = bc_i8a8_row_count();
    const int ni = bc_moe_iqr_row_count();
    const int nw = bc_moe_w4i8_row_count();
    const int na = bc_attn_prefill_row_count();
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
         : j < n8 + ni + nw + na ? bc_attn_prefill_row_at(j - n8 - ni - nw) : j < n8 + ni + nw + na + nd ? bc_attn_decode_row_at(j - n8 - ni - nw - na) : j < n8 + ni + nw + na + nd + nv ? bc_quant_vit_row_at(j - n8 - ni - nw - na - nd) : j < n8 + ni + nw + na + nd + nv + nk ? bc_kv_store_row_at(j - n8 - ni - nw - na - nd - nv) : j < n8 + ni + nw + na + nd + nv + nk + nm ? bc_moe_bf16_row_at(j - n8 - ni - nw - na - nd - nv - nk) : j < n8 + ni + nw + na + nd + nv + nk + nm + nq ? bc_fused_quant_row_at(j - n8 - ni - nw - na - nd - nv - nk - nm) : j < n8 + ni + nw + na + nd + nv + nk + nm + nq + nx ? bc_dense_gdn_row_at(j - n8 - ni - nw - na - nd - nv - nk - nm - nq) : j < n8 + ni + nw + na + nd + nv + nk + nm + nq + nx + bc_hc_row_count() ? bc_hc_row_at(j - n8 - ni - nw - na - nd - nv - nk - nm - nq - nx) : j < n8 + ni + nw + na + nd + nv + nk + nm + nq + nx + bc_hc_row_count() + nh ? bc_attn_h128_gqa8_row_at(j - n8 - ni - nw - na - nd - nv - nk - nm - nq - nx - bc_hc_row_count()) : j < n8 + ni + nw + na + nd + nv + nk + nm + nq + nx + bc_hc_row_count() + nh + n16 ? bc_attn_h128_gqa16_row_at(j - n8 - ni - nw - na - nd - nv - nk - nm - nq - nx - bc_hc_row_count() - nh) : bc_collectives_row_at(j - n8 - ni - nw - na - nd - nv - nk - nm - nq - nx - bc_hc_row_count() - nh - n16);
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
extern "C" int rad_kernel_count(void) { return kOwnRows + bc_i8a8_row_count() + bc_moe_iqr_row_count() + bc_moe_w4i8_row_count() + bc_attn_prefill_row_count() + bc_attn_decode_row_count() + bc_attn_h128_gqa8_row_count() + bc_attn_h128_gqa16_row_count() + bc_quant_vit_row_count() + bc_kv_store_row_count() + bc_moe_bf16_row_count() + bc_fused_quant_row_count() + bc_dense_gdn_row_count() + bc_hc_row_count() + bc_collectives_row_count() + bc_moe_helper_row_count() + bc_wfmt_row_count() + bc_w4_gemv_row_count() + bc_iqr_row_count() + bc_packed_row_count(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
#ifdef BC_GROUPED_QUANT_AND_GDP
    if (i >= 0 && i < kOwnRows) return &grouped_quant_and_gdp::rows[i];
#endif
    return i < 0 ? nullptr : moved_row_at(i - kOwnRows); }
// Concurrent: 1 for the rows that replace libr3's rows of the same job and carry their answer (the libr4d rule: a row that touches only its
// operands and its scratch): the moved rows. The two E4M3 hc rows answer 1 and chain 1, as libr3d's rows of the same names do (measured served,
// docs/evidence/2026-12-26-rsc46-v2-hc). hc_read_bf16 answers 0. Chain: only the rows whose launch emits chained kernel forms (dense/i8a8_rows.cpp and the
// other tables). Which shipped configurations reach a row is not written in comments: tools/tests/release/test_libr3d_bc_own_rows.py derives it from
// the served graphs.
extern "C" int rad_kernel_concurrent(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && (bc_hc_chain(k) || bc_packed_owns(k) || bc_i8a8_concurrent(k) || bc_moe_iqr_owns(k) || bc_moe_w4i8_owns(k) || bc_attn_prefill_owns(k) || bc_attn_decode_owns(k) || bc_attn_h128_gqa8_owns(k) || bc_attn_h128_gqa16_owns(k) || bc_quant_vit_owns(k) || bc_kv_store_owns(k) || bc_moe_bf16_owns(k) || bc_fused_quant_owns(k) || bc_dense_gdn_owns(k) || bc_moe_helper_owns(k) || bc_wfmt_owns(k) || bc_w4_gemv_owns(k)) ? 1 : 0;
}
extern "C" int rad_kernel_collective(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return k && bc_collectives_owns(k);
}
extern "C" int rad_kernel_chain(int i) {
    const RadKernelInfo* k = rad_kernel_at(i);
    return bc_packed_owns(k) ? bc_packed_chain(k) : bc_hc_chain(k) ? bc_hc_chain(k) : bc_moe_helper_chain(k) || bc_w4_gemv_chain(k) ? 2 : bc_wfmt_chain(k) ? 2 : bc_i8a8_chain(k) ? 2 : bc_moe_iqr_owns(k) || bc_moe_w4i8_owns(k) ? 2 : bc_attn_h128_gqa8_chain(k) || bc_attn_h128_gqa16_chain(k) || bc_attn_decode_chain(k) || bc_quant_vit_chain(k) || bc_kv_store_chain(k) || bc_moe_bf16_chain(k) || bc_fused_quant_chain(k) || bc_dense_gdn_chain(k) || bc_collectives_chain(k) ? 2 : 0;
}
#pragma GCC visibility pop

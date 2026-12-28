// NCK03. Included when the gfx1100 plugin has uneven ownership support. Keep the
// launchers, constraints and scratch/shape hooks paired with libr4d's rows.
// No chained or concurrent launches until those paths have device evidence.
#pragma once
#include "r4d_plugin.h"
#include "r3d_plugin.h"
#include "rad_row_macros.h"

extern "C" {
int bc_moe_mxfp4_gate(const RadArgs*, RadStream);
int r4d_rad_router_sigmoid_gemm_topk_scatter_init(const RadParam*, int, int, int, void**);
void r4d_rad_router_sigmoid_gemm_topk_scatter_fini(void*);
int r4d_rad_router_sigmoid_gemm_topk_scatter(const RadArgs*, RadStream);
int r4d_shape_router_sigmoid_gemm_topk_scatter(const RadParam*, int, int, RadOpdDesc*);
}

#include "../kernel-shared/mxfp4/bc_mxfp4.h"
#include "nck_limits.h"
namespace grouped_quant_and_gdp {
// Both launchers consume the same canonical MXFP4 planes and group-32
// activations. Operand 8 is the BF16 output in sorted (M * top_k) order.
// Limit the native 16-row run-walk to prefill. At small M its mostly empty
// tiles were the dominant cost on both XTX ranks.
inline int grouped_mx(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    if (a->t[8].shape[0] > nck_limits::small_routes) return r3d_rad_moe_gemm_mxfp4a8(a, stream);
    return r4d_rad_moe_mxfp4(a, stream);
}

constexpr RadConstraint router[] = {
    C_GE("M",1), C_LE("M",nck_limits::small_tokens), C_DIV("K",16), C_GE("n_expert",1), C_LE("n_expert",512),
    C_EQ("top_k",nck_limits::top_k), C_IN("dtype","bf16"),
};
constexpr RadConstraint gather[] = {C_GE("M",1), C_LE("M",256), C_GE("n",1), C_EQ("top_k",nck_limits::top_k), C_IN("dtype","bf16")};
constexpr RadConstraint inverse[] = {
    C_GE("M",1), C_GE("n_expert",1), C_LE("n_expert",512), C_EQ("top_k",nck_limits::top_k),
};
constexpr RadConstraint update[] = {
    C_EQ("head_k",128), C_GE("head_v",32), C_LE("head_v",128), C_DIV("head_v",32),
    C_GE("householder",1), C_LE("householder",4), C_GE("heads",1), C_LE("heads",65535),
    C_IN("mode","prefill verify"), C_IN("dtype","bf16"),
};
constexpr RadConstraint unary[] = {C_GE("M",1), C_GE("n",1), C_IN("dtype","bf16")};
constexpr RadConstraint fp8[] = {C_DIV("n",32), C_EQ("group",32), C_IN("dtype","bf16")};
constexpr RadConstraint had[] = {C_DIV("n",128), C_EQ("group",128), C_IN("dtype","bf16")};
constexpr RadConstraint wide[] = {
    C_GE("M",1), C_GE("n",1), C_GE("streams",1), C_LE("streams",8), C_IN("dtype","bf16"),
};
constexpr RadConstraint rotated[] = {
    C_GE("M",1), C_DIV("n",128), C_GE("streams",1), C_LE("streams",8), C_EQ("group",128), C_IN("dtype","bf16"),
};
constexpr RadConstraint gate[] = {
    C_GE("M",1), C_DIV("n",128), C_EQ("head_dim",64), C_EQ("group",128), C_IN("dtype","bf16"),
};
#define GROUPED_ROW(op, suffix, family, constraints, scratch, shape) \
    ROW_DEV_NOTUNE(#op suffix "_bc", #op, family, #op, #constraints, "bf16", \
                   R4D_PRIO_ONLY, constraints, r4d_rad_##op, scratch, nullptr, nullptr, shape, nullptr, nullptr, 0)
const RadKernelInfo rows[] = {
    ROW_DEV_NOTUNE("moe_gemm_mxfp4a8_bc", "moe_gemm_q", "moe",
        "Grouped up and down", "group 32", "mxfp4a8", 85, mxfp4::mx,
        grouped_mx, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, r4d_shape_moe_mxfp4),
    ROW_DEV_NOTUNE("moe_mxfp4_relu2_fp8_bc", "moe_gemm_q_relu2_fp8", "moe",
        "Fused grouped up projection and squared ReLU", "group 32", "mxfp4a8", 85, mxfp4::fused,
        bc_moe_mxfp4_gate, nullptr, r4d_rad_layout_moe_mxfp4, nullptr, mxfp4::shape_moe_mxfp4_relu2_fp8),
    GROUPED_ROW(moe_gather_inv, "", "moe",gather,nullptr,r4d_shape_moe_gather_inv),
    ROW_DEV("router_sigmoid_gemm_topk_scatter_top10_bc", "router_sigmoid_gemm_topk_scatter", "moe",
        "Grouped sigmoid routing with correction bias", "top 10", "bf16", R4D_PRIO_ONLY, router,
        NOTUNE, r4d_rad_router_sigmoid_gemm_topk_scatter_init, r4d_rad_router_sigmoid_gemm_topk_scatter_fini,
        r4d_rad_router_sigmoid_gemm_topk_scatter, nullptr, nullptr, nullptr, r4d_shape_router_sigmoid_gemm_topk_scatter),
    ROW_DEV_NOTUNE("moe_scatter_inv_bc", "moe_scatter_inv", "moe",
        "Grouped inverse scatter", "top 10", "i32", R4D_PRIO_ONLY, inverse,
        r4d_rad_moe_scatter_inv, r4d_rad_moe_scatter_scratch, nullptr, nullptr, r4d_shape_moe_scatter_inv),
    GROUPED_ROW(gdp_update, "", "gdn",update,nullptr,nullptr),
    GROUPED_ROW(gdp_gate_norm_had_quant_i8g, "", "quant",gate,nullptr,r4d_shape_gdp_gate_norm_had_quant_i8g),
    GROUPED_ROW(relu2_clamped_quant_fp8, "_g32", "quant",fp8,nullptr,r4d_shape_relu2_clamped_quant_fp8),
    GROUPED_ROW(relu2_clamped_had_quant_i8g, "", "quant",had,nullptr,r4d_shape_relu2_clamped_had_quant_i8g),
    GROUPED_ROW(quant_act_fp8, "_g32", "quant",fp8,nullptr,r4d_shape_quant_act_fp8),
    GROUPED_ROW(wres_read, "", "norm",wide,nullptr,r4d_shape_wres_read),
    GROUPED_ROW(wres_read_had_quant_i8g, "", "quant",rotated,nullptr,r4d_shape_wres_read_had_quant_i8g),
    GROUPED_ROW(wres_read_had_quant_i8g_dual, "", "quant",rotated,nullptr,r4d_shape_wres_read_had_quant_i8g_dual),
    GROUPED_ROW(wres_write, "", "norm",wide,nullptr,r4d_shape_wres_write),
};
#undef GROUPED_ROW
constexpr int count = NELEM(rows);
} // namespace grouped_quant_and_gdp

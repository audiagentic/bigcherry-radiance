// libr3d-bc's owned W4NL64 Gemv row for gfx1100 (RUM26 S3c): moe_gemm_q's w4nl64a8h row over this library's moe_gemm_w4a8_bc (the base, registered in moe_helper_rows.cpp).
// Inside the card's measured band of M (kernel-shared/w4/w4_gemv_bands.h, per class) it runs the streaming Gemv kernel the remote-MoE helper used to carry privately; for every
// other M, class or operand form it launches the base, so the stored weights, layout hooks and scratch are libr4d's and the output outside the band is the base's own.
#include "../kernel-shared/w4/r2_w4_gemv_launch.h"
#include "r4d_plugin.h"

const RadKernelInfo* bc_moe_helper_row_at(int);   // moe_helper_rows.cpp: row 0 is moe_gemm_w4a8_bc

namespace {

const RadKernelInfo* grouped = nullptr;   /* moe_gemm_w4a8_bc: what the Gemv form does not take goes to it */

int launch(const RadArgs* a, RadStream stream) {
    r2_w4::Geometry g;
    if (!r2_w4::takes(a, r2_w4::device_bands(), &g) || g.form != r2_w4::W4Form::Gemv) return grouped->launch(a, stream);
    auto s = reinterpret_cast<hipStream_t>(stream);
    if (g.cls == r2_w4::W4Class::Gu) r2_w4::launch_gemv_form<true>(a, g, s);
    else r2_w4::launch_gemv_form<false>(a, g, s);
    return r2_w4::finish_zero_fill(a, g, s);
}

RadKernelInfo info;
/* No ceiling on M: the remote-MoE helper selects its moe_gemm_q row once, at its row capacity, and launches it at every row count, so a row
 * that declined large M would never serve a small lane. launch() takes the band per call. */
const RadConstraint constraints[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", r2_w4::kNDiv), RAD_CDIV("K", r2_w4::kKDiv), RAD_CGE("n_expert", 1),
    RAD_CLE("n_expert", r2_w4::kMaxExpert), RAD_CGE("top_k", 1), RAD_CLE("top_k", r2_w4::kMaxTopK), RAD_CEQ("group", r2_w4::kGroup),
    RAD_CIN("dtype", "w4nl64a8h"),
};

}  // namespace

int bc_w4_gemv_row_count() { return 1; }
const RadKernelInfo* bc_w4_gemv_row_at(int i) {
    if (i != 0) return nullptr;
    const RadKernelInfo* base = bc_moe_helper_row_at(0);
    grouped = base;
    info = *base;
    info.name = "moe_gemm_w4a8_gemv_bc";
    info.computes = "w4nl64a8h small-M decode: the streaming Gemv inside the card's measured band of M, moe_gemm_w4a8_bc outside it";
    info.shape = "N a multiple of 256, K of 128, group 128, any M; other operand forms and the M the band excludes go to moe_gemm_w4a8_bc";
    info.dtypes = "w4nl64a8h";
    info.priority = base->priority + 1;
    info.constraints = constraints;
    info.n_constraints = (int)(sizeof constraints / sizeof constraints[0]);
    info.launch = launch;
    return &info;
}
int bc_w4_gemv_owns(const RadKernelInfo* k) { return k == &info; }
int bc_w4_gemv_chain(const RadKernelInfo* k) { return k == &info; }   // libr4d's answer for moe_gemm_w4a8 (chain 2)

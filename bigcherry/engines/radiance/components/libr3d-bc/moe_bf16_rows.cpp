// libr4d's bf16 routed-experts rows (RCS29 S11): router_gemm_topk_scatter_bf16, moe_scatter_i32, moe_gemm_bf16 and moe_gather_bf16. The launchers are libr4d's, from the unit
// r4d_moe (built in units/moe.hip, the same wrapper and text the quantised-experts rows of moe_iqr_rows.cpp and moe_w4i8_rows.cpp use). libr3 builds the same unit through its
// native/r4d_moe.hip.rw, whose blocks (the w4nl64a8h gfx11 inner loops and r3_moe_settings' form bits, read only inside the moe_gemm_q launch) touch the quantised kernels;
// the kernels behind these four rows (moe_gemm_bf16_kernel, the gather and scatter kernels, router_topk*_kernel and router_gemm_topk_scatter_kernel) assemble to the same
// code in both builds, symbol by symbol (docs/evidence/2026-12-08-rcs29-moe-bf16-rows). Constraints, priority (R4D_PRIO_ONLY), strings, scratch hooks, init / fini of the
// router row and operand shapes are libr4d's, field for field; no row has a tunable, a layout hook or a fusion hook. Concurrent 1 is libr4d's answer; chain 2 for the
// router, grouped GEMM and gather rows (libr4d's kChained), 0 for the sort. The router's K-split default is r4d_cfg.cpp's.
// tools/tests/release/test_moe_bf16_rows_in_libr3d_bc.py compares this table with libr4d's after macro expansion, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

namespace {

const RadConstraint k_router_gemm_topk_scatter_bf16[] = {
    RAD_CGE("M", 1), RAD_CLE("M", 64), RAD_CDIV("K", 16), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 512), RAD_CGE("top_k", 1), RAD_CLE("top_k", 32), RAD_CIN("dtype", "bf16"),
};

const RadConstraint k_moe_gemm_bf16[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 64), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536), RAD_CGE("top_k", 1), RAD_CIN("dtype", "bf16"),
};

const RadConstraint k_moe_gather_bf16[] = {
    RAD_CGE("M", 1), RAD_CGE("n", 1), RAD_CGE("top_k", 1), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"router_gemm_topk_scatter_bf16_bc", "router_gemm_topk_scatter", "moe",
     "the router GEMM, its top-k and the stable counting sort in one launch -- the last workgroup of the GEMM ranks -- and optionally the shared expert's one-column gate beside it",
     "M <= 64 and M*top_k <= 1024; n_expert <= 512, top_k <= min(n_expert, 32); K a multiple of 16 times the split the bf16 skinny GEMM's law picks",
     "bf16 activation and weights, fp32 accumulate; bf16 logits, gate and weights, i32 ids, sorted slots, offsets and counts out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_router_gemm_topk_scatter_bf16, (int)(sizeof(k_router_gemm_topk_scatter_bf16) / sizeof(k_router_gemm_topk_scatter_bf16[0])), nullptr, 0, nullptr, r4d_rad_router_gemm_topk_scatter_init, r4d_rad_router_gemm_topk_scatter_fini,
     r4d_rad_router_gemm_topk_scatter, nullptr, nullptr, nullptr, r4d_shape_router_gemm_topk_scatter, nullptr, nullptr, 0},
    {"moe_gemm_bf16_bc", "moe_gemm", "moe",
     "the grouped GEMM with unquantised experts: one run of expert-sorted rows a block, bf16 WMMA over an LDS-staged 64-deep K pass with the next one prefetched in registers",
     "N a multiple of 64, K a multiple of 64; the 16-row decode tiles and the 32-row run-aligned prefill tiles of moe_gemm_q, by the same rule",
     "bf16 activation, bf16 weight as the checkpoint stores it ([N, K] row-major, no layout hook), f32 accumulate over the whole of K, bf16 out rounded to nearest-even",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_moe_gemm_bf16, (int)(sizeof(k_moe_gemm_bf16) / sizeof(k_moe_gemm_bf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_moe_gemm_bf16, r4d_rad_moe_gemm_bf16_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
    {"moe_gather_bf16_bc", "moe_gather", "moe",
     "the weighted scatter back to token order, summing a token's slots in ascending slot order",
     "any M and n; the inverse permutation is built in scratch rather than searched",
     "bf16 in and out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_moe_gather_bf16, (int)(sizeof(k_moe_gather_bf16) / sizeof(k_moe_gather_bf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_moe_gather, r4d_rad_moe_gather_scratch, nullptr, nullptr, r4d_shape_moe_gather, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "router_gemm_topk_scatter_bf16_bc",
    "moe_gemm_bf16_bc",
    "moe_gather_bf16_bc",
};

}  // namespace

int bc_moe_bf16_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_moe_bf16_row_at(int i) { return i >= 0 && i < bc_moe_bf16_row_count() ? &kRows[i] : nullptr; }
int bc_moe_bf16_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_moe_bf16_chain(const RadKernelInfo* k) {
    if (!bc_moe_bf16_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

// The routed-experts IQR GEMM rows of libr4d's unit r4d_moe_iqr (built in units/moe_iqr.hip, libr4d's text through the shim), served from here
// instead of libr3 (RCS29 S07). Constraints, priority, launchers, scratch hook and layout hooks (r4d_iqr_layout.cpp, compiled here) are libr4d's;
// concurrent 1 and chain 2 are libr4d's answers (r4d_rows.cpp lists both rows in kChained).
#include "rad_abi.h"
#include "r4d_plugin.h"

namespace {

const RadConstraint kMoeIqr[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 16), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 512),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128), RAD_CIN("dtype", "i8a8h"), RAD_CIN("a_group", "128 256"),
};

constexpr const char* kCompat = "N a multiple of 16 per part with whole trellis runs across the weight, K a multiple of 128, group 128, at most 512 experts; a computed "
                                "trellis (tcq_code=mad) of one to six bits under one f32 scale a row";
constexpr const char* kDtypes = "i8 activation with an f32 scale per (row, 128 or 256 of K), each expert an IQR weight (codes, the code's constants) "
                                "and its scales (f32 a row, f32 a 128-K block), /fwht128 against had_quant_act_i8g's activation; bf16 out, the "
                                "product within f32 rounding";

const RadKernelInfo kRows[] = {
    {"moe_gemm_iqr_bc", "moe_gemm_q", "moe",
     "moe_gemm_q over experts stored as IQR weights, each at its codes' width in VRAM: a block serves one run of up to sixteen sorted rows against a "
     "group of the expert's 16-row tiles, a wave decoding each 128-K unit of its tile into int8 fragments through its own LDS just before the unit's "
     "WMMA steps against the run's activation rows; the (tile, run) grid inside the decode band, the run map in the op's scratch above it",
     kCompat, kDtypes, RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeIqr, (int)(sizeof(kMoeIqr) / sizeof(kMoeIqr[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_moe_gemm_iqr, r4d_rad_moe_gemm_iqr_scratch, r4d_rad_layout_moe_iqr, r4d_rad_relayout_moe_iqr, nullptr, r4d_rad_unrelayout_moe_iqr,
     nullptr, 0},
};

}  // namespace

int bc_moe_iqr_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_moe_iqr_row_at(int i) { return i >= 0 && i < bc_moe_iqr_row_count() ? &kRows[i] : nullptr; }
int bc_moe_iqr_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }

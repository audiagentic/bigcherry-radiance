// libr4d's gated-residual rows (RCS29 S12): hc_enter_bf16, hc_write_bf16, mtp_enter_e4m3, hc_read_bf16, hc_write_read_e4m3 and hc_read_e4m3 (named hc_read_e4m3_general_bc: the
// name hc_read_e4m3_bc is the narrower row in registry.cpp). Their launchers, scratch sizes, layout and shape hooks are libr4d's r4d_hc_bf16 unit, built a SECOND time as
// units/hc_pristine.hip: the text unchanged through bc_gfx11_compat.h alone, with no register cap and no E4M3 conversion override (the capped build of the same unit is
// hc_read.hip, the Qwen4 n 2048 row). With the shim headers alone the unit assembles to the same text as libr3's build for all 512 kernels (unit_asm_compare.py --symbol, docs/evidence/
// 2026-12-08-rcs29-hc-rows), so these rows replace libr3's with no measurement window. The second copy's extern "C" names carry the suffix _p (macros in the wrapper), so it does not
// clash with hc_read.hip. Constraints, priority (R4D_PRIO_ONLY), strings and operand shapes are libr4d's, field for field (test_hc_rows_in_libr3d_bc.py, with the suffix stripped
// from the launch and scratch names); there is no tunable, fusion hook or init/fini. libr4d answers concurrent 0 for every hc_ and mtp_enter row (kStateful), so none of these is
// in registry.cpp's concurrent answer; chain 2 is hc_enter_bf16, mtp_enter_e4m3 and hc_read_e4m3. Radiance 2.7.0 also chains hc_write_bf16, hc_read_bf16 and hc_write_read_e4m3 on gfx12; they are not measured on gfx11 and stay unchained here.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

extern "C" {
int r4d_rad_hc_read_p(const RadArgs*, RadStream);
int r4d_rad_hc_write_read_p(const RadArgs*, RadStream);
int64_t r4d_rad_hc_read_scratch_p(const RadArgs*);
}

namespace {

const RadConstraint k_hc_read_bf16[] = {
    RAD_CGE("M", 1), RAD_CDIV("n", 128), RAD_CLE("n", 7552), RAD_CGE("hc", 2), RAD_CLE("hc", 4), RAD_CGE("lowrank", 1), RAD_CLE("group", 128), RAD_CLE("inject", 1), RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "bf16"),
};

const RadConstraint k_hc_read_e4m3_general[] = {
    RAD_CGE("M", 1), RAD_CDIV("n", 512), RAD_CLE("n", 7552), RAD_CGE("hc", 2), RAD_CLE("hc", 4), RAD_CDIV("lowrank", 64), RAD_CLE("lowrank", 512), RAD_CLE("group", 128), RAD_CLE("inject", 1), RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "e4m3"),
};

const RadConstraint k_hc_write_read_e4m3[] = {
    RAD_CGE("M", 1), RAD_CDIV("n", 512), RAD_CLE("n", 7552), RAD_CGE("hc", 2), RAD_CLE("hc", 4), RAD_CDIV("lowrank", 64), RAD_CLE("lowrank", 512), RAD_CLE("group", 128), RAD_CLE("inject", 1), RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "e4m3"),
};

const RadKernelInfo kRows[] = {
    {"hc_read_bf16_bc", "hc_read", "norm",
     "grouped rmsnorm, the low-rank read gate, the stream mean, the per-branch write gains and the fp8 twin of the block input -- in two launches",
     "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
     "bf16 stream and mixing matrices, f32 gain, bf16 out, E4M3 + f32 scale for the optional twin",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_hc_read_bf16, (int)(sizeof(k_hc_read_bf16) / sizeof(k_hc_read_bf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_hc_read_p, r4d_rad_hc_read_scratch_p, nullptr, nullptr, r4d_shape_hc_read, nullptr, nullptr, 0},
    {"hc_read_e4m3_general_bc", "hc_read", "norm",
     "hc_read with the two mixing matrices stored as E4M3 rows -- half their bytes, the largest weight stream a decode step reads after the experts -- in the same two launches",
     "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
     "bf16 stream, E4M3 mixing matrices with f32 scales in each row (128-column groups for mix_down, a quarter row for mix_up), f32 gain, bf16 out, E4M3 + f32 scale for the twin",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_hc_read_e4m3_general, (int)(sizeof(k_hc_read_e4m3_general) / sizeof(k_hc_read_e4m3_general[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_hc_read_p, r4d_rad_hc_read_scratch_p, r4d_rad_layout_hc_e4m3, r4d_rad_relayout_hc_e4m3, r4d_shape_hc_read, r4d_rad_unrelayout_hc_e4m3, nullptr, 0},
    {"hc_write_read_e4m3_bc", "hc_write_read", "norm",
     "the previous connection's hc_write and hc_read_e4m3 in one op, in the read's kernels and bytes: the write folded into kernel A where the read's rule picks a per-row form (one launch fewer), in front of decode forms G and S and the tiled forms",
     "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
     "as hc_read_e4m3, plus bf16 inj_prev",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_hc_write_read_e4m3, (int)(sizeof(k_hc_write_read_e4m3) / sizeof(k_hc_write_read_e4m3[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_hc_write_read_p, r4d_rad_hc_read_scratch_p, r4d_rad_layout_hc_e4m3, r4d_rad_relayout_hc_e4m3, r4d_shape_hc_write_read, r4d_rad_unrelayout_hc_e4m3, nullptr, 0},
};

const char* const kChainedRows[] = {
    "hc_read_e4m3_general_bc",
};

}  // namespace

int bc_hc_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_hc_row_at(int i) { return i >= 0 && i < bc_hc_row_count() ? &kRows[i] : nullptr; }
int bc_hc_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_hc_chain(const RadKernelInfo* k) {
    if (!bc_hc_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

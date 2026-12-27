// libr3d-bc's gated-residual rows. hc_read_bf16_bc is libr4d's (RCS29 S12): its launcher, scratch size and shape hooks are libr4d's r4d_hc_bf16 unit, built as
// units/hc_pristine.hip (the text unchanged through bc_gfx11_compat.h alone, extern "C" names with the suffix _p). Descriptor fields are libr4d's
// (test_hc_rows_in_libr3d_bc.py).
// hc_read_e4m3_bc and hc_write_read_e4m3_bc are upstream libr3d's rows with libr3d's unit, hooks and constraints (GLM11 C1). They are registered here
// because libr3d is listed after libgeneric_gfx11 in the gfx1100 kernel lists, so without them those bands would not reach libr3d's rows.
// Chain 1 is libr3d's answer for both; libr4d and libr3d answer concurrent as registry.cpp states.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

extern "C" {
int r4d_rad_hc_read_p(const RadArgs*, RadStream);
int r4d_rad_hc_write_read_p(const RadArgs*, RadStream);
int64_t r4d_rad_hc_read_scratch_p(const RadArgs*);
// The E4M3 gated-residual read and write/read for gfx1100 are upstream libr3d's unit (libr3d/r3dh_hc_read.hip, compiled here as it is) with
// libhalo's weight hooks (layout.cpp) and libr3d's shapes (shapes.cpp). Signatures as libr3d/r3d_plugin.h states them.
int r3d_rad_hc_read(const RadArgs*, RadStream);
int r3d_rad_hc_write_read(const RadArgs*, RadStream);
int64_t r3d_rad_hc_read_scratch(const RadArgs*);
int halo_rad_layout_hc_e4m3(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
int halo_rad_relayout_hc_e4m3(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
int halo_rad_unrelayout_hc_e4m3(const RadParam*, int, int, const RadEncoding*, const int*, const void*, int64_t, const RadTensor*, int);
int r3d_shape_hc_read(const RadParam*, int, int, RadOpdDesc*);
int r3d_shape_hc_write_read(const RadParam*, int, int, RadOpdDesc*);
}

namespace {

const RadConstraint k_hc_read_bf16[] = {
    RAD_CGE("M", 1), RAD_CDIV("n", 128), RAD_CLE("n", 7552), RAD_CGE("hc", 2), RAD_CLE("hc", 4), RAD_CGE("lowrank", 1), RAD_CLE("group", 128), RAD_CLE("inject", 1), RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "bf16"),
};

const RadConstraint k_hc_read_e4m3[] = {   // libr3d's cHcReadE4m3
    RAD_CGE("M", 1), RAD_CDIV("n", 512), RAD_CLE("n", 7552), RAD_CGE("hc", 2), RAD_CLE("hc", 4),
    RAD_CDIV("lowrank", 64), RAD_CLE("lowrank", 512), RAD_CLE("group", 128), RAD_CLE("inject", 1),
    RAD_CIN("dtype", "bf16"), RAD_CIN("mix", "e4m3"),
};

const RadKernelInfo kRows[] = {
    {"hc_read_bf16_bc", "hc_read", "norm",
     "grouped rmsnorm, the low-rank read gate, the stream mean, the per-branch write gains and the fp8 twin of the block input -- in two launches",
     "any M; n a multiple of 128 and at most 7552; hc 2..4; any lowrank; group 0 or 128",
     "bf16 stream and mixing matrices, f32 gain, bf16 out, E4M3 + f32 scale for the optional twin",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_hc_read_bf16, (int)(sizeof(k_hc_read_bf16) / sizeof(k_hc_read_bf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_hc_read_p, r4d_rad_hc_read_scratch_p, nullptr, nullptr, r4d_shape_hc_read, nullptr, nullptr, 0},
    {"hc_read_e4m3_bc", "hc_read", "norm",
     "the gated residual's read with E4M3 mixing matrices (libr3d's unit)",
     "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
     "bf16 stream, E4M3 mixing matrices with f32 scales in each row, f32 gain, bf16 out, E4M3 + f32 scale for the twin",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_hc_read_e4m3, (int)(sizeof(k_hc_read_e4m3) / sizeof(k_hc_read_e4m3[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r3d_rad_hc_read, r3d_rad_hc_read_scratch, halo_rad_layout_hc_e4m3, halo_rad_relayout_hc_e4m3, r3d_shape_hc_read, halo_rad_unrelayout_hc_e4m3, nullptr, 0},
    {"hc_write_read_e4m3_bc", "hc_write_read", "norm",
     "the previous connection's hc_write folded into hc_read_e4m3's first launch (libr3d's unit)",
     "any M; n a multiple of 512 and at most 7552; hc 2..4; lowrank a multiple of 64 up to 512; group 0 or 128",
     "as hc_read_e4m3, plus bf16 inj_prev",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_hc_read_e4m3, (int)(sizeof(k_hc_read_e4m3) / sizeof(k_hc_read_e4m3[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r3d_rad_hc_write_read, r3d_rad_hc_read_scratch, halo_rad_layout_hc_e4m3, halo_rad_relayout_hc_e4m3, r3d_shape_hc_write_read, halo_rad_unrelayout_hc_e4m3, nullptr, 0},
};

const char* const kChainedRows[] = {
    "hc_read_e4m3_bc",
    "hc_write_read_e4m3_bc",
};

}  // namespace

int bc_hc_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_hc_row_at(int i) { return i >= 0 && i < bc_hc_row_count() ? &kRows[i] : nullptr; }
int bc_hc_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_hc_chain(const RadKernelInfo* k) {
    if (!bc_hc_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 1;   // libr3d's own chain answer for these rows
    return 0;
}

// The int8 fragment-order GEMM rows of libr4d's unit r4d_gemm_i8a8 (built in i8a8.hip), served from here instead of libr3
// (RCS29 S06). Constraints, priorities and hooks are libr4d's r4d_rows.cpp values; the launchers, scratch hook and the
// layout/relayout/unrelayout hooks are libr4d's own. Row names carry _bc so they can be told from libr3's in selection output.
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

namespace {

const RadConstraint kM16[] = {
    RAD_CLE("M", 64), RAD_CDIV("K", 128), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "i8a8 i8a8h"),
};
const RadConstraint kTiled[] = {
    RAD_CDIV("K", R4D_I8_GROUP), RAD_CDIV("N", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "i8a8 i8a8h"),
};
const RadConstraint kIq8rM16[] = {
    RAD_CLE("M", 64), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"),
};
/* gemm_nt_q_multi at the 128 group: libr4d's own constraints (cGemmNtQMultiI8). */
const RadConstraint kI8Multi[] = {
    RAD_CGE("M", 1), RAD_CLE("M", 16), RAD_CDIV("K", 128), RAD_CDIV("N0", 16), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "i8a8 i8a8h"),
};
constexpr RadKernelInfo row(const char* name, const char* op, const char* comp, const char* shape, const char* dtype, int prio,
                            const RadConstraint* cons, int n_cons, RadLaunchFn launch, RadScratchFn scratch, RadLayoutFn layout,
                            RadRelayoutFn relayout, RadUnrelayoutFn unrelayout) {
    return {name, op, "gemm", comp, shape, dtype, RAD_DOMAIN_DEVICE, prio, cons, n_cons, nullptr, 0, nullptr,
            nullptr, nullptr, launch, scratch, layout, relayout, nullptr, unrelayout, nullptr, 0};
}

constexpr const char* kI8 = "i8 A with an f32 scale per (row, 128 K), i8 W with a bf16 scale per ROW per 128 K, bf16 C";


const RadKernelInfo kRows[] = {
    row("gemm_i8a8_nt_m16_bc", "gemm_nt_q",
        "the narrow int8 GEMM: a wave's 16 weight rows against up to four 16-token tiles with the iu8 WMMA, split-K over the call's scratch",
        "M <= 64; K a multiple of 128; N a multiple of 16", kI8, R4D_PRIO_GEMM_I8_M16, kM16, (int)(sizeof(kM16) / sizeof(kM16[0])),
        r4d_rad_gemm_i8a8_m16, r4d_rad_gemm_i8a8_m16_scratch, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, r4d_rad_unrelayout_i8_block),
    row("gemm_i8a8_tiled_bc", "gemm_nt_q", "the int8 prefill GEMM: a 128x128 tile with the iu8 WMMA and the weight's scale per row",
        "any M; K and N multiples of 128", kI8, R4D_PRIO_GEMM_I8_TILED, kTiled, (int)(sizeof(kTiled) / sizeof(kTiled[0])),
        r4d_rad_gemm_i8a8_tiled, nullptr, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, r4d_rad_unrelayout_i8_block),
    row("gemm_iq8r_nt_m16_bc", "gemm_nt_q", "gemm_i8a8_nt_m16 at IQ8R's group: one scale per 256 of K on both sides",
        "M <= 64; K a multiple of 256; N a multiple of 16", "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
        R4D_PRIO_GEMM_I8_M16, kIq8rM16, (int)(sizeof(kIq8rM16) / sizeof(kIq8rM16[0])), r4d_rad_gemm_i8a8_m16, r4d_rad_gemm_i8a8_m16_scratch,
        r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, r4d_rad_unrelayout_i8_block),
    row("gemm_i8a8_multi_m16_bc", "gemm_nt_q_multi",
        "up to five gemm_i8a8_nt_m16 K-parallel tiles in one launch, a block a 16-row tile of one slice's weight; each slice's output is that linear's K-parallel bytes",
        "M <= 16; K a multiple of 128; each N a multiple of 16; every y 16-byte aligned", kI8,
        R4D_PRIO_ONLY, kI8Multi, (int)(sizeof(kI8Multi) / sizeof(kI8Multi[0])), r4d_rad_gemm_i8a8_multi, nullptr,
        r4d_rad_layout_i8_multi, r4d_rad_relayout_i8_multi, r4d_rad_unrelayout_i8_multi),
};

}  // namespace

// libr4d's chain promise for these rows (r4d_rows.cpp: rad_kernel_chain 2 for the three below, whose launches emit chained kernel forms;
// registry.cpp answers rad_kernel_concurrent). A plugin that answers 0 for them serves the same kernels
// but orders every launch behind the one before it and keeps the packet processor's acquire: measured -5.5 % decode on the 27B.
constexpr bool kChained[] = {true, false, true, true};  // order of kRows
static_assert(sizeof(kChained) / sizeof(kChained[0]) == sizeof(kRows) / sizeof(kRows[0]), "one chain flag a row");

int bc_i8a8_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_i8a8_row_at(int i) { return i >= 0 && i < bc_i8a8_row_count() ? &kRows[i] : nullptr; }
int bc_i8a8_chain(const RadKernelInfo* k) { for (int i = 0; i < bc_i8a8_row_count(); ++i) if (&kRows[i] == k) return kChained[i] ? 2 : 0; return 0; }
int bc_i8a8_concurrent(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }

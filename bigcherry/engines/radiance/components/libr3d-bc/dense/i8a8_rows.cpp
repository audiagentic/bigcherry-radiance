// Fragment-order INT8 and IQ8R decode use the launcher and layout hooks from libr4d.
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

namespace {

const RadConstraint kM16[] = {
    RAD_CLE("M", 64), RAD_CDIV("K", 128), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "i8a8 i8a8h"),
};
const RadConstraint kIq8rM16[] = {
    RAD_CLE("M", 64), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"),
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
    row("gemm_iq8r_nt_m16_bc", "gemm_nt_q", "gemm_i8a8_nt_m16 at IQ8R's group: one scale per 256 of K on both sides",
        "M <= 64; K a multiple of 256; N a multiple of 16", "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
        R4D_PRIO_GEMM_I8_M16, kIq8rM16, (int)(sizeof(kIq8rM16) / sizeof(kIq8rM16[0])), r4d_rad_gemm_i8a8_m16, r4d_rad_gemm_i8a8_m16_scratch,
        r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, r4d_rad_unrelayout_i8_block),
};

}  // namespace

// libr4d's chain promise for these rows (r4d_rows.cpp: rad_kernel_chain 2 for both rows, whose launches emit chained kernel forms;
// registry.cpp answers rad_kernel_concurrent). A plugin that answers 0 for them serves the same kernels
// but orders every launch behind the one before it and keeps the packet processor's acquire: measured -5.5 % decode on the 27B.
constexpr bool kChained[] = {true, true};  // order of kRows
static_assert(sizeof(kChained) / sizeof(kChained[0]) == sizeof(kRows) / sizeof(kRows[0]), "one chain flag a row");

int bc_i8a8_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_i8a8_row_at(int i) { return i >= 0 && i < bc_i8a8_row_count() ? &kRows[i] : nullptr; }
int bc_i8a8_chain(const RadKernelInfo* k) { for (int i = 0; i < bc_i8a8_row_count(); ++i) if (&kRows[i] == k) return kChained[i] ? 2 : 0; return 0; }
int bc_i8a8_concurrent(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }

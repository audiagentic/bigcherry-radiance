#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "r4d_plugin.h"
#include "r4d_args.h"
#include <vector>

int bc_ds41_row_count();
const RadKernelInfo* bc_ds41_row_at(int);
int bc_ds41_owns(const RadKernelInfo*);
namespace {
/* gemm_nt_q_multi at IQ8R's group (bc_i8a8_multi_wide.h): the q/gate, k and v projections of one attention layer in one launch. */
const RadConstraint kIq8rMulti[] = {
    RAD_CGE("M", 1), RAD_CLE("M", 16), RAD_CDIV("K", 256), RAD_CDIV("N0", 16), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"),
};

constexpr RadKernelInfo row(const char* name, const char* op, const char* comp, const char* shape, const char* dtype, int prio,
                            const RadConstraint* cons, int n_cons, RadLaunchFn launch, RadScratchFn scratch, RadLayoutFn layout,
                            RadRelayoutFn relayout, RadUnrelayoutFn unrelayout) {
    return {name, op, "gemm", comp, shape, dtype, RAD_DOMAIN_DEVICE, prio, cons, n_cons, nullptr, 0, nullptr,
            nullptr, nullptr, launch, scratch, layout, relayout, nullptr, unrelayout, nullptr, 0};
}

extern "C" int bc_rad_gemm_iq8r_multi(const RadArgs*, RadStream);

const RadKernelInfo wide = row("gemm_iq8r_multi_m16_bc", "gemm_nt_q_multi",
        "up to five gemm_iq8r_nt_m16 K-parallel tiles in one launch, a block a 16-row tile of one slice's weight; each slice's output is that linear's K-parallel bytes at IQ8R's group",
        "M <= 16; K a multiple of 256; each N a multiple of 16; every y 16-byte aligned", "gemm_iq8r_nt_m16's: i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
        R4D_PRIO_ONLY, kIq8rMulti, (int)(sizeof(kIq8rMulti) / sizeof(kIq8rMulti[0])), bc_rad_gemm_iq8r_multi, nullptr,
        r4d_rad_layout_i8_multi, r4d_rad_relayout_i8_multi, r4d_rad_unrelayout_i8_multi);
}

#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, "libr3d-exp", "0.0.1",
        "Experimental RDNA3 kernels", "gfx1100",
    };
    return &info;
}

extern "C" int rad_kernel_count() { return bc_ds41_row_count() + 1; }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    if (i == 0) return &wide;
    if (i < 0) return nullptr;
    return bc_ds41_row_at(i - 1);
}
extern "C" int rad_kernel_concurrent(int i) {
    const auto* k = rad_kernel_at(i);
    return k && (k == &wide || bc_ds41_owns(k));
}
extern "C" int rad_kernel_collective(int) { return 0; }
extern "C" int rad_kernel_chain(int i) { return i == 0 ? 2 : 0; }
extern "C" int rad_plugin_uses_generic() { return 1; }

static const RadKernelSchemaSubset& schemas() {
    static const auto subset = [] {
        std::vector<RadKernelInfo> rows;
        for (int i = 0; i < rad_kernel_count(); ++i) rows.push_back(*rad_kernel_at(i));
        return rad_build_kernel_schema_subset(rows.data(), static_cast<int>(rows.size()));
    }();
    return subset;
}
extern "C" int rad_kernel_schema_count() { return schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < schemas().count ? schemas().items[i] : nullptr;
}
#pragma GCC visibility pop

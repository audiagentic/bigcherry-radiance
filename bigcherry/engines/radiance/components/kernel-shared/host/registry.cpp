// RUM32: a single override row, shared by libr4d-bc and libr2d-bc (BC_PLUGIN_NAME, BC_PLUGIN_ARCH come from the build). Schemas are Radiance's, and the
// operand shape hook is upstream's own r4d_shapes.cpp, compiled into this library.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include "r4d_plugin.h"  // R4D_I8_GROUP and upstream R4D_PRIO_ONLY

#include <vector>

// The included upstream r4d_emit.h expects these optional dispatch log slots.
// No recording is enabled for this override; keep them local to this .so.
__attribute__((visibility("hidden"))) const void** r4d_dispatch_log = nullptr;
__attribute__((visibility("hidden"))) int r4d_dispatch_cap = 0;
__attribute__((visibility("hidden"))) int r4d_dispatch_n = 0;

extern "C" int r4d_quant_act_fp8_bc(const RadArgs*, RadStream);

// The rows a component adds beside this one (extra_rows.cpp of the component: none for libr4d-bc), their op names for the schemas they bring, and
// their concurrent and chain answers by index within the extra rows.
int bc_extra_row_count();
const RadKernelInfo* bc_extra_row_at(int);
int bc_extra_row_concurrent(int);
int bc_extra_row_chain(int);
int bc_extra_op_count();
const char* bc_extra_op_at(int);

namespace {

// The E4M3 quantiser row: this component owns its contract.
const RadConstraint kHadConstraints[] = {
    RAD_CDIV("n", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP), RAD_CIN("dtype", "bf16"),
};

const RadKernelInfo kRow = {
    "had_quant_act_fp8_bc", "had_quant_act_fp8", "quant",
    "128-wide Hadamard followed by symmetric E4M3 quantisation",
    "n a multiple of 128, group 128",
    "bf16 input, row-major E4M3 codes and f32 scales",
    RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY,
    kHadConstraints, (int)(sizeof(kHadConstraints) / sizeof(kHadConstraints[0])),
    nullptr, 0, nullptr,
    nullptr, nullptr, r4d_quant_act_fp8_bc, nullptr, nullptr, nullptr,
    r4d_shape_quant_act_fp8, nullptr, nullptr, 0,
};

}  // namespace

// Only the standard plugin ABI is externally visible. The included upstream
// source's r4d_* entry points have hidden visibility at compile and link.
#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, BC_PLUGIN_NAME, "0.0.1",
        "BigCherry override row over pristine upstream code", BC_PLUGIN_ARCH,
    };
    return &info;
}
// Schemas are Radiance's, declared for every op a row here names: the pristine libr4d has no quantiser row for had_quant_act_fp8, so this
// plugin is what declares that op; a re-declaration of an op libr4d also declares is accepted by the loader.
static const RadKernelSchemaSubset& extra_schemas() {
    static const RadKernelSchemaSubset sub = [] {
        std::vector<RadKernelInfo> named{kRow};
        for (int i = 0; i < bc_extra_op_count(); ++i) {
            RadKernelInfo row{};
            row.name = row.op = bc_extra_op_at(i);
            named.push_back(row);
        }
        return rad_build_kernel_schema_subset(named.data(), static_cast<int>(named.size()));
    }();
    return sub;
}
extern "C" int rad_kernel_schema_count(void) { return extra_schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return i >= 0 && i < extra_schemas().count ? extra_schemas().items[i] : nullptr; }
extern "C" int rad_kernel_count(void) { return 1 + bc_extra_row_count(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return i == 0 ? &kRow : i > 0 ? bc_extra_row_at(i - 1) : nullptr; }
// The quantiser row keeps no scratch and no state across launches, so it may run concurrently: libr4d's own row says 1 (BC_QUANT_CONCURRENT, set by the
// component whose row table is meant to match it; the default is the conservative 0).
#ifndef BC_QUANT_CONCURRENT
#define BC_QUANT_CONCURRENT 0
#endif
extern "C" int rad_kernel_concurrent(int i) { return i == 0 ? BC_QUANT_CONCURRENT : i > 0 ? bc_extra_row_concurrent(i - 1) : 0; }
extern "C" int rad_kernel_collective(int) { return 0; }
extern "C" int rad_kernel_chain(int i) { return i > 0 ? bc_extra_row_chain(i - 1) : 0; }
#pragma GCC visibility pop

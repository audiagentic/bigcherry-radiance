#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "rad_op_schemas.h"
#include <cstring>
#include <vector>

int bc_collectives_row_count();
const RadKernelInfo* bc_collectives_row_at(int);
int bc_collectives_chain(const RadKernelInfo*);

static const RadKernelSchemaSubset& schemas() {
    static const auto subset = [] {
        std::vector<RadKernelInfo> rows;
        for (int i = 0; i < bc_collectives_row_count(); ++i)
            rows.push_back(*bc_collectives_row_at(i));
        return rad_build_kernel_schema_subset(rows.data(), static_cast<int>(rows.size()));
    }();
    return subset;
}

#pragma GCC visibility push(default)
extern "C" uint32_t rad_plugin_abi_version() { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT
extern "C" const RadPluginInfo* rad_plugin_info() {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, BC_EXCHANGE_NAME, "0.0.1", "Host mailbox collectives", BC_EXCHANGE_CARD,
    };
    return &info;
}
extern "C" int rad_kernel_schema_count() { return schemas().count; }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) {
    return i >= 0 && i < schemas().count ? schemas().items[i] : nullptr;
}
extern "C" int rad_kernel_count() { return bc_collectives_row_count(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) { return bc_collectives_row_at(i); }
extern "C" int rad_kernel_concurrent(int) { return 0; }
extern "C" int rad_kernel_chain(int i) { return bc_collectives_chain(bc_collectives_row_at(i)); }
extern "C" int rad_kernel_collective(int i) {
    const auto* row = bc_collectives_row_at(i);
    if (!row) return 0;
    // Keep libr4d's link release capability on gfx1201. Host launches leave release to the engine.
#ifdef BC_EXCHANGE_GFX12
    if (!std::strcmp(row->op, "ar_hc_write") || !std::strcmp(row->op, "ar_gather_hc_write") ||
        !std::strcmp(row->op, "ar_rmsnorm_had_quant_i8g")) return 2;
#endif
    return 1;
}
#pragma GCC visibility pop

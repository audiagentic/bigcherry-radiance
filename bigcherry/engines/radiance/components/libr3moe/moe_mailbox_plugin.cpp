// The mailbox kernel table, one library per engine card (BC_MAILBOX_NAME, BC_MAILBOX_CARD): the remote-MoE mailbox rows (publish, merge, inject, observe and optional diagnostics) and the hook that
// owns the shared segment. A plugin of its own, so the same hand-off runs beside libr3 on the XTX ranks and
// beside libr4d on an R9700 engine (RAD02).
#include "rad_abi.h"
#include "rad_abi_layout.h"

extern "C" {
int r3_moe_mailbox_schema_count(void);
const RadOpSchema* r3_moe_mailbox_schema_at(int i);
const RadKernelInfo* r3_moe_mailbox_row(int i);
}

namespace {
int kernel_row_count() {
    // Kernel rows are fixed by the plugin. Whether a particular engine
    // generation owns an open mailbox is not fixed by the plugin loader.
    static const int n = [] {
        int k = 0;
        while (r3_moe_mailbox_row(k)) ++k;
        return k;
    }();
    return n;
}
}  // namespace

extern "C" uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
RAD_PLUGIN_ABI_LAYOUT_EXPORT  /* the loader refuses a plugin whose struct layout differs from the engine's */
extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = {
        RAD_PLUGIN_KERNEL, BC_MAILBOX_NAME, "0.0.1",
        "remote-MoE mailbox: GPU publish/merge rows for an out-of-process expert helper", BC_MAILBOX_CARD,
    };
    return &info;
}
extern "C" int rad_kernel_schema_count(void) { return r3_moe_mailbox_schema_count(); }
extern "C" const RadOpSchema* rad_kernel_schema_at(int i) { return r3_moe_mailbox_schema_at(i); }
extern "C" int rad_kernel_count(void) { return kernel_row_count(); }
extern "C" const RadKernelInfo* rad_kernel_at(int i) {
    return i >= 0 && i < kernel_row_count() ? r3_moe_mailbox_row(i) : nullptr;
}
extern "C" int rad_kernel_concurrent(int) { return 0; }

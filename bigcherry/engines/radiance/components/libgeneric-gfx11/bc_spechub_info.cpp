#include "rad_abi.h"

extern "C" const RadPluginInfo* bc_upstream_spechub_info(void);

extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = [] {
        RadPluginInfo result = *bc_upstream_spechub_info();
        result.name = "spechub_gfx11";
        return result;
    }();
    return &info;
}

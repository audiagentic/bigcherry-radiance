// A component's build of libgeneric: upstream's plugin record under the component's own name (bc_generic.cmake).
#include "rad_abi.h"

extern "C" const RadPluginInfo* gen_up_plugin_info(void);

extern "C" const RadPluginInfo* rad_plugin_info(void) {
    static const RadPluginInfo info = [] {
        RadPluginInfo i = *gen_up_plugin_info();
        i.name = BC_GENERIC_NAME;
        return i;
    }();
    return &info;
}

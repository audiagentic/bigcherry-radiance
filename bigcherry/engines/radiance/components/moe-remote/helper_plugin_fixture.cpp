// A card-free DSO using the exact configuration implementation built into each kernel library.
#define BC_R4D_HELPER_CONFIG_IMPLEMENTATION
#include "bc_helper_config.h"
#undef BC_R4D_HELPER_CONFIG_IMPLEMENTATION
#include "r4d_plugin.h"
#include "../libr3d-bc/r3_moe_settings.h"
#include <cstring>

static unsigned env_reads;
// Bind locally (-Bsymbolic-functions) to detect any application environment read.
extern "C" char* getenv(const char* name) noexcept {
    ++env_reads;
    static char off[] = "0", two[] = "2";
    if (std::strcmp(name, "R3_MOE_PROBE") == 0) return two;
    return off;
}
extern "C" unsigned test_env_reads() { return env_reads; }
extern "C" BcR4dHelperConfig test_moe_settings() { return r3_moe_settings(); }

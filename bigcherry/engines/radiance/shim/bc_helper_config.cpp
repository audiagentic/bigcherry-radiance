// BigCherry's helper configuration: the two functions the moe helper (r3_moe_worker, worker_plugin_config.h) looks up in the card's own kernel library to install the helper
// settings (native / fp16 / ahalf MoE forms and the probe switch) before any plugin callback runs. Built into libr3d-bc, libr4d-bc and libr2d-bc from the header in
// engines/radiance/shim; upstream's libraries export neither and are skipped. tools/tests/release/test_helper_config_exports_in_libr3d_bc.py runs both in the built plugin.
#define BC_R4D_HELPER_CONFIG_IMPLEMENTATION
#pragma GCC visibility push(default)
#include "bc_helper_config.h"
#pragma GCC visibility pop
#undef BC_R4D_HELPER_CONFIG_IMPLEMENTATION

// Integration with engine types. The factory test links the generation without the engine.
#include "bc_moe_remote_engine.h"
#include "build/rad_build.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#include "rad_internal.h"
#include <type_traits>

extern "C" BcMoeRemoteGeneration* bc_moe_remote_of_build(RadBuilder* b) {
    if (!b) return nullptr;
    return bc_moe_remote_lookup(rad_build_slot(&static_cast<rad::Builder*>(b)->program().ctx));
}

int BcMoeRemoteAdmission::open_engine(rad::Registry& registry, int slot_base, int ranks) {
    static_assert(RAD_MAX_SLOTS == BC_MOE_REMOTE_MAX_SLOTS, "the remote-MoE slot table must cover every engine slot");
    const auto* plugin = registry.plugin("libr3moe");
    if (!plugin) plugin = registry.plugin("libr3moe_gfx11");
    return open(plugin ? plugin->handle : nullptr, slot_base, ranks,
                (uint32_t)std::extent_v<decltype(rad::RouteSlot::staging)> + kIssueAheadDepth);
}

void BcMoeRemoteAdmission::stop_timeout(const char* model) {
    rad::fatal("model %s: remote MoE stepper did not finish within its shutdown deadline", model);
}

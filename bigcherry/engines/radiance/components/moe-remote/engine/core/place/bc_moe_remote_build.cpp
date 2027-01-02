// Integration with engine types. The factory test links the generation without the engine.
#include "bc_moe_remote_engine.h"
#include "build/rad_build.h"
#include "plugin/registry.h"
#include "runtime/ctx.h"
#include "rad_internal.h"
#include "bc_serving_engine.h"
#include "bc_expert_runners.h"
#include <dlfcn.h>
#include <type_traits>
#include <vector>

extern "C" BcMoeRemoteGeneration* bc_moe_remote_of_build(RadBuilder* b) {
    if (!b) return nullptr;
    return bc_moe_remote_lookup(rad_build_slot(&static_cast<rad::Builder*>(b)->program().ctx));
}

namespace {
/* Starts the admission's runners on the devices after the ranks and waits until each waits for this engine's maps, which is where a
 * helper process stands when the engine starts. Null without runners. */
int start_runners(int ranks, std::shared_ptr<void>* out) {
    const BcServingRunners& wanted = bc_serving_engine_runners();
    if (wanted.settings.empty()) return RAD_OK;
    if (rad_dev_count() < ranks + (int)wanted.settings.size()) {
        RAD_ERR("expert runners: %zu runner(s) beside %d rank(s), but the engine sees %d device(s)", wanted.settings.size(), ranks,
                rad_dev_count());
        return RAD_E_DEVICE;
    }
    /* Never closed: its kernels and thread-local state live as long as the process. */
    void* library = ::dlopen(wanted.library.c_str(), RTLD_NOW | RTLD_LOCAL);
    const auto start = library ? (decltype(&bc_expert_runners_start))::dlsym(library, "bc_expert_runners_start") : nullptr;
    const auto stop = library ? (decltype(&bc_expert_runners_stop))::dlsym(library, "bc_expert_runners_stop") : nullptr;
    if (!start || !stop) {
        const char* why = ::dlerror();
        RAD_ERR("expert runners: cannot load %s: %s", wanted.library.c_str(), why ? why : "a function is missing");
        return RAD_E_STATE;
    }
    std::vector<BcExpertRunner> runners;
    for (const std::string& settings : wanted.settings)
        runners.push_back({settings.c_str(), ranks + (int)runners.size()});
    BcExpertRunners* started = nullptr;
    char why[512] = "";
    if (const int rc = start(runners.data(), runners.size(), &started, why, sizeof why); rc != RAD_OK) {
        RAD_ERR("expert runners: %s", why);
        return rc;
    }
    *out = std::shared_ptr<void>(started, [stop](void* p) { stop(static_cast<BcExpertRunners*>(p)); });
    return RAD_OK;
}
}  // namespace

int BcMoeRemoteAdmission::open_engine(rad::Registry& registry, int slot_base, int ranks) {
    static_assert(RAD_MAX_SLOTS == BC_MOE_REMOTE_MAX_SLOTS, "the remote-MoE slot table must cover every engine slot");
    const auto* plugin = registry.plugin("libr3moe");
    if (!plugin) plugin = registry.plugin("libr3moe_gfx11");
    close();
    std::shared_ptr<void> runners;
    if (const int rc = start_runners(ranks, &runners); rc != RAD_OK) return rc;
    const int rc = open(plugin ? plugin->handle : nullptr, slot_base, ranks,
                        (uint32_t)std::extent_v<decltype(rad::RouteSlot::staging)> + kIssueAheadDepth);
    if (rc == RAD_OK) runners_ = std::move(runners);
    return rc;
}

void BcMoeRemoteAdmission::stop_timeout(const char* model) {
    rad::fatal("model %s: remote MoE stepper did not finish within its shutdown deadline", model);
}

// The engine's explicit factory bind against the REAL built mailbox libraries (RUM06 S1): load each, resolve
// bc_moe_remote_plugin_open on its own handle (what Registry::plugin(...)->handle is), and open generations through the
// engine's actual generation code (core/place/bc_moe_remote.cpp of the patched tree). Host-only: no helper process runs,
// so the plugin refuses the open (no shared segment) -- which must leave nothing bound and nothing mapped. A successful
// open and the plugin's own BUSY (second engine while one holds the helper hook) need a live helper and a card; the
// engine-side BUSY (a bound slot refused before the factory runs) is proven in moe_remote_generation_test.
#include "bc_moe_remote.h"
#include "mailbox_device.h"
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include "rad_device.h"
#include <cstdio>
#include "rad_types.h"
#include <dlfcn.h>
#include <initializer_list>

// Eager binding resolves the engine event API when the plugin loads. A
// refused host-only open must never reach a device operation.
extern "C" {
int rad_event_create(RadEvent*) { std::abort(); }
void rad_event_destroy(RadEvent) { std::abort(); }
int rad_event_record(RadEvent, RadStream) { std::abort(); }
int rad_event_query(RadEvent) { std::abort(); }
}

extern "C" int bc_serving_remote_settings(int64_t* rows, uint32_t* skip, uint32_t* shadow, uint32_t* mask) {
    *rows = 4; *skip = *shadow = *mask = 0;
    return 0;
}

static void check(void* plugin) {
    // The library is a plugin the loader accepts, and exports the factory the engine looks for.
    assert(dlsym(plugin, "rad_plugin_info") && dlsym(plugin, "rad_plugin_abi_version"));
    assert(dlsym(plugin, BC_MOE_REMOTE_OPEN_SYMBOL));

    // Loading started nothing: nothing is bound, and a refused open leaves nothing bound.
    for (int s = 0; s < BC_MOE_REMOTE_MAX_SLOTS; ++s) assert(!bc_moe_remote_lookup(s));
    for (int i = 0; i < 3; ++i) {
        BcMoeRemoteGeneration* g = nullptr;
        const int rc = bc_moe_remote_open(plugin, 4, 2, 5, &g);
        assert(rc == BC_MOE_REMOTE_REFUSED && !g);
        assert(!bc_moe_remote_lookup(4) && !bc_moe_remote_lookup(5));
    }
    // The factory validates its arguments itself.
    auto factory = reinterpret_cast<BcMoeRemoteOpenFn>(dlsym(plugin, BC_MOE_REMOTE_OPEN_SYMBOL));
    BcMoeRemotePlugin out{};
    BcMoeRemoteOpenArgs bad{sizeof(BcMoeRemoteOpenArgs), 0, 4, 2};
    assert(factory(&bad, &out) == BC_MOE_REMOTE_REFUSED);
    bad = BcMoeRemoteOpenArgs{1, 5, 4, 2};
    assert(factory(&bad, &out) == BC_MOE_REMOTE_REFUSED);
    assert(factory(nullptr, &out) == BC_MOE_REMOTE_REFUSED);

    // The direct entry points take the generation's hook; nothing is live here, so a null, foreign or stale handle is
    // refused before any side effect, and no kernel init can find a hook.
    using HookFor = uint64_t (*)(uint64_t, long long, int, int);
    auto hook_for = reinterpret_cast<HookFor>(dlsym(plugin, "r3_moe_hook_for_owner"));
    assert(hook_for && !hook_for(0, 0, 0, 1) && !hook_for(1, 4, 0, 2) && !hook_for(1, -1, 0, 1));
    // 0, a serial that never existed, and an address-looking value are all refused.
    for (uint64_t h : std::initializer_list<uint64_t>{0, 1, 2, 0x1000}) {
        auto close_adm = reinterpret_cast<int (*)(uint64_t, void*)>(dlsym(plugin, "r3_moe_close_admission"));
        auto consumed = reinterpret_cast<int (*)(uint64_t, const void*)>(dlsym(plugin, "r3_moe_all_ranks_consumed"));
        auto reopen = reinterpret_cast<int (*)(uint64_t, uint32_t, uint32_t)>(dlsym(plugin, "r3_moe_reopen_admission"));
        auto device = reinterpret_cast<int (*)(uint64_t, int, int, const R3MoeMailboxLaunch*, R3MoeMailboxDevice**)>(dlsym(plugin, "r3_moe_mailbox_device"));
        auto upload = reinterpret_cast<int (*)(uint64_t, int, uint32_t, uint64_t, uint64_t)>(dlsym(plugin, "r3_moe_owner_generation_upload"));
        auto ready = reinterpret_cast<int (*)(uint64_t, int, uint32_t, uint64_t, uint64_t)>(dlsym(plugin, "r3_moe_owner_generation_ready"));
        assert(close_adm && consumed && reopen && device && upload && ready);
        alignas(8) char snap[64] = {};
        R3MoeMailboxDevice* dev = nullptr;
        const R3MoeMailboxLaunch table{sizeof(R3MoeMailboxLaunch),
            [](const R3MoeMailboxDevice*, StepTicket, void*) { return 0; },
            [](const R3MoeMailboxDevice*, StepTicket, void*) { return 0; }};
        assert(close_adm(h, snap) == RAD_E_STATE);
        assert(consumed(h, snap) == RAD_E_STATE);
        assert(reopen(h, 1, 0) == RAD_E_STATE);
        assert(device(h, 0, 1, &table, &dev) == RAD_E_STATE && !dev);
        assert(device(h, 0, 1, nullptr, &dev) == RAD_E_STATE && !dev);
        assert(upload(h, 0, 0, 1, 1) == RAD_E_STATE);
        assert(ready(h, 0, 0, 1, 1) == RAD_E_STATE);
    }
    assert(!dlsym(plugin, "r3_moe_mailbox_enabled"));

    // A plugin library without the factory is ABSENT while the manifest asks for a hand-off.
    void* other = dlopen("libm.so.6", RTLD_LAZY | RTLD_LOCAL);
    assert(other);
    BcMoeRemoteGeneration* g = nullptr;
    assert(bc_moe_remote_open(other, 4, 2, 5, &g) == BC_MOE_REMOTE_ABSENT && !g);
    dlclose(other);
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    void* plugins[2] = {};
    for (int i = 0; i < 2; ++i) {
        plugins[i] = dlopen(argv[i + 1], RTLD_NOW | RTLD_LOCAL);
        if (!plugins[i]) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 3; }
    }
    // One host library a process: both handles reach the same factory, so mixed engine cards share one ledger.
    assert(dlsym(plugins[0], BC_MOE_REMOTE_OPEN_SYMBOL) == dlsym(plugins[1], BC_MOE_REMOTE_OPEN_SYMBOL));
    for (void* plugin : plugins) check(plugin);
    // Unloading a plugin that never opened a generation is clean.
    for (void* plugin : plugins) assert(dlclose(plugin) == 0);
    return 0;
}

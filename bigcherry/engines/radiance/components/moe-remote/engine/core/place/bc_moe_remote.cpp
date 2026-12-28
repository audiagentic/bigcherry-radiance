/* bc_moe_remote.cpp -- policy behind abi/bc_moe_remote.h: the engine-owned generation, its slot-keyed init-time lookup,
 * the decode-sized step gate, the layer-map store and the SKIP_OWNED placement rule. No process-wide plugin, map or
 * burst state: all of it lives in a generation, and the one table (slot -> non-owning pointer) is written on open and
 * close only. */
#include "bc_moe_remote.h"
#include <atomic>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <map>
#include <condition_variable>
#include <mutex>
#include <vector>

static_assert(sizeof(BcMoeRemoteTicket) == 16);

#ifdef BC_MOE_REMOTE_DIAG
static constexpr bool kDiagBuild = true;
#else
static constexpr bool kDiagBuild = false;
#endif

// Provided by rad0070 (the managed native entry), a declared dependency of this package.
extern "C" int bc_serving_remote_settings(int64_t*, uint32_t*, uint32_t*, uint32_t*);

struct BcMoeRemoteGeneration {
    std::atomic<int> state{1}; /* 1 open, 2 closed */
    BcMoeRemotePlugin vt{};
    /* From rad0070's installed admission, read once when the generation opens: the generation's immutable policy.
     * No environment fallback. */
    int64_t max_rows = 0;
    uint32_t skip_owned = 0, shadow = 0, mask_only = 0;
    int slot_base = 0, ranks = 0;
    std::atomic<bool> burst_active{false};
    mutable std::mutex maps_mu; /* init time only: declare publishes, the planner reads */
    struct LayerMap {
        std::vector<int32_t> slot;                  /* model numbering; kUndeclared until a rank declares the expert */
        std::map<int, std::pair<int, int>> range;   /* rank -> its (expert_base, n_expert) */
        BcMoeRemoteExpert expert{};
    };
    static constexpr int32_t kUndeclared = -2;
    std::map<int, LayerMap> layer_maps;

    bool open() const { return state.load(std::memory_order_acquire) == 1; }
};

namespace {
std::atomic<BcMoeRemoteGeneration*> g_slot_table[BC_MOE_REMOTE_MAX_SLOTS];

BcMoeRemoteGeneration* live(BcMoeRemoteGeneration* g) { return g && g->open() ? g : nullptr; }
}  // namespace

extern "C" BcMoeRemoteGeneration* bc_moe_remote_lookup(int slot) {
    if (slot < 0 || slot >= BC_MOE_REMOTE_MAX_SLOTS) return nullptr;
    return g_slot_table[slot].load(std::memory_order_acquire);
}

extern "C" int bc_moe_remote_open_with(BcMoeRemoteOpenFn factory, int slot_base, int ranks, uint32_t capacity_limit,
                                       BcMoeRemoteGeneration** out) {
    if (!out) return BC_MOE_REMOTE_REFUSED;
    *out = nullptr;
    if (ranks < 1 || slot_base < 0 || slot_base + ranks > BC_MOE_REMOTE_MAX_SLOTS) return BC_MOE_REMOTE_REFUSED;
    int64_t max_rows = 0;
    uint32_t skip_owned = 0, shadow = 0, mask_only = 0;
    (void)bc_serving_remote_settings(&max_rows, &skip_owned, &shadow, &mask_only);
    /* Asked for in a production build the diagnostic modes must not be silently ignored (that would measure the wrong
     * thing): no generation opens, so every expert computes locally, and it is said. */
    if (!kDiagBuild && (shadow || mask_only)) {
        std::fprintf(stderr, "radiance: R3_MOE_WORKER_SHADOW / R3_MOE_WORKER_MASK_ONLY need the diagnostic build "
                             "(BC_MOE_REMOTE_DIAG, patch rad0004); remote MoE hand-off is off and every expert "
                             "computes locally\n");
        return BC_MOE_REMOTE_OK;
    }
    if (max_rows <= 0) return BC_MOE_REMOTE_OK;
    if (!factory) return BC_MOE_REMOTE_ABSENT;
    /* Refuse a bound slot before the factory has side effects. */
    for (int i = 0; i < ranks; ++i)
        if (g_slot_table[slot_base + i].load(std::memory_order_acquire)) return BC_MOE_REMOTE_BUSY;

    auto* g = new BcMoeRemoteGeneration;
    g->max_rows = max_rows;
    g->skip_owned = skip_owned;
    g->shadow = shadow;
    g->mask_only = mask_only;
    g->slot_base = slot_base;
    g->ranks = ranks;
    const BcMoeRemoteOpenArgs args{sizeof(BcMoeRemoteOpenArgs), capacity_limit, slot_base, ranks};
    /* Failure-atomic negotiation. The engine presets the table size it expects. A factory that fails has released
     * everything it allocated itself (its close is never called). A factory that succeeds has handed over its state; if
     * the table it returned is the wrong size the engine closes that state, once, through the head every table starts
     * with. A success that does not even fill the head leaves nothing the engine can close and is refused. */
    g->vt.struct_size = sizeof(BcMoeRemotePlugin);
    const int rc = factory(&args, &g->vt);
    if (rc != 0 || g->vt.struct_size != sizeof(BcMoeRemotePlugin)) {
        if (rc == 0 && g->vt.struct_size >= offsetof(BcMoeRemotePlugin, close) + sizeof(g->vt.close) && g->vt.close)
            g->vt.close(g->vt.self);
        delete g;
        return rc < 0 ? rc : BC_MOE_REMOTE_REFUSED;
    }
    for (int i = 0; i < ranks; ++i) {
        BcMoeRemoteGeneration* none = nullptr;
        if (g_slot_table[slot_base + i].compare_exchange_strong(none, g, std::memory_order_release,
                                                                std::memory_order_relaxed))
            continue;
        for (int j = 0; j < i; ++j) {
            BcMoeRemoteGeneration* mine = g;
            g_slot_table[slot_base + j].compare_exchange_strong(mine, nullptr, std::memory_order_release,
                                                                std::memory_order_relaxed);
        }
        if (g->vt.close) g->vt.close(g->vt.self);
        delete g;
        return BC_MOE_REMOTE_BUSY;
    }
    *out = g;
    return BC_MOE_REMOTE_OK;
}

extern "C" int bc_moe_remote_open(void* plugin_handle, int slot_base, int ranks, uint32_t capacity_limit,
                                  BcMoeRemoteGeneration** out) {
    BcMoeRemoteOpenFn factory = nullptr;
    if (plugin_handle) {
        (void)dlerror();
        factory = reinterpret_cast<BcMoeRemoteOpenFn>(dlsym(plugin_handle, BC_MOE_REMOTE_OPEN_SYMBOL));
        if (dlerror()) factory = nullptr;
    }
    return bc_moe_remote_open_with(factory, slot_base, ranks, capacity_limit, out);
}

extern "C" void bc_moe_remote_close(BcMoeRemoteGeneration* g) {
    if (!g) return;
    int expected = 1;
    if (!g->state.compare_exchange_strong(expected, 2, std::memory_order_acq_rel)) return;
    for (int i = 0; i < g->ranks; ++i) {
        BcMoeRemoteGeneration* mine = g;
        g_slot_table[g->slot_base + i].compare_exchange_strong(mine, nullptr, std::memory_order_release,
                                                               std::memory_order_relaxed);
    }
    if (g->vt.close) g->vt.close(g->vt.self);
    g->vt = BcMoeRemotePlugin{};
}

extern "C" void bc_moe_remote_destroy(BcMoeRemoteGeneration* g) {
    if (!g) return;
    bc_moe_remote_close(g);
    delete g;
}

extern "C" int bc_moe_remote_wanted(const BcMoeRemoteGeneration* g, int64_t step_rows) {
    return g && g->open() && step_rows >= 0 && step_rows <= g->max_rows;
}

extern "C" int bc_moe_remote_wanted_upto(const BcMoeRemoteGeneration* g, int64_t max_step_rows) {
    return g && g->open() && max_step_rows >= 0;
}

extern "C" int bc_moe_remote_layer_needed(const BcMoeRemoteGeneration* g, int layer) {
    return g && g->open() && (!g->vt.layer_needed || g->vt.layer_needed(g->vt.self, layer));
}

extern "C" const char* bc_moe_remote_route_observer(const BcMoeRemoteGeneration* g, int layer) {
    if (!g || !g->open() || !g->vt.route_observer || bc_moe_remote_layer_needed(g, layer)) return nullptr;
    return g->vt.route_observer(g->vt.self, layer);
}

extern "C" int bc_moe_remote_shadow(const BcMoeRemoteGeneration* g) {
    return kDiagBuild && g && g->open() && g->shadow;
}

extern "C" int bc_moe_remote_mask_only(const BcMoeRemoteGeneration* g) {
    return kDiagBuild && g && g->open() && g->mask_only;
}

extern "C" int bc_moe_remote_diag_build(void) {
    return kDiagBuild ? 1 : 0;
}

/* Per-step cost is one atomic exchange; the plugin hears only the transitions. */
extern "C" void bc_moe_remote_engine_step(BcMoeRemoteGeneration* g) {
    if (!g || !g->open()) return;
    if (!g->burst_active.exchange(true, std::memory_order_acq_rel) && g->vt.burst) g->vt.burst(g->vt.self, 1);
}

extern "C" void bc_moe_remote_engine_idle(BcMoeRemoteGeneration* g) {
    if (!g || !g->open()) return;
    if (g->burst_active.exchange(false, std::memory_order_acq_rel) && g->vt.burst) g->vt.burst(g->vt.self, 0);
}

/* Scheduler-thread and rank-thread calls into the generation's size-checked plugin table. The ticket originates only
 * from admission; b->step is debug identity and is never used to derive the actual epoch/slot/ticket id. A NULL
 * generation is "no remote" (zero ticket); a closed one is refused with BC_MOE_REMOTE_STALE before any dispatch. */
extern "C" int bc_moe_remote_admit(BcMoeRemoteGeneration* g, BcMoeRemoteTicket* out, int try_only, int world_size) {
    if (!out) return BC_MOE_REMOTE_REFUSED;
    *out = BcMoeRemoteTicket{};
    if (!g) return 0;
    if (!g->open()) return BC_MOE_REMOTE_STALE;
    return g->vt.admit ? g->vt.admit(g->vt.self, out, try_only, world_size) : BC_MOE_REMOTE_REFUSED;
}
extern "C" int bc_moe_remote_bind(BcMoeRemoteGeneration* g, BcMoeRemoteTicket ticket, int64_t step) {
    if (!ticket.ticket_id) return 0;
    if (!g) return BC_MOE_REMOTE_REFUSED;
    if (!g->open()) return BC_MOE_REMOTE_STALE;
    return g->vt.bind ? g->vt.bind(g->vt.self, ticket, step) : BC_MOE_REMOTE_REFUSED;
}
extern "C" int bc_moe_remote_cancel(BcMoeRemoteGeneration* g, BcMoeRemoteTicket ticket) {
    if (!ticket.ticket_id) return 0;
    if (!g) return BC_MOE_REMOTE_REFUSED;
    if (!g->open()) return BC_MOE_REMOTE_STALE;
    return g->vt.cancel ? g->vt.cancel(g->vt.self, ticket) : BC_MOE_REMOTE_REFUSED;
}
extern "C" int bc_moe_remote_host_done(BcMoeRemoteGeneration* g, BcMoeRemoteTicket ticket) {
    if (!ticket.ticket_id) return 0;
    if (!g) return BC_MOE_REMOTE_REFUSED;
    if (!g->open()) return BC_MOE_REMOTE_STALE;
    return g->vt.host_done ? g->vt.host_done(g->vt.self, ticket) : BC_MOE_REMOTE_REFUSED;
}
extern "C" void bc_moe_remote_fault(BcMoeRemoteGeneration* g) {
    if (g = live(g); g && g->vt.fault) g->vt.fault(g->vt.self);
}
extern "C" int bc_moe_remote_fault_reason(BcMoeRemoteGeneration* g, char* out, size_t n) {
    g = live(g);
    return g && g->vt.fault_reason && n ? g->vt.fault_reason(g->vt.self, out, n) : 0;
}
extern "C" int bc_moe_remote_finish_admission(BcMoeRemoteGeneration* g) {
    g = live(g);
    if (!g || !g->vt.finish_admission) return 0;
    g->vt.finish_admission(g->vt.self);
    return 1;
}
extern "C" uint64_t bc_moe_remote_owner(const BcMoeRemoteGeneration* g) {
    return g && g->open() ? g->vt.owner : 0;
}
extern "C" int64_t bc_moe_remote_stop_budget_ms(const BcMoeRemoteGeneration* g) {
    return g && g->open() ? g->vt.stop_budget_ms : 0;
}
extern "C" int bc_moe_remote_wait_finished(BcMoeRemoteGeneration* g, int64_t timeout_ms) {
    if (!g) return BC_MOE_REMOTE_REFUSED;
    if (!g->open()) return BC_MOE_REMOTE_STALE;
    return g->vt.wait_finished ? g->vt.wait_finished(g->vt.self, timeout_ms) : BC_MOE_REMOTE_REFUSED;
}
extern "C" int bc_moe_remote_before_pass(BcMoeRemoteGeneration* g, int rank, BcMoeRemoteTicket ticket, void* stream) {
    if (!g) return 0;   /* no hand-off for this engine: nothing to arm */
    if (!g->open()) return BC_MOE_REMOTE_STALE;
    return g->vt.before_pass ? g->vt.before_pass(g->vt.self, rank, ticket, stream) : BC_MOE_REMOTE_REFUSED;
}
extern "C" int bc_moe_remote_rank_done(BcMoeRemoteGeneration* g, int rank, BcMoeRemoteTicket ticket, void* stream) {
    if (!ticket.ticket_id) return 0;
    if (!g) return BC_MOE_REMOTE_REFUSED;
    if (!g->open()) return BC_MOE_REMOTE_STALE;
    return g->vt.rank_done ? g->vt.rank_done(g->vt.self, rank, ticket, stream) : BC_MOE_REMOTE_REFUSED;
}

extern "C" int bc_moe_remote_layer_map(BcMoeRemoteGeneration* g, int rank, int layer, int n_model, int expert_base,
                                       int n_expert, const int32_t* slot_of_expert, const BcMoeRemoteExpert* expert) {
    g = live(g);
    if (!g) return 0;
    const auto refuse = [&](const char* why) {
        std::fprintf(stderr, "radiance: the MoE remote hand-off cannot serve this layout: layer %d, rank %d, experts "
                     "[%d, %d) of %d: %s\n", layer, rank, expert_base, expert_base + n_expert, n_model, why);
        return -1;
    };
    if (!slot_of_expert || !expert || rank < 0 || rank >= g->ranks || n_expert <= 0 || expert_base < 0 ||
        n_expert > n_model - expert_base)
        return refuse("the rank's expert range is not inside the model's experts");
    std::vector<int32_t> whole;
    {
        std::lock_guard<std::mutex> lock(g->maps_mu);
        BcMoeRemoteGeneration::LayerMap& m = g->layer_maps[layer];
        if (m.slot.empty()) m.slot.assign((size_t)n_model, BcMoeRemoteGeneration::kUndeclared);
        if (m.slot.size() != (size_t)n_model) return refuse("the ranks disagree on the model's expert count");
        if (!m.range.empty() && std::memcmp(&m.expert, expert, sizeof(*expert)) != 0)
            return refuse("the ranks declare different experts");
        m.expert = *expert;
        for (const auto& other : m.range) {
            const int base = other.second.first, n = other.second.second;
            const bool same = base == expert_base && n == n_expert;
            const bool apart = base + n <= expert_base || expert_base + n_expert <= base;
            if (!same && !apart) return refuse("two ranks hold overlapping, unequal expert ranges");
        }
        for (int e = 0; e < n_expert; ++e) {
            const int32_t slot = slot_of_expert[e] < 0 ? -1 : expert_base + slot_of_expert[e];
            int32_t& have = m.slot[(size_t)(expert_base + e)];
            if (have == BcMoeRemoteGeneration::kUndeclared) have = slot;
            else if ((have < 0) != (slot < 0)) return refuse("the ranks disagree on which experts are protected");
        }
        m.range[rank] = { expert_base, n_expert };
        bool complete = true;
        for (int32_t slot : m.slot) complete &= slot != BcMoeRemoteGeneration::kUndeclared;
        if (complete) whole = m.slot;
        else if (m.range.size() == (size_t)g->ranks) return refuse("the ranks together do not hold every expert");
    }
    /* Never under maps_mu: the plugin may wait on a helper, and the placement rule (skip_unit) reads these maps. */
    if (!whole.empty() && g->vt.layer_map) g->vt.layer_map(g->vt.self, layer, n_model, whole.data(), expert);
    return 0;
}

/* BC_RSC61: the ownership test of bc_moe_remote_skip_unit without its placement conditions. */
extern "C" int bc_moe_remote_unit_elsewhere(const BcMoeRemoteGeneration* g, int rank, int layer, int expert) {
    if (!g || !g->open() || bc_moe_remote_shadow(g) || bc_moe_remote_mask_only(g)) return 0;
    {
        std::lock_guard<std::mutex> lock(g->maps_mu);
        const auto it = g->layer_maps.find(layer);
        if (it == g->layer_maps.end()) return 0;
        const auto held = it->second.range.find(rank);
        if (held == it->second.range.end() || expert < 0 || expert >= held->second.second) return 0;
        for (int32_t slot : it->second.slot)
            if (slot < 0) return 0;
        expert += held->second.first;
    }
    return g->vt.owns_expert && g->vt.owns_expert(g->vt.self, layer, expert) ? 1 : 0;
}

/* The key is the generation's address, which does not change when experts migrate. That is safe: the epoch check
 * (worker_epoch.h) refuses any map that moves an expert between the engine and the helpers, so a list of the
 * experts this rank computes, built once per generation, cannot go stale. */
extern "C" uint64_t bc_moe_remote_elsewhere_key(const BcMoeRemoteGeneration* g) {
    return g && g->open() ? (uint64_t)(uintptr_t)g : 0;
}

/* R3_MOE_WORKER_SKIP_OWNED=1: a helper-owned expert is not placed at all -- no VRAM, no host pool -- which is
 * what lets one engine rank (the R9700) hold a model whose experts it could not hold alone. Only when nothing
 * local will ever read the unit: every step is handed off (the hand-off cap covers the largest step), no
 * diagnostic recomputes owned experts locally, and the layer's runtime map gives the expert a regular slot with
 * no protected expert in the layer (those layers stay local; the helper drops ownership on exactly the same
 * test). */
extern "C" int bc_moe_remote_skip_unit(const BcMoeRemoteGeneration* g, int rank, int layer, int expert,
                                       int64_t max_step_rows) {
    if (!g || !g->open() || g->skip_owned == 0 || bc_moe_remote_shadow(g) || bc_moe_remote_mask_only(g)) return 0;
    if (g->max_rows < max_step_rows) return 0;
    {
        std::lock_guard<std::mutex> lock(g->maps_mu);
        const auto it = g->layer_maps.find(layer);
        if (it == g->layer_maps.end()) return 0;
        const auto held = it->second.range.find(rank);
        if (held == it->second.range.end() || expert < 0 || expert >= held->second.second) return 0;
        for (int32_t slot : it->second.slot)
            if (slot < 0) return 0;   /* a protected expert, or a range no rank declared yet */
        expert += held->second.first;
    }
    return g->vt.owns_expert && g->vt.owns_expert(g->vt.self, layer, expert) ? 1 : 0;
}

// The engine's wait for a helper to consume a published layer map (RUM06). Split out of the hook so it is tested on
// the host. It runs only at startup, while a helper loads its experts from disk layer by layer, so it is bounded by the
// helper startup deadline (kStartupWaitSeconds), not by the 30 s placement phase bound: a 6900 XT helper on a busy disk
// took 32 s for one layer and stopped the start. A helper that faults ends the wait at once; one that is alive but never
// consumes ends it at the deadline with the sticky helper fault, which lets teardown proceed.
#pragma once
#include "moe_remote_shm.h"
#include "worker_epoch.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <string>
#include <vector>

namespace r3::layer_map {
/* The RAD13 layer-range diagnostic was retired with RSC12. Keep the
 * enabled rule shared with the planner when layer admission changes. */
inline bool layer_enabled(uint32_t) { return true; }

/* The slot map the helpers read for a layer: all local (-1) past the model's experts, and everywhere in a layer that
 * is disabled or has a protected expert (slot_of_expert < 0). Every rank of a replicated layer publishes the same
 * input, so the same output. */
inline std::vector<int32_t> helper_map(const int32_t* slot_of_expert, int n_expert, uint32_t expert_count,
                                       bool enabled, bool* local) {
    std::vector<int32_t> map(expert_count, -1);
    bool keep_local = !enabled;
    for (int e = 0; e < n_expert; ++e) keep_local |= slot_of_expert[e] < 0;
    if (!keep_local)
        for (int e = 0; e < n_expert; ++e) map[(size_t)e] = slot_of_expert[e];
    if (local) *local = keep_local;
    return map;
}
/* The helpers hold layers [0, layers). An engine layer past them (a draft layer they did not take) is the engine's
 * own; anything else out of range is a protocol error. */
enum class OwnerScope { Held, EngineOnly, Invalid };
inline OwnerScope owner_scope(int layer, int expert, uint32_t layers, uint32_t experts) {
    if (layer < 0 || expert < 0 || (uint32_t)expert >= experts) return OwnerScope::Invalid;
    return (uint32_t)layer < layers ? OwnerScope::Held : OwnerScope::EngineOnly;
}
/* The graph eligibility envelope: the layers that may hold a helper-owned expert, from the generation's owner map
 * once every helper has registered. Helpers can only drop owned entries before the bootstrap seal (an expert never
 * moves between the engine and a helper afterwards, placement_candidate_valid), so a layer with no helper-owned entry
 * here can never get one, whatever the helper count and wherever live placement moves experts between helpers. A
 * layer with any non-local owner is kept, including an owner id no helper has (conservative). An unreadable map or
 * slot, or a segment with no helpers, returns an empty mask, which keeps every layer. */
inline std::vector<uint8_t> graph_layers(const void* map, uint32_t slot) {
    using namespace r3::moe_shm;
    const auto* h = static_cast<const Header*>(map);
    if (!h || slot > 1 || h->helper_count == 0 || !generation_map(map, slot)) return {};
    std::vector<uint8_t> needed(h->layer_count, 0);
    for (uint32_t l = 0; l < h->layer_count; ++l)
        for (uint32_t e = 0; e < h->expert_count; ++e)
            if (owner_at(map, slot, l, e) != kOwnerLocal) needed[l] = 1;
    return needed;
}
inline bool graph_layer_needed(const std::vector<uint8_t>& mask, int layer) {
    return layer < 0 || size_t(layer) >= mask.size() || mask[size_t(layer)] != 0;
}
}  // namespace r3::layer_map

enum class MapWait { Consumed, Faulted, Timeout, Error };

/* The absolute CLOCK_MONOTONIC deadline `bound` from now, in the form wait_for takes. */
inline timespec deadline_after(std::chrono::nanoseconds bound) {
    timespec deadline{};
    clock_gettime(CLOCK_MONOTONIC, &deadline);
    const int64_t ns = static_cast<int64_t>(bound.count()) + deadline.tv_nsec;
    deadline.tv_sec += static_cast<time_t>(ns / 1000000000);
    deadline.tv_nsec = static_cast<long>(ns % 1000000000);
    return deadline;
}

inline MapWait await_layer_consumed(r3::moe_shm::Header* h, int layer, std::chrono::nanoseconds bound) {
    using namespace r3::moe_shm;
    timespec deadline = deadline_after(bound);
    const uint32_t* consumed = &h->layer_map_consumed[layer];
    switch (wait_for(h, &deadline, [&] { return load(consumed) == 1; })) {
        case WaitResult::Ready: return MapWait::Consumed;
        case WaitResult::Fault: return MapWait::Faulted;
        case WaitResult::Timeout: raise_fault(h); return MapWait::Timeout;   /* sticky: unblocks every other wait */
        default: raise_fault(h); return MapWait::Error;
    }
}

/* The bound the engine gives a helper to consume a layer map: the helper startup deadline, the one for segment attach,
 * registration and the bootstrap seal. */
inline std::chrono::nanoseconds layer_map_bound() {
    return std::chrono::seconds(r3::moe_shm::kStartupWaitSeconds);
}

/* Startup-only record of how long the engine waited, per layer, for helpers to consume published maps. The waits happen
 * at the first mailbox instance (PendingMaps::settle), so their sum is the part of engine startup the helpers' bootstrap
 * holds up. Read once, when the first rank attaches after the bootstrap seal. */
struct MapWaitStats {
    struct Layer { uint64_t calls = 0, total_ns = 0, max_ns = 0; };
    std::vector<Layer> layer;
    void record(uint32_t l, uint64_t ns) {
        if (layer.size() <= l) layer.resize(size_t(l) + 1);
        Layer& x = layer[l];
        ++x.calls; x.total_ns += ns; x.max_ns = std::max(x.max_ns, ns);
    }
    Layer total() const {
        Layer t;
        for (const Layer& x : layer) { t.calls += x.calls; t.total_ns += x.total_ns; t.max_ns = std::max(t.max_ns, x.max_ns); }
        return t;
    }
    /* One line: `libr3: layer_map_wait {"calls":N,"total_ns":T,"max_ns":M,"per_layer":[[layer,calls,total_ns,max_ns],...]}` */
    std::string line() const {
        const Layer t = total();
        std::string o = "libr3: layer_map_wait {\"calls\":" + std::to_string(t.calls) + ",\"total_ns\":" +
                        std::to_string(t.total_ns) + ",\"max_ns\":" + std::to_string(t.max_ns) + ",\"per_layer\":[";
        bool first = true;
        for (size_t l = 0; l < layer.size(); ++l) {
            if (!layer[l].calls) continue;
            if (!first) o += ',';
            first = false;
            o += "[" + std::to_string(l) + "," + std::to_string(layer[l].calls) + "," +
                 std::to_string(layer[l].total_ns) + "," + std::to_string(layer[l].max_ns) + "]";
        }
        return o + "]}";
    }
};

/* await_layer_consumed, with the monotonic wall of the wait added to `stats` whatever its outcome. */
inline MapWait await_layer_consumed_timed(r3::moe_shm::Header* h, int layer, std::chrono::nanoseconds bound,
                                          MapWaitStats* stats) {
    const auto t0 = std::chrono::steady_clock::now();
    const MapWait r = await_layer_consumed(h, layer, bound);
    if (stats && layer >= 0)
        stats->record(uint32_t(layer), uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0).count()));
    return r;
}

/* The layers the engine has published and the helpers have not yet been waited on for (RUM47). Publishing a map is only
 * a store and a wake: the rank that declares the layers must not sit in front of the collective inits (a kernel init
 * runs after the whole graph is declared, and a collective's init is a rendezvous every rank must reach inside its own
 * bound), so the wait for the helpers to consume the maps happens at the first use that needs them, here `settle`.
 * Nothing in this class holds its lock across a wait: a rank publishing the next layer is never held up by a rank settling. */
class PendingMaps {
public:
    struct Result { uint32_t layer; MapWait wait; };
    void published(uint32_t layer) {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_.size() <= layer) state_.resize(size_t(layer) + 1, kNone);
        if (state_[layer] == kNone) state_[layer] = kPublished;
    }
    /* Waits, with `bound` each, for every layer published and not yet settled; one result per layer waited on. A layer
     * settles once, whatever the outcome: a timeout has raised the sticky helper fault, so a second wait would only
     * repeat it. */
    std::vector<Result> settle(r3::moe_shm::Header* h, std::chrono::nanoseconds bound) {
        std::vector<uint32_t> todo;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (size_t l = 0; l < state_.size(); ++l)
                if (state_[l] == kPublished) { state_[l] = kSettling; todo.push_back(uint32_t(l)); }
        }
        std::vector<Result> out;
        for (uint32_t l : todo) {
            MapWaitStats one;
            const MapWait r = await_layer_consumed_timed(h, int(l), bound, &one);
            std::lock_guard<std::mutex> lk(mu_);
            stats_.record(l, one.layer[l].total_ns);
            state_[l] = kSettled;
            out.push_back({l, r});
        }
        return out;
    }
    size_t unsettled() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (uint8_t s : state_) n += s == kPublished || s == kSettling;
        return n;
    }
    std::string line() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_.line();
    }
private:
    enum : uint8_t { kNone = 0, kPublished, kSettling, kSettled };
    mutable std::mutex mu_;
    std::vector<uint8_t> state_;
    MapWaitStats stats_;
};

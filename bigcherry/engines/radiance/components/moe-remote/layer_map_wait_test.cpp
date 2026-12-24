// RUM06 review P1-1: the wait for a helper to consume a published layer map is bounded. A helper that is alive but
// never consumes ends the wait at its bound with a sticky helper fault (every later wait returns at once), a consumed
// map and a faulted helper end it at once, and teardown after the fault is not blocked.
#include "layer_map_wait.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <sys/mman.h>
#include <thread>

using namespace r3::moe_shm;
namespace wire = r3::moe_shm::v26;
using std::chrono::milliseconds;

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "r3_layer_map_wait_test: FAILED %s\n", what); std::exit(1); }
}
constexpr uint64_t kManifest = 0x13572680ae691d31ull;
constexpr LayoutShape kShape{128, 2, 3, 8, 128, 64};

int main() {
    {   /* One TP rank (or two replicas) publishing a layer with protected experts: the same all-local map each time. */
        const int32_t protected_slots[4] = {0, -1, 1, 2};
        bool local = false;
        const auto first = r3::layer_map::helper_map(protected_slots, 4, 6, true, &local);
        check(local && first == std::vector<int32_t>(6, -1), "tp1 map");
        check(r3::layer_map::helper_map(protected_slots, 4, 6, true, nullptr) == first, "tp1 map");
        const int32_t plain[4] = {3, 0, 1, 2};
        check((r3::layer_map::helper_map(plain, 4, 6, true, &local) == std::vector<int32_t>{3, 0, 1, 2, -1, -1}), "tp1 map");
        check(!local && r3::layer_map::helper_map(plain, 4, 6, false, &local) == first && local, "tp1 map");
        using r3::layer_map::OwnerScope;
        using r3::layer_map::owner_scope;
        check(owner_scope(47, 511, 48, 512) == OwnerScope::Held, "tp1 map");
        check(owner_scope(48, 0, 48, 512) == OwnerScope::EngineOnly, "tp1 map");   /* a draft layer: no fault */
        check(owner_scope(-1, 0, 48, 512) == OwnerScope::Invalid, "tp1 map");
        check(owner_scope(0, 512, 48, 512) == OwnerScope::Invalid, "tp1 map");
    }

    const Topology topo{1, 1};
    Layout layout{};
    check(wire::layout_for(kShape, 2, topo, &layout) == Refusal::None, "layout");
    void* data = mmap(nullptr, size_t(layout.bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(data != MAP_FAILED, "map");
    check(wire::init(data, size_t(layout.bytes), kShape, 2, topo, kManifest) == Refusal::None, "init");
    Header* h = static_cast<Header*>(data);

    // The immutable initial owner map permits pruning wholly local layers.
    using namespace r3::layer_map;
    check(graph_layers(data, 0) == std::vector<uint8_t>({0, 0}), "initial local layers");
    generation_map(data, 0)[h->expert_count + h->expert_count - 1] = 0;
    const auto frozen = graph_layers(data, 0);
    check(frozen == std::vector<uint8_t>({0, 1}), "remote expert activates layer");
    generation_map(data, 0)[h->expert_count + h->expert_count - 1] = kOwnerLocal;
    check(!graph_layer_needed(frozen, 0) && graph_layer_needed(frozen, 1), "frozen mask");
    check(graph_layer_needed({}, 0) && graph_layer_needed(frozen, -1) &&
          graph_layer_needed(frozen, 2), "unknown layers retain graph work");
    check(graph_layers(data, 2).empty(), "invalid slot stays conservative");

    // The envelope for any helper count: a layer is kept when any helper (or an id no helper has) owns an expert in it.
    {
        constexpr uint32_t kLayers = 4;
        for (uint32_t helpers : {1u, 2u, 3u}) {
            const Topology t{helpers, 1};
            Layout l{};
            check(wire::layout_for(kShape, kLayers, t, &l) == Refusal::None, "multi-helper layout");
            void* seg = mmap(nullptr, size_t(l.bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            check(seg != MAP_FAILED, "multi-helper map");
            check(wire::init(seg, size_t(l.bytes), kShape, kLayers, t, kManifest) == Refusal::None, "multi-helper init");
            const auto* hh = static_cast<const Header*>(seg);
            auto* owners = generation_map(seg, 0);
            const auto set = [&](uint32_t layer, uint32_t expert, uint8_t owner) {
                owners[size_t(layer) * hh->expert_count + expert] = owner;
            };
            check(graph_layers(seg, 0) == std::vector<uint8_t>(kLayers, 0), "no helper-owned expert: every layer prunable");
            set(1, hh->expert_count - 1, uint8_t(helpers - 1));   /* the last helper alone owns one expert */
            set(2, 0, 0);                                         /* the first helper owns another layer's expert */
            for (uint32_t e = 0; e < hh->expert_count; ++e) set(3, e, uint8_t(e % helpers));   /* heterogeneous owners */
            check(graph_layers(seg, 0) == std::vector<uint8_t>({0, 1, 1, 1}), "owned layers kept for any helper count");
            const auto frozen = graph_layers(seg, 0);
            for (uint32_t e = 0; e < hh->expert_count; ++e) set(3, e, kOwnerLocal);   /* every owner dropped after the snapshot */
            set(1, hh->expert_count - 1, kOwnerLocal);
            check(graph_layer_needed(frozen, 1) && graph_layer_needed(frozen, 3) && !graph_layer_needed(frozen, 0),
                  "later drops leave the frozen envelope a valid upper bound");
            check(graph_layers(seg, 0) == std::vector<uint8_t>({0, 0, 1, 0}), "a re-snapshot shrinks to the remaining owners");
            set(0, 1, uint8_t(helpers));   /* an owner id no helper has: kept, conservatively */
            check(graph_layers(seg, 0)[0] == 1, "an unknown owner id keeps its layer");
            check(graph_layers(seg, 2).empty(), "an invalid slot keeps every layer");
            munmap(seg, size_t(l.bytes));
        }
    }

    // Consumed already: returns at once.
    __atomic_store_n(&h->layer_map_consumed[0], 1u, __ATOMIC_RELEASE);
    check(await_layer_consumed(h, 0, milliseconds(1000)) == MapWait::Consumed, "consumed map ends the wait");

    // Consumed by the helper while the engine waits: woken, not timed out.
    std::thread helper([&] {
        std::this_thread::sleep_for(milliseconds(30));
        __atomic_store_n(&h->layer_map_consumed[1], 1u, __ATOMIC_RELEASE);
        notify(h);
    });
    check(await_layer_consumed(h, 1, milliseconds(5000)) == MapWait::Consumed, "a late consume wakes the waiter");
    helper.join();

    // A helper that is alive but never consumes: the wait ends at its bound, the fault is raised and sticky.
    check(!load(&h->helper_fault), "no fault yet");
    const auto t0 = std::chrono::steady_clock::now();
    check(await_layer_consumed(h, 1, milliseconds(1)) == MapWait::Consumed, "layer 1 already consumed");
    __atomic_store_n(&h->layer_map_consumed[1], 0u, __ATOMIC_RELEASE);
    check(await_layer_consumed(h, 1, milliseconds(40)) == MapWait::Timeout, "alive but never consuming: bounded");
    const auto waited = std::chrono::steady_clock::now() - t0;
    check(waited >= milliseconds(40) && waited < milliseconds(4000), "the wait lasted its bound, not forever");
    check(load(&h->helper_fault) != 0, "a missed bound raises the sticky helper fault");

    // Teardown after the fault is not blocked: every later wait returns at once, whatever the bound.
    const auto t1 = std::chrono::steady_clock::now();
    check(await_layer_consumed(h, 1, milliseconds(100000)) == MapWait::Faulted, "faulted helper ends the wait");
    check(await_layer_consumed(h, 0, milliseconds(100000)) == MapWait::Faulted, "fault wins over a consumed map");
    check(std::chrono::steady_clock::now() - t1 < milliseconds(1000), "no wait after the fault");

    // The helper-registration wait uses the same derived bound, expressed as an absolute monotonic deadline.
    timespec now{}; clock_gettime(CLOCK_MONOTONIC, &now);
    const timespec d = deadline_after(milliseconds(1500));
    const int64_t delta_ms = (int64_t(d.tv_sec) - now.tv_sec) * 1000 + (d.tv_nsec - now.tv_nsec) / 1000000;
    check(delta_ms >= 1490 && delta_ms <= 1600 && d.tv_nsec >= 0 && d.tv_nsec < 1000000000, "absolute deadline after a bound");
    check(layer_map_bound() == std::chrono::seconds(kStartupWaitSeconds), "bound is the helper startup deadline");
    check(layer_map_bound() > std::chrono::nanoseconds(r3::epoch::Deadlines{}.ready_ns), "a layer load may outlast a placement phase");

    // The engine's wait total and max per layer (MapWaitStats), with a fake helper that consumes each layer late.
    // A fresh segment: the fault above is sticky.
    void* data2 = mmap(nullptr, size_t(layout.bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(data2 != MAP_FAILED && wire::init(data2, size_t(layout.bytes), kShape, 2, topo, kManifest) == Refusal::None, "init 2");
    Header* h2 = static_cast<Header*>(data2);
    MapWaitStats stats;
    check(stats.total().calls == 0 && stats.line() == "libr3: layer_map_wait {\"calls\":0,\"total_ns\":0,\"max_ns\":0,\"per_layer\":[]}",
          "empty stats line");
    const int delays_ms[2] = {30, 60};
    std::thread fake([&] {
        for (int l = 0; l < 2; ++l) {
            std::this_thread::sleep_for(milliseconds(delays_ms[l]));
            __atomic_store_n(&h2->layer_map_consumed[l], 1u, __ATOMIC_RELEASE);
            notify(h2);
        }
    });
    for (int l = 0; l < 2; ++l)
        check(await_layer_consumed_timed(h2, l, milliseconds(5000), &stats) == MapWait::Consumed, "timed wait consumed");
    fake.join();
    // A wait that is already satisfied still counts as a call, with a tiny wall.
    check(await_layer_consumed_timed(h2, 0, milliseconds(5000), &stats) == MapWait::Consumed, "timed wait, already consumed");
    check(stats.layer[0].calls == 2 && stats.layer[1].calls == 1, "calls per layer");
    check(stats.layer[0].max_ns >= 30000000ull && stats.layer[1].max_ns >= 30000000ull, "waits cover the helper's delay");
    const auto tot = stats.total();
    check(tot.calls == 3 && tot.total_ns >= 60000000ull && tot.max_ns == std::max(stats.layer[0].max_ns, stats.layer[1].max_ns) &&
          tot.total_ns == stats.layer[0].total_ns + stats.layer[1].total_ns, "totals and max");
    const std::string line = stats.line();
    check(line.rfind("libr3: layer_map_wait {\"calls\":3,\"total_ns\":", 0) == 0 &&
          line.find("\"per_layer\":[[0,2,") != std::string::npos && line.find(",[1,1,") != std::string::npos &&
          line.find('\n') == std::string::npos, "stats line format");
    // A bounded timeout is recorded too (the wait wall is the bound), and a null sink is allowed.
    MapWaitStats late;
    __atomic_store_n(&h2->layer_map_consumed[1], 0u, __ATOMIC_RELEASE);
    check(await_layer_consumed_timed(h2, 1, milliseconds(40), &late) == MapWait::Timeout, "timeout through timed wait");
    check(late.layer[1].calls == 1 && late.layer[1].total_ns >= 40000000ull, "timeout wall recorded");
    check(await_layer_consumed_timed(h2, 1, milliseconds(40), nullptr) == MapWait::Faulted, "null sink allowed");
    munmap(data2, size_t(layout.bytes));

    // RUM47: publishing a layer map does not wait for the helper; the wait is `settle`, once, at the first use.
    {
        void* data3 = mmap(nullptr, size_t(layout.bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(data3 != MAP_FAILED && wire::init(data3, size_t(layout.bytes), kShape, 2, topo, kManifest) == Refusal::None, "init 3");
        Header* h3 = static_cast<Header*>(data3);
        PendingMaps pending;
        const auto p0 = std::chrono::steady_clock::now();
        pending.published(0);
        pending.published(1);
        pending.published(1);   /* the second rank publishes the same layer: still one wait */
        check(std::chrono::steady_clock::now() - p0 < milliseconds(1000), "publishing does not wait for the helper");
        check(pending.unsettled() == 2, "two layers wait to be settled");
        check(pending.settle(h3, milliseconds(1)).size() == 2 && pending.unsettled() == 0, "settle covers the published layers");
        munmap(data3, size_t(layout.bytes));

        void* data4 = mmap(nullptr, size_t(layout.bytes), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(data4 != MAP_FAILED && wire::init(data4, size_t(layout.bytes), kShape, 2, topo, kManifest) == Refusal::None, "init 4");
        Header* h4 = static_cast<Header*>(data4);
        PendingMaps late;
        late.published(0);
        late.published(1);
        std::thread fake4([&] {
            for (int l = 0; l < 2; ++l) {
                std::this_thread::sleep_for(milliseconds(30));
                __atomic_store_n(&h4->layer_map_consumed[l], 1u, __ATOMIC_RELEASE);
                notify(h4);
            }
        });
        const auto res = late.settle(h4, milliseconds(5000));
        fake4.join();
        check(res.size() == 2 && res[0].layer == 0 && res[1].layer == 1 && res[0].wait == MapWait::Consumed &&
              res[1].wait == MapWait::Consumed, "settle waits for the helper to consume each layer");
        check(late.settle(h4, milliseconds(5000)).empty(), "a settled layer is not waited on again");
        late.published(1);
        check(late.settle(h4, milliseconds(5000)).empty(), "republishing a settled layer adds no wait");
        check(late.line().find("\"calls\":2,") != std::string::npos, "the wait is recorded per layer");
        // A layer published later (the other rank's declare still running) is settled by the next call.
        late.published(0);   /* settled already */
        PendingMaps never;
        never.published(0);
        __atomic_store_n(&h4->layer_map_consumed[0], 0u, __ATOMIC_RELEASE);
        const auto bad = never.settle(h4, milliseconds(20));
        check(bad.size() == 1 && bad[0].wait == MapWait::Timeout, "a never-consumed map ends at its bound");
        check(never.settle(h4, milliseconds(20)).empty() && load(&h4->helper_fault) != 0, "the fault is sticky and the layer settled");
        munmap(data4, size_t(layout.bytes));
    }

    munmap(data, size_t(layout.bytes));
    std::puts("r3_layer_map_wait_test: OK");
}

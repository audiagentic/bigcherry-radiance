#include "moe_backend.h"
#include "moe_remote_shm.h"
#include "rad_format.h"
#include "rad_encoding.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#include "worker_settings.h"
#include "worker_container.h"
#include "worker_hostref.h"

#include "moe_remote_gpu.h"

#include "worker_shape.h"
#include "worker_share.h"
#include "worker_owners.h"
#include "mailbox_trace_math.h"
#include "worker_harness.h"
#include "worker_combine.h"
#include "worker_config.h"
#include "worker_cpu.h"
#include "worker_segment.h"
#include "worker_lanes.h"
#include "worker_epoch.h"
#include "worker_forced_move.h"
#include "worker_policy_driver.h"

extern "C" int rad_code_preload(int ord, const void* caller) __attribute__((weak));

/* The lanes with a stream: those the runner serves, or every protocol lane with power save off. */
static std::vector<bool> lanes_open(bool save, uint32_t count, uint32_t index, uint32_t world, uint32_t classes) {
    std::vector<bool> all;
    v26::Counts counts{};
    if (v26::counts_for({count, world}, &counts) != Refusal::None) return all;
    all.assign(counts.lanes, true);
    return save ? served_lanes(count, index, world, classes) : all;
}

/* One expert runner, from the model to its clean stop, on the calling thread's RunnerContext. before_first_wait is called once,
 * before it waits for anything outside itself; argv is the model, or a diagnostic subcommand. */
static int run_runner(int argc, char** argv, void (*before_first_wait)()) {
    auto& context = r3_serving::runner();
    const auto& settings = context.settings;
    if (argc >= 4 && std::strcmp(argv[1], "--describe") == 0) {
        Container model;
        if (!model.open(argv[2])) {
            std::fprintf(stderr, "r3_moe_worker: --describe %s: not a container\n", argv[2]);
            return 2;
        }
        return backend_accepts(model, argv[3], true) ? 0 : 3;
    }
    std::fprintf(stderr, "r3_moe_worker: role %s, segment %s\n", settings.role.c_str(), settings.handoff.shm.c_str());
    if (settings.vecio)
        std::fprintf(stderr, "r3_moe_worker: R3_MOE_WORKER_VECIO on - 16-byte lane I/O\n");
    if (settings.sparse_act)
        std::fprintf(stderr, "r3_moe_worker: R3_MOE_WORKER_SPARSE_ACT on - sparse large-lane activation copy\n");
    /* --replay-sweep MODEL FILE...: one process, one model load and one expert allocation for every capture, each replayed
     * once under the one immutable manifest. */
    static std::vector<ReplayInput> sweep_replays;
    static std::string sweep_layer, sweep_rows;
    static const char* sweep_argv[8];
    if (argc >= 4 && std::strcmp(argv[1], "--replay-sweep") == 0) {
        sweep_replays.resize((size_t)(argc - 3));
        for (int i = 3; i < argc; ++i)
            if (!load_replay(argv[i], &sweep_replays[(size_t)(i - 3)])) {
                std::fprintf(stderr, "r3_moe_worker: --replay-sweep %s: invalid capture\n", argv[i]);
                return 2;
            }
        g_replay = &sweep_replays[0];
        sweep_layer = std::to_string(g_replay->hd.layer);
        sweep_rows = std::to_string(g_replay->hd.rows);
        const char* rebuilt[] = {argv[0], "--compare", argv[2], "--layer",
                                 sweep_layer.c_str(), "--rows", sweep_rows.c_str(), nullptr};
        std::copy(std::begin(rebuilt), std::end(rebuilt), sweep_argv);
        argv = const_cast<char**>(sweep_argv);
        argc = 7;
    }
    static ReplayInput replay;
    static std::string replay_layer, replay_rows;
    static const char* replay_argv[8];
    if (sweep_replays.empty() && argc == 4 && std::strcmp(argv[1], "--replay") == 0) {
        if (!load_replay(argv[3], &replay)) {
            std::fprintf(stderr, "r3_moe_worker: --replay %s: not a capture file\n", argv[3]);
            return 2;
        }
        g_replay = &replay;
        replay_layer = std::to_string(replay.hd.layer);
        replay_rows = std::to_string(replay.hd.rows);
        const char* rebuilt[] = {argv[0], "--compare", argv[2], "--layer", replay_layer.c_str(), "--rows",
                                 replay_rows.c_str(), nullptr};
        std::copy(std::begin(rebuilt), std::end(rebuilt), replay_argv);
        argv = const_cast<char**>(replay_argv);
        argc = 7;
        std::fprintf(stderr, "r3_moe_worker: replay layer %u rows %u routes %u\n", replay.hd.layer, replay.hd.rows,
                     replay.hd.route_count);
    }
    bool compare =argc > 1 && std::strcmp(argv[1], "--compare") == 0;
    bool synthetic_protect = compare && argc > 2 &&
        std::strcmp(argv[argc - 1], "--synthetic-protect") == 0;
    const int carg = argc - (synthetic_protect ? 1 : 0);
    const char* model_path = nullptr;
    uint32_t compare_layer = 0, compare_rows = 0;
    bool compare_one_layer = false;
    if (compare) {
        if (carg == 5 && std::strcmp(argv[3], "--rows") == 0) {
            if (!parse_u32(argv[4], 1, kMaxRows, &compare_rows)) {
                std::fprintf(stderr, "usage: r3_moe_worker --compare MODEL.rad --rows M\n");
                return 2;
            }
        } else if (carg == 7 && std::strcmp(argv[3], "--layer") == 0 &&
                   std::strcmp(argv[5], "--rows") == 0 &&
                   parse_u32(argv[4], 0, kMaxLayers - 1, &compare_layer) &&
                   parse_u32(argv[6], 1, kMaxRows, &compare_rows)) {
            compare_one_layer = true;
        } else {
            std::fprintf(stderr,
                "usage: r3_moe_worker --compare MODEL.rad [--layer L] --rows M [--synthetic-protect]\n");
            return 2;
        }
        model_path = argv[2];
    } else {
        if (argc != 2) {
            std::fprintf(stderr, "usage: r3_moe_worker MODEL.rad\n");
            return 2;
        }
        model_path = argv[1];
    }

    WorkerConfig cfg(settings);
    if (std::string why; !cfg.configure_placement(settings, &why)) {
        std::fprintf(stderr, "r3_moe_worker: manifest: %s\n", why.c_str());
        return 2;
    }

    Container model;
    if (!model.open(model_path) || model.layers > kMaxLayers) {
        std::fprintf(stderr, "r3_moe_worker: cannot open/validate %s\n", model_path);
        return 1;
    }

    const bool cpu = cfg.cpu && !compare;
    std::unique_ptr<r3_moe_gpu::Runner> gpu;
    if (!cpu) {
        // The planner and worker admit the same complete set before any GPU
        // weight setup. The actual provider still checks its device/layout.
        MoeWeightDesc weight{};
        if (!bc::experts::backend_accepts(model, settings.role.c_str(), settings.formats.c_str(),
                                         false, &weight))
            return 1;
        gpu = std::make_unique<r3_moe_gpu::Runner>(model);
        if (!gpu->open()) {
            std::fprintf(stderr, "r3_moe_worker: GPU backend open failed\n");
            return 1;
        }
        if (!gpu->set_weight_format(weight.format)) {
            std::fprintf(stderr, "r3_moe_worker: GPU weight-format setup failed\n");
            return 1;
        }
    }

    /* N helpers behind an engine of M ranks (RAD49) share one segment; helper 0 creates it, the others attach, each owns
     * its share of the candidates and serves its own slots, slot_of(index, r, M) for every engine rank r. The helper
     * computes every expert at full width; a layer's consumer rank adds it once. */
    const uint32_t helper_index = cfg.helper_index, helper_count = cfg.helper_count, engine_ranks = cfg.engine_ranks;
    v26::Counts topology_counts{};
    const auto refusal = v26::counts_for({helper_count, engine_ranks}, &topology_counts);
    if (helper_index >= helper_count || refusal != Refusal::None) {
        std::fprintf(stderr, "r3_moe_worker: helper %u of %u behind %u engine ranks: "
                     "invalid v26 topology or index (typed refusal %u; combine mask %u bits)\n",
                     helper_index, helper_count, engine_ranks, unsigned(refusal), kCombineMaskBits);
        return 2;
    }
    /* Compare and replay build a one-helper, one-rank segment before preparing their lanes. */
    if (gpu && !gpu->set_engine_world(compare ? 1u : engine_ranks, compare ? 1u : helper_count)) return 2;
    uint64_t budgets[r3::worker_share::kMaxHelperShares] = {};
    for (uint32_t i = 0; i < cfg.helper_count; ++i)
        budgets[i] = settings.budgets_mib.at(i) * 1024ull * 1024ull;
    const SmallClasses lane_classes = helper_small_classes();
    if (!lane_classes.count) {
        std::fprintf(stderr, "r3_moe_worker: no small lane classes available\n");
        return 1;
    }
    const uint32_t lane_large_rows = helper_max_rows();
    // Serving reserves every configured lane at its manifest capacity.
    // Compare/sweep instead primes only the first request's active row
    // class, before the arena memory-fit check. Later captures re-plan.
    r3::replay::LanePlan first_compare{};
    if (compare && !r3::replay::lane_plan(
            lane_classes.rows, lane_classes.count, compare_rows,
            g_replay ? g_replay->hd.route_count : compare_rows * gpu->shape_.top_k,
            gpu->shape_.top_k, &first_compare)) {
        std::fprintf(stderr, "r3_moe_worker: invalid compare lane sizing\n");
        return 2;
    }
    if (gpu &&
        (!gpu->prime_weight_layout() ||
         !gpu->prepare_lanes(lane_classes.rows, lane_classes.count,
                             compare ? first_compare.large_rows : lane_large_rows,
                             compare ? first_compare.open :
                                       lanes_open(cfg.power_save, helper_count, helper_index, engine_ranks, lane_classes.count),
                             compare ? first_compare.dense_routes : 0))) {
        std::fprintf(stderr, "r3_moe_worker: GPU lane preparation failed\n");
        return 1;
    }
    Owned owned;
    if (g_replay) {
        /* A replay owns exactly the experts the captured request routes to: the capturing helper's ownership
         * (one of two, by heat) is not this process's, and an unowned route would never complete. */
        std::set<std::pair<uint32_t, uint32_t>> seen;
        auto own_routes = [&](const ReplayInput& ri) {
            for (const Route& r : ri.routes)
                if (uint32_t(r.expert) < model.experts &&
                    seen.emplace(ri.hd.layer, (uint32_t)r.expert).second)
                    owned.expert.emplace_back(ri.hd.layer, (uint32_t)r.expert);
        };
        if (sweep_replays.empty()) own_routes(*g_replay);
        else for (const ReplayInput& ri : sweep_replays) own_routes(ri);
        for (auto [l, e] : owned.expert) {
            const int64_t bytes = laid_out_bytes(model, gpu.get(), l, e);
            if (bytes <= 0 || uint64_t(bytes) > UINT64_MAX - owned.bytes) {
                std::fprintf(stderr, "r3_moe_worker: replay expert (%u,%u) cannot be laid out\n", l, e);
                return 1;
            }
            owned.bytes += uint64_t(bytes);
        }
        std::fprintf(stderr,
            "r3_moe_worker: replay selects only capture-routed experts, not the full serving budget set\n");
    } else if (!select_owned(model, gpu.get(), budgets, helper_index, helper_count, &owned)) {
        return 1;
    }
#if R3MOE_NATIVE_PREQUEUE
    // Who pre-queues, decided once: the room report counts the tables of exactly the helpers that will allocate them.
    const bool prequeue_format = gpu && (gpu->weight_format() == MOE_FMT_IQ8R || gpu->weight_format() == MOE_FMT_IQR ||
                                         gpu->weight_format() == MOE_FMT_W4NL64);
    const bool prequeue_qualifies = cfg.power_save && !cfg.policy.enabled && !cfg.force_enabled;
    if (!compare && !g_replay && cfg.prequeue_auto && prequeue_format && prequeue_qualifies) {
        const auto served = served_lanes(helper_count, helper_index, engine_ranks, lane_classes.count);
        uint32_t small = 0;
        for (uint32_t lane = 0; lane < served.size(); ++lane)
            small += served[lane] && lane_is_small(lane, uint32_t(served.size() / kClasses));
        gpu->expect_prequeue(small);
    }
#endif
    if (gpu && !gpu->allocate(owned.expert, budgets[helper_index], g_replay != nullptr)) {
        std::fprintf(stderr, "r3_moe_worker: failed to prepare expert arena/pool for %zu selected experts\n",
                     owned.expert.size());
        return 1;
    }
    std::string lane_list;                       /* "4,8,16,24", for the log */
    for (uint32_t c = 0; c < lane_classes.count; ++c)
        lane_list += (c ? "," : "") + std::to_string(lane_classes.rows[c]);
    if (!settings.small_lanes.empty())
        std::fprintf(stderr, "r3_moe_worker: R3_MOE_WORKER_SMALL_LANES on - small lanes %s\n", lane_list.c_str());
    long rss_pages = 0;
    if (FILE* sf = std::fopen("/proc/self/statm", "r")) {
        long total_pages = 0;
        if (std::fscanf(sf, "%ld %ld", &total_pages, &rss_pages) != 2) rss_pages = 0;
        std::fclose(sf);
    }
    const double rss_mib = rss_pages > 0 ? (double)rss_pages * (double)sysconf(_SC_PAGESIZE) / (1024.0 * 1024.0) : -1.0;
    std::fprintf(stderr, "r3_moe_worker: selected %zu expert candidates, %.3f GiB; host RSS %.1f MiB\n",
                 owned.expert.size(), (double)owned.bytes / (1024.0 * 1024.0 * 1024.0), rss_mib);

    // Compare uses the actual manifest when provided; anonymous offline captures
    // retain a local shape identity because they have no serving manifest.
    const uint64_t compare_manifest = v26::segment_identity(settings.handoff.shm,
                                                           settings.measuring);
    if (compare && !sweep_replays.empty()) {
        int rc = 0;
        for (size_t c = 0; c < sweep_replays.size(); ++c) {
            g_replay = &sweep_replays[c];
            std::printf("SWEEP run %zu capture %zu layer %u segment [%s]\n", c, c, g_replay->hd.layer,
                        settings.handoff.shm.c_str());
            std::fflush(stdout);
            rc |= compare_mode(model, *gpu, owned, g_replay->hd.layer, g_replay->hd.rows, lane_classes,
                               lane_large_rows, false, compare_manifest);
            if (!gpu->release_compare_lanes()) {
                std::fprintf(stderr, "r3_moe_worker: --compare release lanes failed\n");
                return 1;
            }
            std::fflush(stdout);
        }
        return rc;
    }
    if (compare) {
        if (compare_one_layer)
            return compare_mode(model, *gpu, owned, compare_layer, compare_rows, lane_classes,
                                lane_large_rows, synthetic_protect, compare_manifest);
        int rc = 0;
        for (uint32_t layer : {0u, 20u, 34u, 47u}) {
            if (layer >= model.layers) {
                std::fprintf(stderr, "r3_moe_worker: --compare layer %u unavailable (layers=%u)\n",
                             layer, model.layers);
                rc = 1;
                continue;
            }
            std::printf("layer %u\n", layer);
            rc |= compare_mode(model, *gpu, owned, layer, compare_rows, lane_classes,
                               lane_large_rows, synthetic_protect, compare_manifest);
        }
        return rc;
    }

    r3::moe_shm::LayoutShape shape{};
    Layout lay{};
    if (!segment_shape(model, helper_count, engine_ranks, &shape, &lay)) return 1;
    /* The mailbox segment: helper 0 creates it, the others attach (up to 30 minutes while the first loads). Owned by
     * `seg` from here on; every return below releases it, and only helper 0 unlinks the name. */
    before_first_wait();
    const uint64_t manifest_digest = v26::segment_identity(settings.handoff.shm,
                                                           settings.measuring);
    if (!manifest_digest) {
        std::fprintf(stderr, "r3_moe_worker: invalid shared-memory segment name for v26\n");
        return 2;
    }
    Segment seg;
    if (!seg.open(shm_name(), lay.bytes, helper_index == 0, kStartupWaitSeconds)) return 1;
    void* const map = seg.host();
    Header* const h = seg.header();
    const char* const name = seg.name();
    /* A runner that ends without being asked to takes the engine down with it. A process is also watched by its pid, a runner
     * inside the engine is not. Only after the header is known to be this start's. */
    struct FaultOnEnd {
        Header* header = nullptr;
        uint32_t helper = 0;
        ~FaultOnEnd() { if (header && !stopping()) raise_fault(header, fault_by_helper(helper)); }
    } fault_on_end;
    if (helper_index == 0) {
        /* init aliases every helper's slot for a rank to helper 0's activation staging for it (one staging a step). */
        if (v26::init(map, lay.bytes, shape, model.layers, {helper_count, engine_ranks}, manifest_digest, true) != Refusal::None) return 1;
        h->small_class_count = lane_classes.count;
        for (uint32_t c = 0; c < lane_classes.count; ++c) h->small_class_rows[c] = lane_classes.rows[c];
        v26::publish(h);  /* release the fully configured header last */
        (void)futex_wake(&h->published_helpers);
    } else {
        /* Woken by helper 0's publication; the one-second bound keeps a signal-driven stop prompt. */
        for (int i = 0; i < kStartupWaitSeconds && !stopping(); ++i) {
            const uint32_t seen = load(&h->published_helpers);
            if (seen == helper_count) break;
            struct timespec ts{1, 0};
            (void)::syscall(SYS_futex, &h->published_helpers, FUTEX_WAIT, seen, &ts, nullptr, 0);
        }
        bool same_lanes = load(&h->published_helpers) == helper_count && v26::valid(h, lay.bytes, shape, model.layers, {helper_count, engine_ranks}, manifest_digest) == Refusal::None && h->rank_count == engine_ranks &&
                          h->small_class_count == lane_classes.count;
        for (uint32_t c = 0; same_lanes && c < lane_classes.count; ++c)
            same_lanes = h->small_class_rows[c] == lane_classes.rows[c];
        if (!same_lanes) {
            std::fprintf(stderr, "r3_moe_worker: segment %s is not helper 0's %u-helper segment (small lanes %u, ours %s)\n",
                         name, helper_count, (unsigned)h->small_class_count, lane_list.c_str());
            return 1;
        }
    }
    /* The engine watches this process from here on (Header::helper_pid): if it dies before it can set helper_fault,
     * the engine sets it. */
    if (!publish_owned(map, owned, helper_index)) {
        raise_fault(h, fault_by_helper(helper_index));
        return 1;
    }
    /* The pid publication is the engine registration barrier: publish ownership first. */
    h->helper_start[helper_index] = process_start_ticks((int)::getpid());
    __atomic_store_n(&h->helper_pid[helper_index], (int32_t)::getpid(), __ATOMIC_RELEASE);
    fault_on_end.header = h;
    fault_on_end.helper = helper_index;
    notify(h);
    if (!cpu && !seg.register_gpu()) return 1;
    void* const dev_map = seg.device();

    std::fprintf(stderr, "r3_moe_worker: waiting for engine runtime expert maps\n");
    context.attached.store(true, std::memory_order_release);
    /* The first map waits as long as the engine takes to start. After that the engine declares its
     * layers back to back, so a layer whose map has not come within 10 s is one this engine never
     * declares (the MTP layer in a run without speculation, e.g. KL mode): drop its ownership. */
    bool any_map = false;
    /* Startup-only stage timing of this bootstrap (worker_bootstrap_timing.h), logged once below. */
    r3::bootstrap_timing::Timer boot_timer(model.layers);
    if (gpu) gpu->set_bootstrap_timer(&boot_timer);
    for (uint32_t layer = 0; layer < model.layers; ++layer) {
        // The engine numbers the original sublayers, including dense gaps.
        // Check the model, not our ownership. Every helper must consume a
        // published map even when this helper owns none of its experts.
        if (!model.has_expert_data(layer)) continue;
        const uint64_t map_wait_start = r3::bootstrap_timing::now_ns();
        /* One-second sleeps: a stop signal may land on another thread (HIP's), so EINTR alone cannot be relied on. */
        for (uint32_t waited = 0; !load(&h->layer_map_ready[layer]);) {
            if (stopping()) return 1;
            if (any_map && waited++ == 10) break;
            struct timespec ts{1, 0};
            (void)::syscall(SYS_futex, &h->layer_map_ready[layer], FUTEX_WAIT, 0, &ts, nullptr, 0);
        }
        boot_timer.record_at(layer, r3::bootstrap_timing::Stage::MapWait, 0,
                             r3::bootstrap_timing::now_ns() - map_wait_start);
        if (!load(&h->layer_map_ready[layer]))
            std::fprintf(stderr, "r3_moe_worker: layer %u has no runtime map (not declared by the engine); not owned\n",
                         layer);
        else any_map = true;
        if (gpu && load(&h->layer_map_ready[layer]) &&
            !gpu->adopt_expert_form(h->expert_form, h->expert_forms)) {
            raise_fault(h, fault_by_helper(helper_index));
            return 1;
        }
        /* RSC63: this layer's experts and, when its map is in, the next expert layer's are read while this one uploads. */
        if (gpu && load(&h->layer_map_ready[layer])) {
            /* Only what the runtime map keeps: the engine's map drops some statically owned experts. */
            auto read = [&](uint32_t l) {
                std::vector<std::pair<uint32_t, uint32_t>> kept;
                for (auto [ol, oe] : owned.expert)
                    if (ol == l && layer_slot(map, ol, oe) >= 0) kept.emplace_back(ol, oe);
                gpu->read_ahead(l, kept);
            };
            read(layer);
            uint32_t next = layer + 1;
            while (next < model.layers && !model.has_expert_data(next)) ++next;
            if (next < model.layers && load(&h->layer_map_ready[next])) read(next);
        }
        const char* layer_error = nullptr;
        if (!r3::epoch::bootstrap_runtime_layer(
                map, owned, helper_index, layer,
                [&](uint32_t l, const int32_t* slots) {
                    return !gpu || gpu->load_layer(l, owned.expert, slots);
                }, &layer_error)) {
            std::fprintf(stderr, "r3_moe_worker: layer %u bootstrap: %s\n",
                         layer, layer_error ? layer_error : "unknown error");
            raise_fault(h, fault_by_helper(helper_index));
            return 1;
        }
    }
    if (gpu) {
        gpu->set_bootstrap_timer(nullptr);
        gpu->end_read_ahead();
    }
    Owned runtime_owned;
    std::set<uint32_t> dropped_layers;
    for (auto [l, e] : owned.expert) {
        if (!load(&h->layer_map_ready[l]) || layer_slot(map, l, e) < 0) {
            dropped_layers.insert(l);
            continue;
        }
        runtime_owned.expert.emplace_back(l, e);
        const int64_t eb = laid_out_bytes(model, gpu.get(), l, e);
        if (eb > 0) runtime_owned.bytes += (uint64_t)eb;
    }
    if (!dropped_layers.empty()) {
        std::string layers;
        for (const uint32_t layer : dropped_layers)
            layers += (layers.empty() ? "" : ",") + std::to_string(layer);
        std::fprintf(stderr,
                     "r3_moe_worker: warning: helper %u planned %zu experts, holds %zu; excluded layers %s\n",
                     helper_index, owned.expert.size(), runtime_owned.expert.size(), layers.c_str());
    }
    owned = std::move(runtime_owned);
    /* The final owner removal is above. Each helper release-publishes that
     * it can no longer mutate generation 0. Helper 0 is the sole control
     * writer until EpochCycle starts; seal once under the same seqlock. */
    const uint64_t seal_start = r3::bootstrap_timing::now_ns();
    if (!r3::epoch::mark_bootstrap_filtered(map, helper_index)) {
        raise_fault(h, fault_by_helper(helper_index));
        return 1;
    }
    if (helper_index == 0) {
        timespec deadline{};
        if (clock_gettime(CLOCK_MONOTONIC, &deadline) != 0) {
            raise_fault(h, fault_by_helper(helper_index));
            return 1;
        }
        deadline.tv_sec += kStartupWaitSeconds; // same shared deadline as segment attach
        const uint32_t expected=(1u << helper_count) - 1u;
        const WaitResult ready=wait_for(h, &deadline, [&] {
            return __atomic_load_n(&h->bootstrap_filtered_helpers, __ATOMIC_ACQUIRE) == expected;
        });
        r3::epoch::SharedTransport transport(map);
        const bool stopped = stopping();
        const bool sealed = ready == WaitResult::Ready && !stopped && transport.seal_bootstrap();
        if (!sealed) {
            std::fprintf(stderr, "r3_moe_worker: bootstrap owner seal refused (wait=%u, stopping=%u, filtered=0x%x, expected=0x%x, helper_fault=%u)\n",
                         uint32_t(ready), uint32_t(stopped),
                         load(&h->bootstrap_filtered_helpers), expected, load(&h->helper_fault));
            raise_fault(h, fault_by_helper(helper_index));
            return 1;
        }
    }
    boot_timer.record_seal(r3::bootstrap_timing::now_ns() - seal_start);
    std::fprintf(stderr, "%s\n", boot_timer.line(helper_index).c_str());
    uint32_t prequeued = 0, wanted = 0;
    const char* reason = cpu ? "cpu" : !cfg.prequeue_auto ? "disabled" : "unavailable";
    const auto lanes_served = served_lanes(helper_count, helper_index, engine_ranks, lane_classes.count);
#if R3MOE_NATIVE_PREQUEUE
    // A claimed Ctx table has no host rebinding: a committed placement epoch retargets each claim (Runner::retarget_bank,
    // called by the migration participant at the commit, lanes parked and drained). Only an IQ8R, IQR or W4NL64 configuration may use
    // it, with epoch cycling but not yet the placement policy or forced moves (RHP11): runtime/prequeue = auto takes the
    // prequeue where the helper qualifies and the stock path otherwise; off never takes it. Only small lanes are
    // pre-queued, so several helpers and the large-lane combine do not enter into it.
    if (gpu && cfg.prequeue_auto && !prequeue_format) {
        reason = "format";
        std::fprintf(stderr, "r3_moe_worker: native prequeue not used (expert format %u has no prequeue); stock path\n",
                     uint32_t(gpu->weight_format()));
    }
    if (gpu && !cfg.prequeue_auto) std::fprintf(stderr, "r3_moe_worker: native prequeue off (runtime/prequeue)\n");
    if (prequeue_format && cfg.prequeue_auto) {
        if (!prequeue_qualifies) {
            reason = cfg.policy.enabled ? "placement" : cfg.force_enabled ? "forced-moves" : "shared-lanes";
            std::fprintf(stderr, "r3_moe_worker: native prequeue not used (needs no placement policy or forced moves, and dedicated small lanes)\n");
        } else {
            switch (gpu->prepare_prequeue(map, lanes_served, prequeued, wanted)) {
            case r3::native_prequeue::Prepared::On:
                reason = "ready";
                std::fprintf(stderr, "r3_moe_worker: native prequeue on\n");
                break;
            case r3::native_prequeue::Prepared::NotUsed:
                reason = "refused";
                std::fprintf(stderr, "r3_moe_worker: native prequeue not used (the preparation was refused, see above); stock path\n");
                break;
            case r3::native_prequeue::Prepared::Fault:
                std::fprintf(stderr, "r3_moe_worker: native prequeue failed after a weight table claim\n");
                raise_fault(h, fault_by_helper(helper_index));
                return 1;
            }
        }
    }
#endif
    std::fprintf(stderr, "r3_moe_worker: state prequeue=%s lanes=%u wanted=%u reason=%s experts=%zu bytes=%llu helper=%u\n",
                 prequeued ? "on" : "off", prequeued, wanted, reason, owned.expert.size(), (unsigned long long)owned.bytes, helper_index);
    std::fprintf(stderr, "r3_moe_worker: R3_MOE_WORKER_POWER_SAVE %s\n", cfg.power_save ? "on" : "off");
    if (gpu) (void)posix_fadvise(model.fd, 0, 0, POSIX_FADV_DONTNEED);
    std::fprintf(stderr, "r3_moe_worker: runtime map owns %zu experts, %.3f GiB\n",
                 owned.expert.size(), (double)owned.bytes / (1024.0 * 1024.0 * 1024.0));

    std::fprintf(stderr,
                 "r3_moe_worker: ready shm=%s layers=%u bytes=%llu (%s, small lane rows <= %s, large <= %u)\n",
                 name, model.layers, (unsigned long long)lay.bytes,
                 cpu ? "host fp32 reference" : gpu->arch().c_str(), lane_list.c_str(), lane_large_rows);

    uint64_t stat_req = 0, stat_rows = 0, stat_routes = 0;
    double stat_us = 0.0;
    if (cpu) {
        uint32_t seq = 1;
        while (!stopping()) {
            Request* q = request(map, seq);
            while (!stopping() && load(&q->sequence) != seq) {
                const uint32_t seen = load(&h->publish_sequence);
                if (load(&q->sequence) != seq) (void)futex_wait(&h->publish_sequence, seen);
            }
            if (stopping()) break;
            const auto t0 = std::chrono::steady_clock::now();
            q->status = compute_host(model, map, q);
            stat_us += std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
            ++stat_req; stat_rows += q->rows; stat_routes += q->route_count;
            store(&q->completion_sequence, seq);
            (void)futex_wake(&q->completion_sequence);
            if (++seq == 0) break;
        }
    } else {
        /* R3_MOE_WORKER_COMBINE=1 (default off), two to kCombineMaskBits helpers: helper 0 adds every helper's rows for the
         * engine's large lane on its large-lane thread after its stream sync (worker_combine.h); each other helper wakes it
         * after its own sync.
         * The engine asks only once combine.enabled is set. */
        Combine combine;
        if (cfg.combine && helper_count >= 2 && helper_count <= kCombineMaskBits) {
            if (!combine_cpu_supported()) {
                std::fprintf(stderr, "r3_moe_worker: R3_MOE_WORKER_COMBINE needs a CPU with AVX2 and F16C\n");
                return 1;
            }
            combine.on = true;
            gpu->set_chunk_helper(helper_index);   /* every helper publishes its large-lane rows chunk by chunk (RAD42) */
            if (helper_index == 0) {
                const uint32_t threads = std::min(cfg.combine_threads, std::max(1u, std::thread::hardware_concurrency()));
                combine.pool = std::make_unique<CombinePool>(threads);
                combine.mask.resize(h->max_rows);
                for (uint32_t r = 0; r < engine_ranks; ++r) {   /* one combine a consumer rank (RAD49) */
                    h->combine[r].min_rows = cfg.combine_min_rows;
                    store(&h->combine[r].enabled, 1u);
                }
                std::fprintf(stderr, "r3_moe_worker: R3_MOE_WORKER_COMBINE on - %u CPU thread(s), large-lane steps of %u+ rows\n",
                             threads, cfg.combine_min_rows);
            }
        }
        r3::policy::LaneServiceSource lane_service_signal(h->slot_count); // process-private sampled service data for this helper
        /* RSC57: no code load while lanes wait (rad0137; absent without the patch). In the runner library this file's kernels are
         * not in the core's file, so it says where it is. */
        static const char kHere = 0;
        if (int ord = 0; rad_code_preload && hipGetDevice(&ord) == hipSuccess) (void)rad_code_preload(ord, &kHere);
        /* RSC57: the warm steps and the code load are done and the lane queues now sit empty until the first burst, which may
         * not start them. Reload each before any lane thread runs. This is also the first timing of the net's bound. */
        for (uint32_t lane = 0; lane < h->counts.lanes; ++lane)
            if (lanes_served[lane]) gpu->reload_lane(lane, "start");
        if (gpu->reloads())
            std::fprintf(stderr, "r3_moe_worker: %llu lane queues reloaded at start, slowest %llu us\n",
                         (unsigned long long)gpu->reloads(), (unsigned long long)gpu->slowest_reload_us());
        Lanes lanes(h, map, dev_map, *gpu, lane_classes, cfg, lanes_served, combine);
        if (!lanes.start()) return 1;
        struct EpochClock final : r3::epoch::Clock {
            uint64_t now_ns() const override {
                timespec now{};
                (void)clock_gettime(CLOCK_MONOTONIC, &now);
                return uint64_t(now.tv_sec) * 1'000'000'000ULL + uint64_t(now.tv_nsec);
            }
        } epoch_clock;
        // Every helper owns its physical slot participant; proposals still
        // enter exclusively through the existing placement Controller.
        PlacementControl bootstrap_control{};
        if (!placement_snapshot(map,&bootstrap_control) ||
            bootstrap_control.state != uint32_t(PlacementState::ACTIVE) ||
            !gpu->move_ledger()) return 1;
        r3::worker_moves::Participant migration(
            *gpu->move_ledger(), *gpu, helper_index, model.layers, model.experts,
            gpu->expert_stride());
        if (!migration.initialize(map,bootstrap_control.active_slot,gpu->initial_locals())) {
            std::fprintf(stderr,"r3_moe_worker: failed to verify bootstrap resident slots\n");
            return 1;
        }
        // A zero diagnostic period disables only synthetic same-map cycles;
        // the participant must still service actual proposals and reopen ACKs.
        r3::epoch::EpochCycle epoch_cycle(
            map, helper_index, epoch_clock, std::chrono::seconds{cfg.epoch_cycle_s},
            {}, &migration);
        if (cfg.policy.enabled)
            epoch_cycle.set_lane_service_probe([&](uint64_t* service_ns,uint64_t* rows) {
                if (!service_ns || !rows) return false;
                r3::policy::ServiceSnapshot snapshot{};
                if (!lane_service_signal.snapshot(&snapshot)) return false;
                *service_ns=snapshot.lane[1].time_ns;
                *rows=snapshot.lane[1].rows;
                return true;
            });
        std::unique_ptr<r3::forced::Driver> forced;
        if (helper_index==0 && cfg.force_enabled) {
            if (cfg.force_schedule.count()>UINT32_MAX-bootstrap_control.active_epoch) {
                std::fprintf(stderr,"r3_moe_worker: forced schedule exhausts v23 epoch space\n");
                raise_fault(h, fault_by_helper(helper_index)); lanes.stop_and_join(); return 1;
            }
            const r3::forced::Source source=[&](uint32_t l,uint32_t e) {
                return model.weight(l,e,0) && model.weight(l,e,1) &&
                       gpu->preferred_local(l*model.experts+e)>=0;
            };
            forced=std::make_unique<r3::forced::Driver>(
                cfg.force_schedule,std::vector<uint64_t>(budgets,budgets+helper_count),
                gpu->expert_stride(),source);
            epoch_cycle.set_forced_proposal([&](void* shared,r3::epoch::Controller& c) {
                return forced->submit(shared,c,epoch_clock.now_ns());
            });
        }
        // The planner's baseline/predicted saving is always the LAST helper's
        // heat share (worker_heat.h), not the helper 0 coordinator's work.
        // This same continuous tail source feeds calibration quiet-window noise
        // and every post-move effect verdict.
        r3::policy::SharedTailServiceSource tail_service_signal(
            map,helper_count-1,cfg.policy.controls.max_heat_age_ns,
            [&] {return epoch_clock.now_ns();},helper_count);
        std::unique_ptr<r3::policy::Driver> policy_driver;
        if (helper_index==0 && cfg.policy.enabled) {
            const char* histogram_prefix=settings.handoff.histogram.c_str();
            /* Behind TP (RAD49) every rank counts every route of a handed-off pass (the routes are replicated), so rank 0's
             * histogram covers the layers rank 1 consumes too (tp_exactly_once_test), and a move is a full-width expert like
             * the ones the helpers store. Coverage is of the passes the remote row gate admits: the histogram is counted by
             * the publish op, which runs only on those. */
            if (!histogram_prefix || !*histogram_prefix || !gpu || !gpu->expert_stride()) {
                std::fprintf(stderr,
                    "r3_moe_worker: R3_MOE_POLICY_ENABLE needs an exact expert stride and R3_MOE_WORKER_HISTOGRAM prefix\n");
                raise_fault(h, fault_by_helper(helper_index)); lanes.stop_and_join(); return 2;
            }
            for(uint32_t layer:cfg.policy.protected_layers)
                if(layer>=model.layers) {
                    std::fprintf(stderr,
                        "r3_moe_worker: R3_MOE_POLICY_PROTECTED_LAYERS contains out-of-model layer %u\n",
                        layer);
                    raise_fault(h, fault_by_helper(helper_index)); lanes.stop_and_join(); return 2;
                }
            std::vector<uint8_t> protected_experts(
                size_t(model.layers)*model.experts,0);
            for(uint32_t l=0;l<model.layers;++l)
                for(uint32_t e=0;e<model.experts;++e)
                    if(std::binary_search(cfg.policy.protected_layers.begin(),
                                          cfg.policy.protected_layers.end(),l) ||
                       !model.weight(l,e,0)||!model.weight(l,e,1))
                        protected_experts[size_t(l)*model.experts+e]=1;
            auto source=std::make_unique<r3::policy::HistogramFileSource>(
                std::string(histogram_prefix)+".rank0",model.layers,model.experts);
            policy_driver=std::make_unique<r3::policy::Driver>(
                cfg.policy,std::move(source),
                std::vector<uint64_t>(budgets,budgets+helper_count),
                gpu->expert_stride(),std::move(protected_experts),epoch_clock,
                &tail_service_signal,
                // A calibrating policy reports under the launch's own identity; the lab profile is no longer required.
                (settings.lab_profile || cfg.policy.calibrating) ?
                    std::optional<r3::policy::CalibrationIdentity>{
                        r3::policy::CalibrationIdentity{settings.plan_cache_key,settings.layout,settings.objective}} :
                    std::nullopt);
            if(!policy_driver->start()) {
                std::fprintf(stderr,"r3_moe_worker: policy worker cannot start (invalid settings, source or budgets)\n");
                raise_fault(h, fault_by_helper(helper_index)); lanes.stop_and_join(); return 2;
            }
            epoch_cycle.set_forced_proposal([&](void* shared,r3::epoch::Controller& controller) {
                return policy_driver->submit(shared,controller,epoch_clock.now_ns());
            });
        }
        for (uint32_t v; (v = context.stop_word.load(std::memory_order_acquire)) == 0;) {
            // All enabled helpers publish their own lane totals at the existing
            // CPU epoch tick (~2 ms). No collector thread or extra GPU query.
            if(cfg.policy.enabled) {
                r3::policy::ServiceSnapshot sampled{};
                if(lane_service_signal.snapshot(&sampled))
                    r3::policy::SharedTailServiceSource::publish(
                        r3::moe_shm::published_service(map,helper_index),
                        sampled,epoch_clock.now_ns());
            }
            if (!epoch_cycle.tick()) {
                PlacementControl failed{};
                (void)placement_snapshot(map,&failed);
                const uint32_t code=failed.fault_code ? failed.fault_code :
                    (failed.journal_index < 2 ?
                        placement_journal(map)->entry[failed.journal_index].fault : 0u);
                std::fprintf(stderr,
                    "r3_moe_worker: epoch participant %u exiting phase=%u transaction=%llu fault=%u\n",
                    helper_index,failed.state,(unsigned long long)failed.transaction_id,code);
                /* The cause stays "engine" (RUM31): either side may have failed the placement transaction. */
                raise_fault(h); request_stop(); break;
            }
            if (forced && epoch_cycle.proposal_controller())
                forced->observe(*epoch_cycle.proposal_controller(),epoch_clock.now_ns());
            if (policy_driver && epoch_cycle.proposal_controller())
                policy_driver->observe(*epoch_cycle.proposal_controller(),map,epoch_clock.now_ns());
            if (policy_driver)
                policy_driver->heartbeat(epoch_clock.now_ns());
            if (context.report_requested.exchange(0)) {
                if (forced) forced->report(map,gpu->move_ledger()->charged(),gpu->move_bytes_staged(),helper_index);
                else if (policy_driver)
                    policy_driver->report(map,helper_index,epoch_clock.now_ns());
                else std::fprintf(stderr,
                    "placement helper=%u ledger_charged=%llu local_bytes_staged=%llu\n",helper_index,
                    (unsigned long long)gpu->move_ledger()->charged(),
                    (unsigned long long)gpu->move_bytes_staged());
            }
            const timespec quantum{0, 2'000'000};
            (void)::syscall(SYS_futex, reinterpret_cast<uint32_t*>(&context.stop_word), FUTEX_WAIT_PRIVATE, v,
                            epoch_cycle.enabled() ? &quantum : nullptr, nullptr, 0);
        }
        /* The lane subsystem can request a stop on an enqueue, collect or
         * sync failure without printing an error. Report phase/transaction
         * and fault code BEFORE stop_and_join raises helper_fault and the
         * engine's helper-wait GPU kernels fail closed. This also makes an
         * externally requested clean stop distinguishable (both codes 0). */
        PlacementControl stopping_phase{};
        if (placement_snapshot(map,&stopping_phase)) {
            const auto& record=placement_journal(map)->entry[
                stopping_phase.journal_index < 2 ? stopping_phase.journal_index : 0];
            std::fprintf(stderr,
                "r3_moe_worker: helper %u stopping phase=%u transaction=%llu placement_fault=%u journal_fault=%u cause=%s\n",
                helper_index,stopping_phase.state,
                (unsigned long long)stopping_phase.transaction_id,
                stopping_phase.fault_code,record.fault,stop_cause_text(context.stop_cause.load(std::memory_order_acquire)).c_str());
        }
        if (policy_driver) {
            policy_driver->stop();
            if (epoch_cycle.proposal_controller())
                policy_driver->observe(*epoch_cycle.proposal_controller(),map,epoch_clock.now_ns());
            policy_driver->report(map,helper_index,epoch_clock.now_ns());
        }
        lanes.stop_and_join();
        if (forced) {
            if (epoch_cycle.proposal_controller())
                forced->observe(*epoch_cycle.proposal_controller(),epoch_clock.now_ns());
            forced->report(map,gpu->move_ledger()->charged(),gpu->move_bytes_staged(),helper_index);
        }
        if (!forced && !policy_driver) std::fprintf(stderr,
            "placement helper=%u ledger_charged=%llu local_bytes_staged=%llu\n", helper_index,
            (unsigned long long)gpu->move_ledger()->charged(),
            (unsigned long long)gpu->move_bytes_staged());
        if (epoch_cycle.enabled() && helper_index == 0)
            std::fprintf(stderr, "r3_moe_worker: placement epoch cycles completed %llu (every %u s of burst)\n",
                         (unsigned long long)epoch_cycle.completed(), cfg.epoch_cycle_s);
        if (combine.pool) {
            for (uint32_t r = 0; r < engine_ranks; ++r) store(&h->combine[r].enabled, 0u);
            combine.pool.reset();
            std::fprintf(stderr, "r3_moe_worker: combine steps %llu, CPU %.1f ms (%.1f us a step)\n",
                         (unsigned long long)combine.stats.steps, combine.stats.combine_us / 1000.0,
                         combine.stats.steps ? combine.stats.combine_us / (double)combine.stats.steps : 0.0);
        }
        lanes.report(&stat_req, &stat_rows, &stat_routes, &stat_us);
    }

    std::fprintf(stderr, "r3_moe_worker: served %llu requests, %llu rows, %llu routes, compute %.1f ms (%.1f us a request)\n",
                 (unsigned long long)stat_req, (unsigned long long)stat_rows, (unsigned long long)stat_routes,
                 stat_us / 1000.0, stat_req ? stat_us / (double)stat_req : 0.0);
    return 0;   /* seg releases the segment */
}

#ifndef BC_EXPERT_RUNNERS_LIBRARY
static std::atomic<r3_serving::RunnerContext*> g_signal_runner{nullptr};

/* The helper process: one runner, its settings from the owner and its stop from signals. */
int main(int argc, char** argv) {
    // The owner hands the helper its typed settings on one inherited sealed descriptor; the role stays on the command line
    // so a descriptor meant for another helper is refused before any HIP call, plugin load or model access.
    if (argc < 5 || std::strcmp(argv[1], "--settings-fd") != 0 || std::strcmp(argv[3], "--role") != 0) {
        std::fprintf(stderr, "usage: r3_moe_worker --settings-fd FD --role helperN\n");
        return 2;
    }
    const int first_arg = 5;
    static std::optional<r3_serving::RunnerContext> context;   // static: a signal may still arrive while the process exits
    {
        char* end = nullptr;
        const long fd = std::strtol(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0' || fd < 3 || fd > INT_MAX) {
            std::fprintf(stderr, "r3_moe_worker: --settings-fd needs a descriptor greater than 2\n");
            return 2;
        }
        auto loaded = bc::serving::read_helper_settings(static_cast<int>(fd));
        if (!loaded) {
            std::fputs(bc::serving::v2::render_human("r3_moe_worker", loaded.error()).c_str(), stderr);
            return bc::serving::v2::exit_code_of(loaded.error());   // No HIP call, plugin loading or model access has happened.
        }
        if (loaded.value().role != argv[4]) {
            std::fputs(bc::serving::v2::render_human(
                           "r3_moe_worker",
                           bc::serving::v2::make_error(bc::serving::v2::ConfigErrorCode::ownership_mismatch,
                                                       "helper_settings.role",
                                                       "the settings are for " + loaded.value().role +
                                                           ", this process was started as " + argv[4])).c_str(),
                       stderr);
            return 2;
        }
        context.emplace(std::move(loaded.value()));
    }
    r3_serving::RunnerBinding bound(*context);
    const auto& settings = context->settings;
    // Diagnostic subcommands follow the strict manifest/role prefix. The
    // ordinary serving invocation obtains its model exclusively from values.
    std::vector<char*> args{argv[0]};
    if (argc == first_arg) args.push_back(const_cast<char*>(settings.model.c_str()));
    else for (int i = first_arg; i < argc; ++i) args.push_back(argv[i]);
    argc = (int)args.size();
    argv = args.data();
    /* EVERY LANE STREAM ON ITS OWN HARDWARE QUEUE. A small lane pre-queues "wait for the next request" packets;
     * a stream sharing a hardware queue with one sits behind that wait until a small request arrives. With
     * every step large (KL mode's 64-token steps over an 8-row small lane) none ever does, and the large lane's
     * work never runs. HIP maps streams onto GPU_MAX_HW_QUEUES queues (4 by default) and the helper opens one
     * stream for each lane it serves (served_lanes: its rank slot's enabled classes and large lane) plus its own,
     * so the count is derived before HIP initialises, with two spare; an explicit setting wins. No more: every
     * extra queue is one more the gfx11 MES schedules, and past its hardware slots it oversubscribes and keeps
     * MES busy (~95 W) with nothing to run (RAD20). With power save off (R3_MOE_WORKER_POWER_SAVE=0), every protocol
     * lane gets one (lanes_open): the extra queues keep MES and the command processor awake, which dispatches ~0.3%
     * faster in decode at ~95 W per GPU at idle. The environment is only peeked here; it is validated below. */
    {
        uint32_t lanes = 0;
        for (bool s : lanes_open(settings.helper.power_save,
                                 settings.helper.count,
                                 settings.helper.index, settings.helper.engine_ranks, helper_small_classes().count))
            lanes += s;
        (void)::setenv("GPU_MAX_HW_QUEUES", std::to_string(lanes + 3).c_str(), 0);
    }
    /* Armed before the runner's first wait (segment attach, the engine's maps): a stop signal must end every one of them. No
     * SA_RESTART (std::signal sets it): futex waits return EINTR and their loops see the stop word. Until then a signal ends
     * the process, which holds nothing shared yet. */
    g_signal_runner.store(&*context, std::memory_order_release);
    return run_runner(argc, argv, [] {
        struct sigaction sa{};
        sa.sa_handler = [](int sig) { request_stop_signal(*g_signal_runner.load(std::memory_order_acquire), sig); };
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;
        sigaction(SIGINT, &sa, nullptr); sigaction(SIGTERM, &sa, nullptr);
        sa.sa_handler = [](int) { g_signal_runner.load(std::memory_order_acquire)->report_requested.store(1); };
        sigaction(SIGUSR1, &sa, nullptr);
    });
}
#endif  // BC_EXPERT_RUNNERS_LIBRARY

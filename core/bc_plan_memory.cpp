/* bc_plan_memory.cpp -- see bc_plan_memory.h (BigCherry managed patch rad0011, RSC03, RSC08 A3). */
#include "bc_plan_memory.h"

#include "bc_plan_check.h"
#include "admission.h"
#include "bc_serving_engine.h"
#include "serving_codec.h"

#include "device/device.h"
#include "mem/kv.h"
#include "mem/prefix.h"
#include "mem/vram_budget.h"
#include "place/planner.h"
#include "rad_core.h"
#include "runtime/tierexec.h"
#include "sched/geometry.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <string>

namespace {
namespace v2 = bc::serving::v2;
std::string g_error;
v2::EnginePlan g_plan;
bool g_noted = false;
nlohmann::json g_rank_gpu = nlohmann::json::array();
bool g_rank_noted = false;
std::vector<rad::VramFacts> g_rank_facts;
std::vector<int64_t> g_rank_expert_unit_bytes;
std::vector<int64_t> g_rank_expert_bytes, g_rank_expert_all_bytes;   // NCK27: each rank's experts, and holding all
std::vector<int64_t> g_zero_pool_need;   // NCK27: statics + all experts of each rank, when the split must prove them held
int64_t g_rank_helper_cap = -1;
std::string g_proposed_split, g_shortage;
int64_t g_missing_slots = 0;
int64_t g_rank_cache_tokens = 0;
int64_t g_rank_stage = 0;
int64_t g_rank_drift = 0;
std::string g_rank_ngram_placement;
int64_t g_rank_context = 0;
long long g_taken_kb = 0;   /* MemAvailable fallen since this process's first line, at the end of the VRAM split (before any pool) */

v2::PlanHostConsumer consumer(const char* name, int64_t bytes, const char* from, const char* remedy) {
    return {name, bytes, v2::Residence::kPinned, from, remedy};
}
/* RSC26: what a host KV tier would hold, from plan()'s own per-rank probes and the arithmetic configure_kv() uses later:
 * the prefix cache's entry (its configure() only reads the plans) and TierExec::slot_layout. The pool's token count is the
 * least any rank pages in the resolved KV pool. A model no tier can serve (no paged group indexed, or an entry that
 * cannot be demoted) reads 0 slot bytes; so do the other two numbers when there is nothing to count. */
v2::PlanHostKvTier host_kv_tier(const rad::Config& cfg, const std::vector<std::unique_ptr<rad::KVManager>>& probes,
                                int64_t checkpoint_interval) {
    v2::PlanHostKvTier t;
    t.slot_bytes = 0;
    t.block_tokens = 0;
    t.pool_tokens = 0;
    t.from = "engine plan (rad0011: PrefixCache::configure, TierExec::slot_layout, KVManager::paged_tokens)";
    if (probes.empty()) return t;
    int64_t pool = -1;
    std::vector<const rad::KVManager*> ranks;
    for (const auto& kv : probes) {
        ranks.push_back(kv.get());
        const int64_t tokens = kv->paged_tokens(cfg.vram_kv_mib * (int64_t(1) << 20));
        if (tokens != rad::KVManager::kUnboundedTokens && (pool < 0 || tokens < pool)) pool = tokens;
    }
    t.pool_tokens = std::max<int64_t>(pool, 0);
    rad::PrefixCache cache;
    if (cache.configure(cfg, probes.front().get(), checkpoint_interval) != RAD_OK) return t;
    if (!cache.enabled() || !cache.demotable() || cache.entry_groups().empty()) return t;
    rad::TierExec::SlotLayout layout;
    if (rad::TierExec::slot_layout(ranks, cache.entry_groups(), &layout) != RAD_OK || layout.entry_bytes <= 0) return t;
    t.slot_bytes = layout.slot_bytes;
    t.block_tokens = cache.block_size();
    return t;
}
}  // namespace

int bc_plan_memory_take_flag(int* argc, char*** argv) { return bc_plan::take_flags(argc, argv); }

void bc_plan_memory_note(rad::Config& cfg, const std::vector<rad::VramFacts>& facts, rad::VramBudget& vb,
                         const std::vector<int64_t>& emb_bytes, const std::vector<rad::WeightFootprint>& wfs,
                         int64_t ngram_bytes, int64_t ck_slot, int64_t host_arenas, int64_t kv_one, int64_t ctx,
                         const rad::Program& prog, const std::vector<std::unique_ptr<rad::KVManager>>& kv_probes) {
    if (bc_plan::mode() == bc_plan::Mode::none) return;
    // RUM09: raise the KV share toward the selected backing calibration in both
    // measuring and serving starts. Independently MiB-rounded weights and KV must fit the
    // same measured claimable budget used for live engine admission.
    // RSC45: a first measurement may need more pinned memory to finish planning.
    // The launcher must see the configured pair and remeasure before it can serve.
    const int64_t configured_pool = cfg.host_pool_mib;
    int64_t configured_floor = vb.expert_floor;
    if (vb.per_card.empty() && bc_plan::mode() == bc_plan::Mode::measure && cfg.placement == "expert_tiered") {
        int64_t unit = 0;
        for (const auto& wf : wfs) unit = std::max<int64_t>(unit, wf.expert_unit_max);
        const auto trial = bc::serving::v2::measurement_pool(configured_pool, vb.claimable, vb.statics,
                                                vb.stage, kv_one, configured_floor, unit);
        if (trial.pool_mib != configured_pool) {
            RAD_INFO("plan memory: host pool %lld MiB leaves %lld expert bytes per card, "
                     "measuring with %lld MiB for a floor of %lld bytes",
                     (long long)configured_pool, (long long)configured_floor,
                     (long long)trial.pool_mib, (long long)trial.floor_bytes);
            cfg.host_pool_mib = trial.pool_mib;
            vb.expert_floor = trial.floor_bytes;
        }
    }
    auto fit = [&]() -> bc::serving::v2::Result<bc::serving::v2::ServingPools> {
        namespace v2 = bc::serving::v2;
        if (vb.per_card.empty())
            return v2::refit_serving_pools(
                vb.claimable, vb.statics, vb.experts, vb.stage,
                vb.expert_floor, vb.kv, kv_one, vb.kv_ceiling,
                bc_serving_kv_backing_floor_ppm());
        if (vb.per_card.size() != facts.size())
            return v2::make_error(v2::ConfigErrorCode::invalid_value, "vram.cards", "rank budget count mismatch");

        // RSC69: the common expert floor can come from a bigger card. Fit the split
        // Radiance already placed before asking every rank for a common token count.
        std::vector<v2::RankPoolInput> ranks;
        size_t small = 0;
        for (size_t i = 0; i < vb.per_card.size(); ++i) {
            const auto& r = vb.per_card[i];
            if (facts[i].kv_ceiling > facts[small].kv_ceiling ||
                (facts[i].kv_ceiling == facts[small].kv_ceiling && r.capacity < vb.per_card[small].capacity)) small = i;
            // On a streaming rank resident bytes already fill its entire expert allocation.
            ranks.push_back({r.claimable, r.statics, r.experts, r.all_resident ? facts[i].expert_spare : 0,
                             facts[i].kv_ceiling, r.all_resident});
        }
        auto pools = v2::refit_rank_pools(ranks, vb.stage, vb.kv, kv_one, vb.kv_ceiling,
                                          bc_serving_kv_backing_floor_ppm());
        if (!pools) return pools.error();
        for (size_t i = 0; i < vb.per_card.size(); ++i) {
            const auto& pool = pools.value()[i];
            const int64_t mib = int64_t{1} << 20;
            const int64_t want = facts[i].kv_ceiling ? vb.per_card[i].kv_mib : 0;
            const int64_t room = (ranks[i].claimable - vb.stage) / mib - pool.weights_mib;
            if (room < want)
                RAD_INFO("BigCherry memory: rank %zu short by %lld MiB for its %lld MiB cache",
                         i, (long long)(want - room), (long long)want);
            auto& card = vb.per_card[i];
            if (pool.experts_bytes < card.experts) {
                card.expert_off += card.experts - pool.experts_bytes;
                card.experts = pool.experts_bytes;
            }
            vb.per_card[i].weights_mib = pool.weights_mib;
            vb.per_card[i].kv_mib = pool.kv_mib;
        }

        // The scalar admission record names the smallest card among ranks with the largest cache. Which card has
        // least free space may change between measurement and the live check.
        const auto& r = vb.per_card[small];
        vb.claimable = r.claimable;
        vb.statics = r.statics;
        vb.elastic = r.claimable - r.statics;
        vb.expert_ceiling = facts[small].experts + facts[small].expert_spare;
        configured_floor = vb.expert_floor = pools.value()[small].experts_bytes;
        return pools.value()[small];
    };
    auto fitted = fit();
    if (!fitted) {
        std::fputs(bc::serving::v2::render_human("radiance", fitted.error()).c_str(), stderr);
        std::fflush(stderr);
        std::_Exit(bc::serving::v2::exit_code_of(fitted.error()));
    }
    if (fitted.value().experts_bytes != vb.experts ||
        fitted.value().kv_bytes != vb.kv) {
        RAD_INFO("BigCherry memory: full-session KV %lld bytes, fitted elastic experts %lld"
                 " bytes; exact MiB weights %lld, KV %lld",
                 (long long)kv_one, (long long)fitted.value().experts_bytes,
                 (long long)fitted.value().weights_mib, (long long)fitted.value().kv_mib);
    }
    vb.experts = fitted.value().experts_bytes;
    vb.kv = fitted.value().kv_bytes;
    vb.weights = vb.statics + vb.experts;
    cfg.vram_weights_mib = fitted.value().weights_mib;
    cfg.vram_kv_mib = fitted.value().kv_mib;
    /* The checkpoint interval the store is sized with is the resolved chunk geometry's (configure_kv resolves it after
     * plan(); the same function is called here), not the raw flag: it rounds up to the step quantum. */
    rad::ChunkGeometry geo;
    if (rad::chunk_geometry_resolve(prog, cfg, &geo) < 0) {
        g_error = "the chunk geometry could not be resolved (chunk_geometry_resolve)";
        if (bc_plan::mode() == bc_plan::Mode::check) {
            std::fprintf(stderr, "radiance: plan check: %s\n", g_error.c_str());
            std::fflush(nullptr);
            std::_Exit(5);
        }
        return;
    }
    const int64_t checkpoint_interval = geo.checkpoint_interval;
    using rad::TablePlacement;
    v2::EnginePlan p;
    p.plan_version = 1;
    p.producer = "radiance --plan-memory (rad0011)";
    if (!cfg.effective_expert_split.empty()) p.effective_expert_split = cfg.effective_expert_split;
    if (!cfg.expert_split_reason.empty()) p.expert_split_reason = cfg.expert_split_reason;
    if (cfg.ngram_resolved == TablePlacement::Ram && ngram_bytes > 0)
        p.host.push_back(consumer("ngram_table", ngram_bytes, "engine plan (rad0011: weight_footprint, resolve_table_placement)",
                                  "set engine.ngram_placement = \"disk\""));
    int64_t emb = 0;
    for (int64_t b : emb_bytes) emb += b;
    if (cfg.embedding_resolved == TablePlacement::Ram && emb > 0)
        p.host.push_back(consumer("embedding", emb, "engine plan (rad0011: weight_footprint, resolve_table_placement)", ""));
    if (host_arenas > 0)
        p.host.push_back(consumer("host_arenas", host_arenas, "engine plan (rad0011: arena_host_bytes)", ""));
    int64_t want = 0, floor = 0;
    if (cfg.prefix_cache && ck_slot > 0) {
        const std::unique_ptr<rad::CheckpointPolicy> pol =
            rad::make_checkpoint_policy(cfg.checkpoint_policy, checkpoint_interval);
        want = rad::checkpoint_slots_want(*pol, cfg.max_seqs, ctx, checkpoint_interval);
        floor = std::min<int64_t>(want, rad::kCheckpointSlotsFloor);
    }
    p.checkpoints = {ck_slot, floor, want,
                     "engine plan (rad0011: KVManager::checkpoint_bytes, chunk_geometry_resolve, checkpoint_slots_want)"};
    p.kv_one_session = {kv_one, "engine plan (rad0011: VramFacts::kv_one)"};
    p.host_kv_tier = host_kv_tier(cfg, kv_probes, checkpoint_interval);
    p.vram.claimable = vb.claimable;
    p.vram.statics = vb.statics;
    p.vram.elastic = vb.elastic;
    p.vram.experts = vb.experts;
    p.vram.kv = vb.kv;
    p.vram.stage = vb.stage;
    p.vram.kv_resolved = cfg.vram_kv_mib * int64_t(1024 * 1024);
    p.vram.expert_floor = configured_floor;
    p.vram.kv_ceiling = vb.kv_ceiling;
    p.vram.expert_ceiling = vb.expert_ceiling;
    p.vram.from = "engine plan (rad0011: vram_budget_resolve)";
    for (size_t i = 0; i < facts.size(); ++i) {
        const rad::WeightFootprint& wf = wfs.at(i);
        p.vram.cards.push_back({facts[i].capacity, facts[i].free, wf.experts, wf.expert_unit_max});
    }
    p.host_pool_mib = configured_pool;
    if (!bc_plan::rank_measure_out().empty()) {
        g_rank_helper_cap = -1;
        g_rank_facts = facts;
        g_rank_expert_unit_bytes.clear();
        for (const auto& wf : wfs) g_rank_expert_unit_bytes.push_back(wf.expert_unit_max);
        g_rank_expert_bytes.clear();
        g_rank_expert_all_bytes.clear();
        for (const auto& wf : wfs) {
            g_rank_expert_bytes.push_back(wf.experts);
            // -1: never all resident. A host drafter's experts are in wf.experts and not in the floor; copyless
            // residents keep a host copy of every movable expert.
            g_rank_expert_all_bytes.push_back(cfg.draft_expert_placement == "host" || cfg.copyless_residents
                                                  ? -1 : expert_vram_floor(wf, 0));
        }
        g_rank_stage = vb.stage;
        g_rank_drift = vb.drift;
        g_rank_ngram_placement = rad::table_placement_name(cfg.ngram_resolved);
    }
    g_zero_pool_need.clear();
    if (bc_plan::mode() == bc_plan::Mode::check && p.host_pool_mib == 0 && facts.size() > 1 &&
        (!vb.per_card.empty() || p.vram.experts < p.vram.expert_floor)) {
        for (size_t i = 0; i < facts.size(); ++i)
            g_zero_pool_need.push_back(cfg.draft_expert_placement == "host" || cfg.copyless_residents
                                           ? -1 : facts[i].statics + expert_vram_floor(wfs.at(i), 0));
    }
    if (bc_plan::mode() == bc_plan::Mode::check) {
        // before any pool is configured (Engine::plan() configures them after this call): RSC08 S4
        if (int rc = bc_plan::check(p)) {
            std::fflush(nullptr);
            std::_Exit(rc);
        }
        return;
    }
    /* What start-up took from the host up to here, before the pools, the n-gram table and the checkpoint store are allocated (the
     * same point the engine's own host-room checks run at): the fall of MemAvailable since this process's first line. It counts
     * only what the host could not give back (anonymous, pinned and shared memory; page cache and mapped files are reclaimable
     * and do not move it). The host ledger counts it against MemAvailable beside the helpers' and the pools' (bc-serve
     * --measured-plan --engine-resident-mib). */
    g_taken_kb = bc_plan::mem_available_kb_at_start() - bc_plan::mem_available_kb_now();
    g_plan = std::move(p);
    g_noted = true;
}

void bc_plan_memory_propose(const std::string& split, const std::string& reason) {
    g_proposed_split = split;
    g_shortage = reason;
}
void bc_plan_memory_note_cache(int64_t tokens) { g_rank_cache_tokens = tokens; }

extern "C" int bc_serving_remote_settings(int64_t*, uint32_t*, uint32_t*, uint32_t*);
bool bc_plan_memory_exact_helper_ownership() {
    int64_t rows = 0;
    uint32_t skip = 0, shadow = 0, mask = 0;
    return bc_serving_remote_settings(&rows, &skip, &shadow, &mask) && rows > 0 && skip && !shadow && !mask;
}
void bc_plan_memory_helper_cap(int64_t bytes) {
    if (!bc_plan::rank_measure_out().empty() && bc_plan_memory_exact_helper_ownership())
        g_rank_helper_cap = std::max<int64_t>(0, bytes);
}

void bc_plan_memory_note_ranks(const std::vector<rad::Config>& rank_cfg, const std::vector<int>& actual_rank_devices) {
    for (size_t i = 0; i < g_zero_pool_need.size(); ++i) {
        const int64_t have = i < rank_cfg.size() ? rank_cfg[i].vram_weights_mib * (int64_t(1) << 20) : 0;
        if (g_zero_pool_need[i] >= 0 && have >= g_zero_pool_need[i]) continue;
        const int rc = bc_plan::report_zero_pool_unproved(i, have, g_zero_pool_need[i]);
        std::fflush(nullptr);
        std::_Exit(rc);
    }
    /* Capture each rank's split only after vram_budget_rank_split. */
    if (!rank_cfg.empty() && rank_cfg.front().ctx_derived) g_rank_context = rank_cfg.front().max_ctx;
    if (!bc_plan::rank_measure_out().empty()) {
        const auto bdfs = bc_serving_engine_bdfs();
        if (bdfs.size() != g_rank_facts.size() || rank_cfg.size() != g_rank_facts.size() ||
            actual_rank_devices.size() != g_rank_facts.size() ||
            g_rank_expert_unit_bytes.size() != g_rank_facts.size() ||
            g_rank_expert_bytes.size() != g_rank_facts.size() ||
            g_rank_facts.empty()) {
            g_error = "P1 rank/BDF/VRAM g_rank_facts do not match the measured layout";
            return;
        }
        constexpr int64_t mib = int64_t(1) << 20;
        nlohmann::json gpu = nlohmann::json::array();
        std::vector<bc_plan::RankRoom> rooms;
        std::vector<bc_plan::RankLedger> ledgers;
        for (size_t i = 0; i < g_rank_facts.size(); ++i) {
            const auto& f = g_rank_facts[i];
            const auto& c = rank_cfg[i];
            if (rad::dev_pci_address(actual_rank_devices[i]) != bdfs[i]) {
                g_error = "P1 actual rank device BDF differs from the selected ordered engine BDFs";
                return;
            }
            bc_plan::RankRoom room;
            room.bdf = bdfs[i];
            room.free = f.free;
            room.drift = g_rank_drift;
            room.headroom = rad::vram_budget_headroom_mib(c, i) * mib;
            room.host_reserve = f.host_reserve;
            room.held_out = f.held_out;
            room.claim = c.vram_claim > 0 ? c.vram_claim : 0;
            room.arena = f.arena;
            room.staging = f.staging;
            room.n_queues = f.n_queues;
            room.queue_bytes = f.queue_bytes;
            room.queue_scratch = f.queue_scratch;
            room.prefetch = f.prefetch;
            room.host_pinned = f.unified ? f.host_pinned : 0;
            room.stage = g_rank_stage;
            room.statics = f.statics;
            room.weights_mib = c.vram_weights_mib;
            room.kv_mib = c.vram_kv_mib;
            bc_plan::RankLedger ledger;
            if (bdfs[i].empty() || !bc_plan::rank_ledger(room, &ledger)) {
                g_error = "P1 rank demand is missing, overflows or disagrees with fixed VRAM";
                return;
            }
            nlohmann::json row = {{"bdf", bdfs[i]}, {"required_bytes", ledger.required},
                                  {"fixed_bytes", ledger.fixed}, {"claimable_bytes", f.free},
                                  {"evidence", "rad0011 rank_cfg and VramFacts after rank split"}};
            // The current expert allocation is capped by the provisional helper owner map.
            // Capacity for engine-owned experts is instead this rank's usable budget after
            // fixed costs and the resolved KV pool. Do not cap it at the expert ceiling.
            const __int128 expert_room = (__int128)ledger.usable - ledger.fixed -
                                         (__int128)c.vram_kv_mib * mib;
            int64_t payload = static_cast<int64_t>(std::max<__int128>(0, expert_room));
            if (rank_cfg.size() == 1 && g_rank_helper_cap >= 0) payload = std::min(payload, g_rank_helper_cap);
            row["expert_plane_bytes"] = payload;
            // Zero for a dense model: the rank has no routed unit to reserve.
            row["expert_unit_bytes"] = g_rank_expert_unit_bytes[i];
            // NCK27: what this rank's final weights pool is sure to hold of its own experts, all or nothing: an
            // estimate of a part would size the host pool too small.
            row["engine_expert_bytes"] = g_rank_expert_bytes[i];
            row["engine_expert_resident_bytes"] =
                g_rank_expert_all_bytes[i] >= 0 && c.vram_weights_mib * mib >= f.statics + g_rank_expert_all_bytes[i]
                    ? g_rank_expert_bytes[i] : 0;
            // Compare final rank pools, including any staging charged after the trial.
            // The all-or-zero resident certificate above must stay conservative for NCK27.
            if (const int64_t slot = g_rank_expert_unit_bytes[i]; slot > 0) {
                const int64_t shortage = f.statics + f.expert_spare + f.experts - c.vram_weights_mib * mib;
                if (shortage > 0) g_missing_slots += 1 + (shortage - 1) / slot;
            }
            gpu.push_back(std::move(row));
            rooms.push_back(std::move(room));
            ledgers.push_back(ledger);
        }
        std::fputs(bc_plan::rank_ledger_report(rooms, ledgers).c_str(), stderr);
        std::fflush(stderr);
        g_rank_gpu = std::move(gpu);
        g_rank_noted = true;
    }
}

int bc_plan_memory_done() {
    if (bc_plan::mode() != bc_plan::Mode::measure) return 0;
    const std::string& out_path = bc_plan::measure_out();
    if (!g_noted) {
        std::fprintf(stderr, "radiance: --plan-memory: the memory plan recorded nothing%s%s\n",
                     g_error.empty() ? "" : ": ", g_error.c_str());
        std::fflush(nullptr);
        std::_Exit(2);
    }
    // Advisory only. It never enters a sealed receipt until a second measurement wins.
    if (!g_proposed_split.empty() || g_plan.effective_expert_split) {
        std::ofstream proposal(out_path + ".proposal");
        proposal << nlohmann::json{{"split", g_proposed_split}, {"reason", g_shortage}, {"missing_slots", g_missing_slots}};
        proposal.close();
        if (!proposal) return 2;
    }
    const std::string tmp = out_path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out << v2::encode(g_plan).dump(2) << '\n';
        if (!out) {
            std::fprintf(stderr, "radiance: --plan-memory: cannot write %s\n", tmp.c_str());
            std::fflush(nullptr);
            std::_Exit(2);
        }
    }
    if (std::rename(tmp.c_str(), out_path.c_str()) != 0) {
        std::fprintf(stderr, "radiance: --plan-memory: cannot replace %s\n", out_path.c_str());
        std::fflush(nullptr);
        std::_Exit(2);
    }
    if (!bc_plan::rank_measure_out().empty()) {
        if (!g_rank_noted || g_taken_kb > 9007199254740991LL / 1024) {
            std::fprintf(stderr, "radiance: --plan-memory-ranks: %s\n",
                         g_error.empty() ? "rank measurement missing" : g_error.c_str());
            std::fflush(nullptr);
            std::_Exit(2);
        }
        const std::string rank_path = bc_plan::rank_measure_out();
        const std::string rank_tmp = rank_path + ".tmp";
        std::ofstream out(rank_tmp, std::ios::binary | std::ios::trunc);
        out << nlohmann::json{{"schema_version", 1}, {"kind", "radiance_p1_rank_demand"},
                              {"ngram_placement", g_rank_ngram_placement},
                              {"context_tokens", g_rank_context},
                              {"gpu", g_rank_gpu},
                              {"cache_tokens", std::max<int64_t>(0, g_rank_cache_tokens)},   // 0: not known
                              /* MemAvailable can rise while the engine starts (other processes free memory): the engine
                               * took none of that, so the fall is clamped at zero. */
                              {"resident_other_bytes", std::max<long long>(0, g_taken_kb) * 1024}}.dump(2) << '\n';
        out.close();
        if (!out || std::rename(rank_tmp.c_str(), rank_path.c_str()) != 0) {
            std::fprintf(stderr, "radiance: --plan-memory-ranks: cannot publish %s\n", rank_path.c_str());
            std::fflush(nullptr);
            std::_Exit(2);
        }
    }
    const long long taken_kb = g_taken_kb;   /* at least 1 MiB below */
    std::fprintf(stderr, "radiance: --plan-memory: wrote %s; engine start-up took %lld MiB of MemAvailable; nothing loaded or allocated past the plan\n",
                 out_path.c_str(), std::max<long long>(1, (taken_kb + 1023) / 1024));
    std::fflush(nullptr);
    /* Before weights load and the cache is allocated: nothing past plan() needs tearing down, and the device runtime's
     * exit handlers are not run against a half-built engine. */
    std::_Exit(0);
}

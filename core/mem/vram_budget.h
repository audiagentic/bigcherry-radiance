/* vram_budget.h -- how many bytes each VRAM pool gets, decided once and printed in full.
 *
 * Spec §6 forbids deriving budgets by inference, such as from the free VRAM at startup, which
 * moves whenever another process touches the card. This is arithmetic on known, printed, stable
 * terms instead:
 *
 *   capacity             totalGlobalMem, fixed for the part.
 *   already held         capacity - free VRAM, measured once after every kernel plugin has
 *                        initialised and its code objects are resident: the driver context and
 *                        loaded code. The only observed term, printed on its own line so a
 *                        desktop on the card shows up there instead of shrinking a pool.
 *   --gpu-headroom-mib   what the operator leaves alone (default 96 MiB).
 *   --gpu-memory-mib     the inverse: claim this much of the card; headroom is the rest.
 *                        Not with --gpu-headroom-mib.
 *   arena                activation arena plus scratch, from arena_plan_bytes() on the buffer
 *                        plan, the same call that later allocates it.
 *
 * What is left is claimable, spent in two steps:
 *
 *   1. Static weights come off the top. Every non-expert weight (attention projections, norms,
 *      embedding, head) must be resident; the one exception is a token embedding that
 *      --embedding-placement puts in the pinned host pool, which weight_footprint then excludes.
 *      Under tensor parallelism each rank's share is already divided (declare runs per rank,
 *      spec §9). They are a floor, not a share, so the cache can never push attention weights to
 *      host memory. If they do not fit, startup refuses with the shortfall named.
 *
 *   2. The rest is divided between the expert plane and the KV cache. When the cache lends idle
 *      blocks to the expert slab, the experts get what the pinned host pool cannot hold and the
 *      cache gets the rest up to its ceiling, lending back every block no live request holds.
 *      Without a lender an unused block would sit empty, so experts come first and the cache keeps
 *      one --max-model-len sequence. The cache never gets less than that sequence.
 *
 * Both sides are capped at what they can use (the cache at max_seqs x max_ctx tokens,
 * KVManager::ceiling; the experts at the whole plane) and one side's excess goes to the other.
 *
 * No flag states a pool size: unbudgeted VRAM is unusable, and on a model whose experts do not
 * fit every unbudgeted GiB costs decode time. Operators move the inputs instead: --gpu-headroom-mib
 * or --gpu-memory-mib, --max-model-len and --max-num-seqs (cache bound), --host-pool-mib (which
 * experts must stay on the card).
 *
 * The host backend uses half the machine's memory as its capacity (host_vram_bytes) and splits it
 * like a card; its weights pool holds what a host kernel cannot read where the container stores it
 * (mapped_unit in core/place/planner.h). A device reporting no capacity gets what each pool needs:
 * the weights the planner copies, and the cache at its ceiling.
 */
#pragma once
#include "../rad_core.h"

#include <string>
#include <vector>

namespace rad {

/* One rank's card and program. Every field is read from the device or computed from the declared
 * program; none is policy. */
struct VramFacts {
    int64_t capacity   = 0;   /* RadDeviceProps::vram_bytes -- totalGlobalMem */
    int64_t free       = 0;   /* RadDeviceProps::vram_free, measured now */
    int64_t arena      = 0;   /* arena_plan_bytes() for this rank's program, total incl. scratch */
    int64_t staging    = 0;   /* BatchBuilder::device_bytes(): the step slab and the media staging,
                               * and TierExec::device_bytes() when a KV tier is configured */
    /* Hardware queues this rank creates after `free` was read (compute stream, expert mover, and
     * the second compute lane if declared), at `queue_bytes` each. Measured by creating one: the
     * driver backs every queue with its own VRAM beside the engine's kernel-argument ring (33 MiB
     * per queue on an R9700, 8x the ring). */
    int     n_queues    = 0;
    int64_t queue_bytes = 0;
    int64_t queue_scratch = 0;   /* resident queue scratch (rad_dev_resident_scratch_bytes), once a card */
    /* The next-layer expert prefetch's ring and buffers (xprefetch.h), when enabled; its stream is
     * one of `n_queues`. */
    int64_t prefetch    = 0;
    int64_t kv_ceiling = 0;   /* KVManager::ceiling(max_ctx) for this rank's declared groups */
    int64_t kv_fixed   = 0;   /* KVManager::fixed_bytes(): the part of the ceiling that is state */
    /* weight_footprint() for this rank; under tensor parallelism already this card's share. */
    int64_t statics    = 0;   /* non-expert weights -- the floor, not a share of anything */
    int64_t experts    = 0;   /* the expert plane: what trades against the KV cache */
    int64_t expert_layer_max = 0;   /* the most expert bytes one routed layer holds */
    /* Expert bytes an expert-tiered slab keeps beyond the plane: shadow slots, the staging ring and
     * the tail pad, all resident on the card (WeightFootprint::expert_spare). Every expert resident
     * plus this is the most a card's weights pool can usefully hold (expert_vram_floor(wf, 0)). */
    int64_t expert_spare = 0;
    /* Routed experts a layer this rank holds under the current split (rad_expert_split), and the
     * least any routed-expert kernel accepts on a rank. Both 0 when this side of the split is not
     * known here (an even split under an architecture that divides it its own way); the per-card
     * report's expert line and its suggested count are then left out. */
    int64_t expert_count = 0;
    int64_t expert_least = 0;
    /* Experts the pinned host pool cannot hold, plus the slab's spare slots: the expert slab's
     * floor when the cache lends (expert_vram_floor, core/place/planner.h). */
    int64_t expert_floor = 0;
    int64_t kv_one     = 0;   /* all configured fixed state plus pages for one full-length context */
    /* The cache lends idle blocks to the expert slab: a placement that moves units (expert_tiered
     * or auto), not --deterministic, on a device with virtual memory management. A lending cache
     * can be sized for what live requests could need; a non-lending one would hold it empty. */
    bool    lends      = false;
    /* A loaded control vector's direction table: device bytes the engine already holds, which are
     * not part of the program or the pools and must not shrink what the plan may claim. It comes
     * out of the headroom, as every deployment keeps that unclaimed, so a deployment that only
     * offers a vector plans its expert cache against the same card as one that does not. */
    int64_t held_out   = 0;
    /* Integrated graphics: host memory the card must leave to the host, since device memory is
     * host memory there. 0 on a discrete card. */
    int64_t host_reserve = 0;
    /* Unified memory (RadDeviceProps::unified): the pinned host pools are charged against
     * the same ledger as the device pools, because both are the same RAM. `unified` says
     * the device is one; `host_pinned` is this rank's pinned host pool bytes. Both are 0 /
     * false on a discrete card, where the host pool is charged to host RAM the budget does
     * not govern. */
    bool    unified      = false;
    int64_t host_pinned  = 0;
};

/* One card's own budget when the cards differ in capacity under an uneven expert split
 * (VramBudget::per_card). The KV cache is the same on every card; a card with more capacity than
 * the smallest one the common split was sized against moves its surplus to its own weights pool,
 * so it keeps more of its experts resident instead of reading them from the host pool. */
struct RankBudget {
    int64_t capacity        = 0;   /* this card's totalGlobalMem */
    int64_t claimable       = 0;   /* capacity less this card's own fixed terms */
    int64_t statics         = 0;   /* this card's non-expert weights */
    int64_t common_weights_mib = 0;   /* the pool the common split gave every card */
    int64_t weights_mib     = 0;   /* its own pool after its surplus moved, statics + experts */
    int64_t kv_mib          = 0;   /* the common cache: identical on every card */
    int64_t experts         = 0;   /* expert bytes resident in weights_mib */
    int64_t expert_off      = 0;   /* expert bytes this card still reads from the host pool */
    int64_t surplus         = 0;   /* room above the common pools, before the all-resident cap */
    int64_t unusable_mib    = 0;   /* past all-resident: reported, never allocated */
    bool    all_resident    = true;
    int64_t expert_count    = 0;   /* routed experts a layer this card holds under the split */
    /* The largest even routed-expert count this card could hold fully resident with the common
     * cache, the number to give it in --expert-split. 0 when the count is not known here. */
    int64_t suggested       = 0;
};

/* The largest even routed-expert count `room_bytes` of expert space holds fully resident, given
 * one expert's bytes, and never below `least` (the smallest a routed-expert kernel accepts). Even
 * because the quantised grouped GEMM keeps two tables by parity (rad_expert_split's `step`).
 * Pure arithmetic, for the per-card report and the tests. */
int64_t vram_budget_suggested_experts(int64_t room_bytes, int64_t bytes_per_expert, int64_t least);

/* One card's own budget from its own capacity: its surplus above the common weights and KV pools
 * moves to its weights pool, up to every one of its experts resident plus `expert_spare`. `fixed`
 * is this card's own fixed terms (already held, drift, headroom, arena, staging, queues, prefetch,
 * pinned host), `common_weights_mib` the weights pool the common split gave it (statics + experts)
 * and `common_kv_mib` the cache, identical on every card. Pure arithmetic, for Engine::plan and the
 * tests; a smaller card's surplus is negative and it keeps the common pools unchanged. */
RankBudget vram_budget_rank_capacity(int64_t capacity, int64_t fixed, int64_t statics,
                                     int64_t experts, int64_t expert_spare,
                                     int64_t common_weights_mib, int64_t common_kv_mib);

/* The resolved split in bytes, with every term it came from. Always filled, including for a
 * device that reports no capacity, because the placement and pool reports want the totals. */
struct VramBudget {
    int64_t capacity = 0, already_held = 0, headroom = 0, arena = 0, staging = 0;
    int64_t drift = 0;                /* kDriverDrift: what already_held moves by after it is read */
    int64_t queues = 0;               /* n_queues * queue_bytes, from the rank that needs most */
    int64_t prefetch = 0;             /* the expert prefetch's ring and buffers */
    int     n_queues = 0;
    int64_t queue_bytes = 0;
    int64_t claimable = 0;            /* after the fixed terms above */
    int64_t statics = 0;              /* off the top, before the split sees anything */
    int64_t elastic = 0;              /* claimable - statics: what experts and cache share */
    int64_t expert_floor = 0;         /* the experts the host pool cannot hold */
    bool    lends = false;            /* every rank's cache lends its idle blocks */
    int64_t kv_ceiling = 0, expert_ceiling = 0;
    int64_t kv_fixed = 0;             /* the state part of kv_ceiling, which no context uses */
    int64_t experts = 0, kv = 0;      /* the two shares, each capped at its ceiling */
    int64_t unusable = 0;             /* elastic neither side could take -- both were full */
    /* Prefill staging region: two buffers, each one layer's share of the experts left off the
     * card, funded by cache slack or expert residency above the host-pool floor, appended to the
     * top of the activation arena (core/place/stager.h). Zero when every expert is resident or the
     * placement cannot move any. */
    int64_t stage = 0;
    /* An uneven world under expert_tiered (the ranks' expert planes, static weights, cache or
     * arena differ): the floor above is against an even share of the host pool, which
     * Engine::plan then re-splits by each rank's overflow, and one rank's ring is not another's
     * need. The common split sizes no ring (`stage` stays 0) and each rank sizes its own against
     * its own terms once its pools are final (vram_budget_rank_stage). Not set, and the common
     * ring kept, when the cache lends and can pay for it while the per-rank path would refuse a
     * rank: ranks that all sit at the host-pool floor leave the pool no room to pay from. */
    bool    stage_per_rank = false;
    int64_t weights = 0;              /* statics + experts: what vram_weights is set to */
    bool    unified = false;          /* a unified-memory device: one RAM ledger */
    int64_t host_pinned = 0;          /* pinned host pools charged to that ledger */
    /* One entry per rank when the cards differ in capacity under an uneven --expert-split and
     * --per-card-budget is `on`: each card is then sized by its own memory, and Engine::plan gives
     * rank i its per_card[i] weights and the common cache. Empty otherwise (equal cards, an even
     * split, the default `off`, or a fleet claim), and every rank then gets the same `weights` and
     * `kv`, as it always has. */
    std::vector<RankBudget> per_card;
    std::string report;       /* the block the engine prints at startup */
};

/* The reserve for a rank's actual card, falling back to the model-wide flag. A fleet card
 * override replaces the flag rather than adding to it. */
int64_t vram_budget_headroom_mib(const Config& cfg, size_t rank);

/* Extra MiB a rank can safely give its expert weights while preserving every card's own reserve
 * and the common KV split. Zero for a fleet broker claim. */
int64_t vram_budget_rank_spare_mib(const Config& cfg, const std::vector<VramFacts>& per_rank,
                                   size_t rank, bool named_only = true);

/* Writes cfg.vram_weights_mib / cfg.vram_kv_mib, the one number every downstream consumer reads
 * (an uneven world's cheaper rank re-splits it with vram_budget_rank_split). Takes the smallest
 * capacity and free VRAM across ranks and the largest arena, so the split fits every card.
 * Refuses, by name and size, when the fixed terms alone exceed the card. */
int vram_budget_resolve(Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out);

/* The same split on a copy of `cfg`, without writing or logging anything: for choosing between
 * two programs before resolving one (Engine::plan's table placement). */
int vram_budget_trial(const Config& cfg, const std::vector<VramFacts>& per_rank, VramBudget* out);

/* BC_RSC53: experts first, one rule for equal and unequal ranks. all[i]: rank i's every expert with the
 * mover's spare slots; least[i]: the smallest cache that will do there (negative: it could not be sized). 2 MiB:
 * weights and cache round separately. `per_rank` says whether the step that sizes each rank alone may run.
 *
 * Experts and cache cost equal on all ranks: the joint trial of the common split decides, and the facts make that
 * split keep all experts (the cache takes the rest) or, when they do not fit, lend nothing (one session).
 *
 * Ranks that differ, where per_rank allows: each rank is judged by its own facts and its own card. Fit on all: the
 * facts stay, and the rule names the count every rank pages beside all its experts (tokens_in(rank, pool_mib), at
 * most `most`) with each rank's weights and cache pool. With a short card the common fallback is
 * provisional. Whole-expert worlds replace it with vram_partial_fit before resolving the budget.
 *
 * Ranks that differ without per_rank: equal experts take the joint trial, unequal experts are left alone. */
struct VramExpertsFirst {
    bool    fit = false;
    bool    per_rank = false;            /* tokens and the pools below are for the per-rank step */
    int64_t tokens = 0;
    std::vector<int64_t> weights_mib, pool_mib;
    std::string proposal, detail;
    int64_t short_rank = -1, limiting_rank = -1;
    bool partial = false;
};
/* NCK23. Counts are ownership across all routed layers, not individual slots.
 * Moving one pair changes both parity tables. Never strand an owner below top-k. */
inline std::string vram_move_pairs(std::vector<int64_t> owned, const std::vector<int64_t>& fit,
                                   int64_t top_k) {
    const int64_t floor = std::max<int64_t>(2, top_k + top_k % 2);
    if (owned.size() != fit.size()) return {};
    bool changed = false;
    for (size_t i = 0; i < owned.size(); ++i)
        if (owned[i] < floor || owned[i] % 2 || fit[i] < 0 || fit[i] % 2) return {};
    for (size_t i = 0; i < owned.size(); ++i) {
        while (owned[i] > std::max(fit[i], floor)) {
            size_t to = 0;
            for (size_t j = 1; j < owned.size(); ++j)
                if (fit[j] - owned[j] > fit[to] - owned[to]) to = j;
            if (fit[to] - owned[to] < 2) break;
            owned[to] += 2;
            owned[i] -= 2;
            changed = true;
        }
    }
    std::string out;
    if (changed)
        for (const auto n : owned) out += (out.empty() ? "" : ",") + std::to_string(n);
    return out;
}

/* Only after the existing trial falls short. Budget in whole MiB as the two pools do.
 * A rank unable to give away a pair still keeps every individual slot that fits. */
template <class TokensIn>
inline VramExpertsFirst vram_partial_fit(const Config& cfg, const std::vector<int64_t>& all,
                                         const std::vector<int64_t>& minimum, int64_t most,
                                         TokensIn tokens_in, std::vector<VramFacts>* facts) {
    constexpr int64_t MiB = int64_t{1} << 20;
    VramExpertsFirst r;
    r.tokens = most;
    std::vector<int64_t> owned, fit;
    int64_t top_k = 2;
    for (size_t i = 0; i < facts->size(); ++i) {
        VramFacts f = (*facts)[i];
        Config c = cfg;
        if (i < c.devices.size()) c.devices = {cfg.devices[i]};
        VramBudget b;
        f.kv_one = minimum[i];
        f.expert_floor = 0;  // size physical room independently of this round's host pool
        if (minimum[i] < 0 || vram_budget_trial(c, {f}, &b) != RAD_OK ||
            b.claimable / MiB < (f.statics + f.expert_spare + MiB - 1) / MiB + minimum[i] / MiB) {
            r.short_rank = i;
            r.detail = "claimable MiB " + std::to_string(b.claimable / MiB) +
                       ", static + spares MiB " + std::to_string((f.statics + f.expert_spare + MiB - 1) / MiB) +
                       ", minimum cache MiB " + std::to_string(minimum[i] / MiB);
            return r;
        }
        const int64_t room = (b.claimable / MiB - minimum[i] / MiB) * MiB - f.statics;
        const int64_t unit = (all[i] - f.expert_spare + f.expert_count - 1) / f.expert_count;
        top_k = std::max(top_k, f.expert_least);
        owned.push_back(f.expert_count);
        fit.push_back(vram_budget_suggested_experts(room - f.expert_spare, unit, f.expert_least));
        if (room < all[i])
            r.detail += " rank " + std::to_string(i) + " short " +
                        std::to_string((all[i] - room + MiB - 1) / MiB) + " MiB";
        const int64_t weights = (f.statics + std::min(room, all[i]) + MiB - 1) / MiB;
        r.weights_mib.push_back(weights);
        r.pool_mib.push_back(b.claimable / MiB - weights);
        const int64_t paged = tokens_in(i, r.pool_mib.back());
        if (paged < r.tokens) {
            r.tokens = paged;
            r.limiting_rank = i;
        }
    }
    r.per_rank = true;
    r.fit = r.detail.empty();
    r.partial = !r.fit;
    if (cfg.expert_split_fit == "spill" && cfg.effective_expert_split.empty())
        r.proposal = vram_move_pairs(owned, fit, top_k);
    for (size_t i = 0; i < facts->size(); ++i) {
        (*facts)[i].kv_one = minimum[i];
        (*facts)[i].lends = true;
    }
    return r;
}

template <class TokensIn>
inline VramExpertsFirst vram_experts_first(const Config& cfg, const std::vector<int64_t>& all,
                                           const std::vector<int64_t>& least, int64_t most, bool per_rank,
                                           TokensIn tokens_in, std::vector<VramFacts>* facts) {
    constexpr int64_t MiB = int64_t{1} << 20;
    VramExpertsFirst r;
    const size_t n = facts->size();
    if (!n || all.size() != n || least.size() != n) return r;
    bool same_experts = true, same_cache = true;
    int64_t all_max = 0, least_max = 0;
    for (size_t i = 0; i < n; ++i) {
        same_experts = same_experts && all[i] == all[0];
        same_cache = same_cache && (*facts)[i].kv_ceiling == (*facts)[0].kv_ceiling &&
                     (*facts)[i].kv_fixed == (*facts)[0].kv_fixed;
        all_max = std::max(all_max, all[i]);
        least_max = least[i] < 0 || least_max < 0 ? -1 : std::max(least_max, least[i]);
    }
    const auto holds = [](const VramBudget& b, int64_t a, int64_t l) {
        return l >= 0 && a <= b.elastic && l <= b.elastic - a - 2 * (int64_t{1} << 20);
    };
    if ((same_experts && same_cache) || !per_rank) {
        if (!same_experts) return r;
        VramBudget trial;
        if (vram_budget_trial(cfg, *facts, &trial) != RAD_OK) return r;
        r.fit = holds(trial, all_max, least_max);
        for (VramFacts& f : *facts) {
            if (r.fit) {
                f.expert_floor = all_max;
                f.kv_one = least_max;
            } else {
                f.lends = false;
            }
        }
        return r;
    }
    int64_t tokens = most;
    std::vector<int64_t> weights(n), pools(n);
    bool fit = true;
    for (size_t i = 0; i < n; ++i) {
        const VramFacts& f = (*facts)[i];
        Config c = cfg;
        if (i < c.devices.size()) c.devices = { cfg.devices[i] }; /* that card's own named headroom */
        VramBudget b;
        if (vram_budget_trial(c, { f }, &b) != RAD_OK) return r;
        if (!holds(b, all[i], least[i])) {
            fit = false;
            continue;
        }
        weights[i] = (b.statics + all[i] + MiB - 1) / MiB;
        pools[i] = b.claimable / MiB - weights[i];
        tokens = std::min<int64_t>(tokens, tokens_in(i, pools[i]));
    }
    if (!fit) {
        for (VramFacts& f : *facts) f.lends = false;
        return r;
    }
    r.fit = r.per_rank = true;
    r.tokens = tokens;
    r.weights_mib = std::move(weights);
    r.pool_mib = std::move(pools);
    return r;
}

/* Bytes a card must give this program, as vram_budget_resolve charges them: `need` holds the fixed
 * terms, the static weights, the experts the host pool cannot hold and one full-length sequence's
 * cache; `want` the whole expert plane and the cache at its ceiling instead. A fleet grants a
 * claim between the two (Config::vram_claim, docs/MULTIMODEL.md §6.3). */
void vram_budget_need(const std::vector<VramFacts>& per_rank, int64_t* need, int64_t* want);

/* Re-split for an uneven world's cheaper rank. The resolver derives the most expensive rank's
 * split, and one block table serves every rank, so a rank whose cache costs less per token (e.g.
 * one with no attention cache) would over-reserve KV. Given the common split, the MiB this rank
 * needs to page the same tokens, and the bytes of all its weights resident (statics + all experts
 * + spare slots), moves the difference to the weights pool up to that cap; the remainder stays
 * unclaimed. No change when the need is not below the common pool. */
struct RankSplit {
    int64_t weights_mib  = 0;
    int64_t kv_mib       = 0;
    int64_t unusable_mib = 0;   /* saved from the KV pool but past the weights cap: never allocated */
    bool    resplit      = false;
};
RankSplit vram_budget_rank_split(int64_t common_weights_mib, int64_t common_kv_mib,
                                 int64_t need_kv_mib, int64_t weights_cap_bytes);

/* An uneven world's prefill staging ring for one rank (VramBudget::stage_per_rank), against that
 * rank's own final weights pool. A rank that holds every expert on the card needs no ring. One
 * that leaves some off gets two buffers of one layer's share of them (`layer_max` scaled by the
 * part off the card, each RAD_ALIGN_UNIT-aligned, as the common split sizes it), paid from its
 * expert residency: the weights pool shrinks by the ring's whole MiB and the experts that held
 * them join the rank's host-pool overflow. That is allowed only when the host pool has room for
 * them, `pool_room_mib` being what the model's whole pool has left after every rank's overflow, so
 * no expert is left without a home. Pure arithmetic, for Engine::plan and the tests. */
struct RankStage {
    int64_t stage       = 0;   /* ring bytes; 0 when the rank gets none */
    int64_t weights_mib = 0;   /* the rank's weights pool after paying for it */
    int64_t pool_mib    = 0;   /* experts moved to the host pool for it (whole MiB) */
    int64_t off_card    = 0;   /* expert bytes this rank leaves off the card before the ring */
    bool    no_room     = false;   /* experts are off the card, but the host pool cannot take more */
};
RankStage vram_budget_rank_stage(int64_t weights_mib, int64_t statics, int64_t experts,
                                 int64_t layer_max, int64_t pool_room_mib);

/* Split the model's total pinned host pool across ranks in proportion to each rank's VRAM weight
 * overflow (`overflow_mib`). Returns false (leaving `out_mib` untouched) when ranks have equal
 * overflow, total overflow is 0, fewer than two ranks exist, or `total_host_mib <= 0`. When total
 * overflow fits inside `total_host_mib`, each rank gets its overflow (0 for ranks that fit in
 * VRAM); otherwise `total_host_mib` is divided proportionally with exact sum. */
bool vram_budget_host_pool_split(const std::vector<int64_t>& overflow_mib, int64_t total_host_mib,
                                 std::vector<int64_t>* out_mib);

/* Distribute unused pinned host-pool budget (`total_host_mib - sum(*host_mib)`) across overflowing
 * ranks proportional to `overflow_mib`, capped by each rank's `donor_cap_mib` (initial-VRAM units
 * that lack a host slot until demoted under active KV/arena loans). Returns the MiB added. */
int64_t vram_budget_host_pool_headroom(const std::vector<int64_t>& overflow_mib,
                                       const std::vector<int64_t>& donor_cap_mib,
                                       int64_t total_host_mib, std::vector<int64_t>* host_mib);

}  /* namespace rad */

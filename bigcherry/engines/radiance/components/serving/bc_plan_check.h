/* bc_plan_check.h -- BigCherry managed patch rad0011 (RSC08 A3): the engine-independent half of the plan flags. No
 * Radiance type is used, so it is tested card-free (tools/tests/patch/test_radiance_patch_packages.py). */
#pragma once
#include "serving_types.h"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace bc_plan {

enum class Mode { none, measure, check };

/* Takes --plan-memory FILE off argv, and arms the check with rad0070's expected plan when the engine was started
 * from a measured manifest. A measuring start and a start from a measured
 * manifest are different modes; rad0070 has already refused a measuring start with a measured manifest and a serving
 * start with an unmeasured one. 0, or the exit code of the fault (errors.md section 5), printed once as
 * "radiance: config: ...". */
int take_flags(int* argc, char*** argv);
/* Arms the check with an expected plan (take_flags does it from rad0070's; the card-free test from the admission vectors). */
void arm(const bc::serving::v2::EnginePlan& expected);
/* MemAvailable in kB (/proc/meminfo; 0 when unreadable): at take_flags() (the process's first line) and now. */
long long mem_available_kb_at_start();
long long mem_available_kb_now();
Mode mode();
const std::string& measure_out();
const std::string& rank_measure_out();

/* With a manifest's expected plan: checks `live` against the expected plan (bc::serving::v2::check_engine_plan) and prints the one
 * start-up line, admitted with its margins or the refusal. 0 when admitted, else the refusal's exit code. */
int check(const bc::serving::v2::EnginePlan& live);

/* Re-evaluate live host room only at a terminal pre-weight admission.
 * Driver-only failures are not classified as a capacity shortage. */
int report_host_room_if_short(std::string_view resource, int64_t headroom_bytes,
                             const std::vector<std::pair<std::string, int64_t>>& components);
/* A zero host pool whose proof fails on this rank's final split (NCK27): reported as a plan mismatch, so bc-serve drops a
 * stored measurement and measures once more. `need` < 0: this configuration cannot prove it. Returns the exit code. */
int report_zero_pool_unproved(size_t rank, int64_t have_bytes, int64_t need_bytes);
int report_exact_pool_shortfall(int64_t available_bytes, int64_t required_bytes);

/* One rank's usable VRAM (RSC17), all in bytes except the two pool sizes. The costs and reserve rules are the native
 * budget's (core/mem/vram_budget.cpp, resolve), applied to this rank's own VramFacts instead of the common split's
 * maxima; nothing here is a figure of BigCherry's. */
struct RankRoom {
    std::string bdf;
    /* The card, read before the engine allocates any of the costs below. */
    int64_t free = 0;
    /* Reserve rules: the driver drift; this rank's --gpu-headroom-mib or card headroom; what integrated graphics leaves
     * the host (the larger of the two is kept); the engine's own allocation the budget hands back (VramFacts::held_out);
     * and a fleet's grant (0: none), which stands for the card and carries no headroom. */
    int64_t drift = 0, headroom = 0, host_reserve = 0, held_out = 0, claim = 0;
    /* What this rank will allocate beside the pools. host_pinned is 0 except on unified memory. */
    int64_t arena = 0, staging = 0, queue_bytes = 0, queue_scratch = 0, prefetch = 0, host_pinned = 0, stage = 0;
    int64_t n_queues = 0;
    /* The static weights (part of the weights pool) and this rank's own split. */
    int64_t statics = 0, weights_mib = 0, kv_mib = 0;
};

struct RankLedger {
    int64_t fixed = 0;     /* every cost beside the pools, and the static weights */
    int64_t required = 0;  /* every cost beside the pools, and both pools */
    int64_t reserve = 0;   /* kept free beside the drift */
    int64_t usable = 0;    /* what the engine may take of this card; never above `free` */
    int64_t margin = 0;    /* usable - required; negative by at most what MiB rounding takes from the reserve */
};

/* False when an input is negative, a sum leaves the I-JSON integer range, nothing is required, or the static weights do
 * not fit the weights pool's share of `required`. */
bool rank_ledger(const RankRoom& room, RankLedger* out);

/* The rank with the least margin; between equal margins the lower PCI address, so the card named does not depend on the
 * device order. The two vectors are one non-empty list. */
size_t limiting_rank(const std::vector<RankRoom>& rooms, const std::vector<RankLedger>& ledgers);

/* One line per rank and one naming the limiting rank. */
std::string rank_ledger_report(const std::vector<RankRoom>& rooms, const std::vector<RankLedger>& ledgers);

}  // namespace bc_plan

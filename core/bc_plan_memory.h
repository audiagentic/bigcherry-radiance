/* bc_plan_memory.h -- BigCherry managed patch rad0011 (RSC03, RSC08 A3): the engine's memory plan.
 *
 * Engine::plan() records its sizes here as a serving manifest v1 EnginePlan (components/serving, bc_serving_v2).
 *   --plan-memory FILE                          start-up stops after plan(): FILE gets the plan (v1 JSON, written by
 *                                               the generated encoder) and the process exits before any weight loads.
 *   (a start from a measured manifest)         the manifest's own expected plan (engine_view,
 *                                               rad0070) is the check: right after the VRAM split, before any pool
 *                                               is configured, the live plan is checked against them (spec section
 *                                               5.2) and the result printed once; a refusal exits with its exit code.
 * There is no flag that supplies an expected plan: only the manifest does. A start without --manifest or --plan-memory
 * does nothing here. */
#pragma once
#include <string>
#include <cstdint>
#include <memory>
#include <vector>

namespace rad {
class KVManager;
struct Config;
struct VramFacts;
struct VramBudget;
struct WeightFootprint;
class Program;
}

/* Takes --plan-memory off the command line (after rad0070's manifest reader has run: it hands --plan-memory on) and arms the
 * check when rad0070 holds an expected plan. 0, or the exit code of a usage fault, which has been printed once. */
int bc_plan_memory_take_flag(int* argc, char*** argv);

/* Records what plan() sized, and started from a measured manifest checks it. Called once, right after its VRAM split resolves, with
 * plan()'s own values. A refused check exits here. */
void bc_plan_memory_note(rad::Config& cfg, const std::vector<rad::VramFacts>& facts, rad::VramBudget& vb,
                         const std::vector<int64_t>& emb_bytes, const std::vector<rad::WeightFootprint>& wfs,
                         int64_t ngram_bytes, int64_t ck_slot, int64_t host_arenas, int64_t kv_one, int64_t ctx,
                         const rad::Program& prog, const std::vector<std::unique_ptr<rad::KVManager>>& kv_probes);
/* The selected helper map removes experts from the engine's runtime weights. */
bool bc_plan_memory_exact_helper_ownership();
/* Optional cap on single-rank helper reservations, in expert payload bytes. */
void bc_plan_memory_helper_cap(int64_t bytes);
/* Publish rank demand only after the rank split, before configuring pools. */
void bc_plan_memory_note_ranks(const std::vector<rad::Config>& rank_cfg, const std::vector<int>& actual_rank_devices);
/* The tokens the final per-rank split caches (0: not known); the rank receipt carries them. */
void bc_plan_memory_propose(const std::string& split, const std::string& reason);
void bc_plan_memory_note_cache(int64_t tokens);

/* After plan(): with --plan-memory, writes the plan and exits (status 0, or 2 when nothing was recorded or FILE cannot be
 * written). Otherwise returns 0 and start-up goes on. */
int bc_plan_memory_done();

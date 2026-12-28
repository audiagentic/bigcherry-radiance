/* bc_moe_remote.h -- BigCherry's extension point for GPU-lane remote whole-expert MoE compute.
 *
 * One engine owns one BcMoeRemoteGeneration (opaque here). The engine opens it through an explicit factory the
 * already-loaded libr3moe plugin exports (BC_MOE_REMOTE_OPEN_SYMBOL, found with dlsym on the plugin's own handle),
 * hands it to every consumer it builds, and closes it before the plugin is unloaded. There is no global plugin
 * registry, no registration by a loader constructor and no thread-local owner: a consumer holds the generation it was
 * given, and a closed or foreign generation refuses every call with BC_MOE_REMOTE_STALE.
 *
 * The one process-wide structure is a slot-keyed table of NON-OWNING generation pointers, written when a generation
 * opens and cleared when it closes. It exists only so code that is given nothing but a build context (an architecture
 * plugin's declare, the planner) can find its engine's generation at init time: bc_moe_remote_lookup(rad_build_slot(ctx)).
 * Nothing on a per-step path takes it.
 *
 * Publication order: open validates the slot span and finds every slot empty, then calls the plugin factory, then
 * publishes the generation into each slot with a compare-and-swap from empty (release); lookup is an acquire load.
 * Close clears the slots (compare-and-swap from this generation) before it calls the plugin's close, so a lookup never
 * returns a generation whose plugin state is being torn down. Every function is exported by the engine binary and bound by
 * the arch plugins at dlopen; a NULL generation means "no remote hand-off" and every query answers it. */
#ifndef BC_MOE_REMOTE_H
#define BC_MOE_REMOTE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Fixed wire layout shared with the plugin's StepTicket, 16 bytes. */
typedef struct BcMoeRemoteTicket {
    uint32_t placement_epoch;
    uint8_t generation_slot;
    uint8_t reserved[3];
    uint64_t ticket_id;
} BcMoeRemoteTicket;

/* Typed refusals (always negative; zero is success). */
enum {
    BC_MOE_REMOTE_OK = 0,
    BC_MOE_REMOTE_REFUSED = -1, /* the plugin or the arguments refused */
    BC_MOE_REMOTE_STALE = -2,   /* the generation is closed: its plugin state is gone */
    BC_MOE_REMOTE_BUSY = -3,    /* a slot of the span is bound already, or the plugin's helper is live */
    BC_MOE_REMOTE_ABSENT = -4   /* the manifest asks for a hand-off and the plugin offers no factory */
};

typedef struct BcMoeRemoteGeneration BcMoeRemoteGeneration;
/* The lookup table covers the engine's instance slots (RAD_MAX_SLOTS); the engine bring-up static_asserts the two agree. */
#define BC_MOE_REMOTE_MAX_SLOTS 32

/* What the engine tells the plugin factory about the generation it is opening. */
typedef struct BcMoeRemoteOpenArgs {
    uint32_t struct_size;
    uint32_t capacity_limit; /* the admission ledger's ceiling: route-slot ring extent plus issue-ahead depth */
    int32_t slot_base;       /* RadBuildCtx::slot_base of the opening engine */
    int32_t ranks;           /* its tensor-parallel width */
} BcMoeRemoteOpenArgs;

/* What the block's experts compute, taken from its declare, for the helper to declare its own from. */
typedef struct BcMoeRemoteExpert {
    double swiglu_limit; /* relu2_limit for ungated MX, otherwise swiglu_limit; 0: none */
    double swiglu_alpha; /* GPT-OSS SwiGLU gain; 0: none */
    double situ_gate_cap, situ_up_cap; /* the situ product's caps; 0: the quantiser's defaults */
    uint32_t flags;      /* 1 swiglu_step, 2 situ, 4 ungated, 8 swiglu_quant */
    uint32_t format;     /* bits: w4 mx rot nl g64 w5 w6 i8 iqr bf16 ggml f32_scale mxfp4 */
} BcMoeRemoteExpert;

/* Filled by the factory. struct_size must equal sizeof(BcMoeRemotePlugin) of the engine's header. `self` is the
 * plugin's state for this generation and the first argument of every callback. */
typedef struct BcMoeRemotePlugin {
    /* The head every table starts with, whatever its size: struct_size, self, close. The engine presets struct_size to
     * its own size before calling the factory; a factory refuses (and allocates nothing) when it differs. */
    uint32_t struct_size;
    void* self;
    /* The generation ends: release everything `self` holds. Called once, after the engine stopped every consumer. */
    void (*close)(void* self);
    /* A layer's runtime slot map (slot_of_expert[e] < 0: expert e is a protected, locally served expert) and what its
     * experts compute. */
    void (*layer_map)(void* self, int layer, int n_expert, const int32_t* slot_of_expert,
                      const BcMoeRemoteExpert* expert);
    /* Whether a helper owns routed expert (layer, expert). */
    int (*owns_expert)(void* self, int layer, int expert);
    /* An inference burst begins (1: the engine loop has a step after being idle) or ends (0: the loop found no
     * step). Called from the engine's host scheduler loop, so it fires whether a pass is recorded or replayed;
     * a helper arms its GPU waits only inside a burst, and its queues drain to empty between bursts. */
    void (*burst)(void* self, int active);
    /* Per-pass stream-ordered ticket setter; returns a negative RAD_E_* on failure. The engine calls this on lane 0
     * before capture/replay with the immutable scheduler-parent admission value its rank thread handed to the Ctx. */
    int (*before_pass)(void* self, int rank, struct BcMoeRemoteTicket ticket, void* stream);
    int (*admit)(void* self, struct BcMoeRemoteTicket* out, int try_only, int world_size);
    int (*bind)(void* self, struct BcMoeRemoteTicket ticket, int64_t scheduler_step);
    int (*cancel)(void* self, struct BcMoeRemoteTicket ticket);
    int (*host_done)(void* self, struct BcMoeRemoteTicket ticket);
    int (*rank_done)(void* self, int rank, struct BcMoeRemoteTicket ticket, void* stream);
    /* A fault stop only: interrupt every blocked wait so each fails now. A clean stop never calls it, and the plugin
     * decides at `close` whether the ledger drained cleanly. */
    void (*fault)(void* self);
    void (*finish_admission)(void* self);
    int (*wait_finished)(void* self, int64_t timeout_ms);
    /* The longest the engine waits for its stepper and the bound parents to finish at stop: the plugin's protocol
     * bound for draining to quiet (its quiesce deadline), so the engine holds no budget of its own. */
    int64_t stop_budget_ms;
    /* The generation's never-reused serial: the engine puts it in every mailbox op it declares, and the op's init binds
     * to exactly this generation (not merely to a numeric group). */
    uint64_t owner;
    /* Immutable per-layer graph admission: NULL means retain every layer. */
    int (*layer_needed)(void* self, int layer);
    /* Optional, after layer_needed (a table that ends there has none). For a layer the plugin does not retain
     * (layer_needed is 0) the name of a read-only op the plugin provides, which the block declares with params owner,
     * layer, M, top_k, expert_base and n_expert, reading the layer's routed expert ids once per pass; NULL: none. */
    const char* (*route_observer)(void* self, int layer);
    /* RUM31: 1 and the request error's text when a helper caused the fault, 0 when none did. */
    int (*fault_reason)(void* self, char* out, size_t n);
} BcMoeRemotePlugin;
typedef int (*BcMoeRemoteOpenFn)(const BcMoeRemoteOpenArgs* args, BcMoeRemotePlugin* out);
#define BC_MOE_REMOTE_OPEN_SYMBOL "bc_moe_remote_plugin_open"

/* Open the engine's generation. With the manifest asking for no hand-off (or a diagnostic mode a production build
 * cannot honour) *out is NULL and the result is BC_MOE_REMOTE_OK: every query then answers "no remote". Otherwise the
 * factory is required (open_with takes it directly, open finds it on the plugin handle; a NULL handle has none).
 * A slot of [slot_base, slot_base+ranks) that is out of range or bound refuses before the factory runs. */
int bc_moe_remote_open(void* plugin_handle, int slot_base, int ranks, uint32_t capacity_limit,
                       BcMoeRemoteGeneration** out);
int bc_moe_remote_open_with(BcMoeRemoteOpenFn factory, int slot_base, int ranks, uint32_t capacity_limit,
                            BcMoeRemoteGeneration** out);
/* Explicit lifecycle: close unbinds the slots and ends the plugin state (idempotent); destroy closes and frees. A closed
 * generation stays allocated until destroy so a stale holder is refused, not dereferenced into freed memory. */
void bc_moe_remote_close(BcMoeRemoteGeneration* g);
void bc_moe_remote_destroy(BcMoeRemoteGeneration* g);
/* The generation bound to an instance slot, or NULL (unclaimed, cleared, out of range). Init-time only. */
BcMoeRemoteGeneration* bc_moe_remote_lookup(int slot);
/* The generation of the instance a builder is declaring for. The shared blocks ask this, so no architecture plugin
 * has to carry it. Declare-time only: a block keeps what it read. */
struct RadBuilder;
BcMoeRemoteGeneration* bc_moe_remote_of_build(struct RadBuilder* b);

/* Runtime step gate: remote transport's typed manifest max_rows (min is zero), captured when the generation opened. */
int bc_moe_remote_wanted(const BcMoeRemoteGeneration* g, int64_t step_rows);
int bc_moe_remote_wanted_upto(const BcMoeRemoteGeneration* g, int64_t max_step_rows);
/* Graph-build only; unknown state conservatively preserves all mailbox ops. */
int bc_moe_remote_layer_needed(const BcMoeRemoteGeneration* g, int layer);
/* Graph-build only: the observer op the plugin names for a layer it does not retain, or NULL. */
const char* bc_moe_remote_route_observer(const BcMoeRemoteGeneration* g, int layer);
/* Diagnostics: always 0 unless the engine is built with BC_MOE_REMOTE_DIAG (patch rad0004). A production build
 * that finds R3_MOE_WORKER_SHADOW or R3_MOE_WORKER_MASK_ONLY set opens no generation and says so. */
int bc_moe_remote_shadow(const BcMoeRemoteGeneration* g);
int bc_moe_remote_mask_only(const BcMoeRemoteGeneration* g);
int bc_moe_remote_diag_build(void);
/* The engine loop calls engine_step for every step it runs and engine_idle when it finds no step; the
 * transitions between the two are forwarded to the plugin's burst callback, once each. */
void bc_moe_remote_engine_step(BcMoeRemoteGeneration* g);
void bc_moe_remote_engine_idle(BcMoeRemoteGeneration* g);
/* Admission is invoked before sched_.step() / prepare_release; try_only is nonblocking for issue_ahead (1: admission
 * closed/full; skip the run-ahead). With no generation the returned ticket is zero and calls are no-ops. */
int bc_moe_remote_admit(BcMoeRemoteGeneration* g, BcMoeRemoteTicket* ticket, int try_only, int world_size);
int bc_moe_remote_bind(BcMoeRemoteGeneration* g, BcMoeRemoteTicket ticket, int64_t scheduler_step);
/* Returns an unused tail reservation; negative when the plugin rejects it (the ledger has faulted). */
int bc_moe_remote_cancel(BcMoeRemoteGeneration* g, BcMoeRemoteTicket ticket);
int bc_moe_remote_host_done(BcMoeRemoteGeneration* g, BcMoeRemoteTicket ticket);
void bc_moe_remote_fault(BcMoeRemoteGeneration* g);
/* 1 and the text in out[n] when a helper caused the engine's fault (RUM31); 0 otherwise. */
int bc_moe_remote_fault_reason(BcMoeRemoteGeneration* g, char* out, size_t n);
int bc_moe_remote_finish_admission(BcMoeRemoteGeneration* g);
int bc_moe_remote_wait_finished(BcMoeRemoteGeneration* g, int64_t timeout_ms);
/* The stop budget the plugin declared (BcMoeRemotePlugin::stop_budget_ms); 0 for no generation. */
int64_t bc_moe_remote_stop_budget_ms(const BcMoeRemoteGeneration* g);
/* The owner serial for the generation's mailbox ops; 0 for no generation or a closed one. */
uint64_t bc_moe_remote_owner(const BcMoeRemoteGeneration* g);
int bc_moe_remote_before_pass(BcMoeRemoteGeneration* g, int rank, BcMoeRemoteTicket ticket, void* stream);
int bc_moe_remote_rank_done(BcMoeRemoteGeneration* g, int rank, BcMoeRemoteTicket ticket, void* stream);
/* Block declare publishes a rank's part of a layer's map here: its experts [expert_base, expert_base + n_expert) of
 * the model's n_model, with slot_of_expert[e] this rank's runtime slot of its expert e (< 0: protected). Tensor-parallel
 * width splits declare the whole range on every rank; expert splits declare one range a rank. The parts are joined into
 * one map in the model's numbering, which the plugin gets once every expert is declared. Returns 0, or -1 (after saying
 * why) for a layout the hand-off cannot serve: the block must then fail its declare. */
int bc_moe_remote_layer_map(BcMoeRemoteGeneration* g, int rank, int layer, int n_model, int expert_base, int n_expert,
                            const int32_t* slot_of_expert, const BcMoeRemoteExpert* expert);
/* Placement (manifest handoff.transport.skip_owned): whether the engine may leave a routed expert unplaced because the
 * helper computes it and nothing local ever reads it. */
/* `expert` is the rank's own expert number. */
int bc_moe_remote_skip_unit(const BcMoeRemoteGeneration* g, int rank, int layer, int expert, int64_t max_step_rows);
#ifdef __cplusplus
}
#endif
#endif /* BC_MOE_REMOTE_H */

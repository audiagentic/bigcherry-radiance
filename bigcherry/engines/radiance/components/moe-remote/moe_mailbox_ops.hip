#include <atomic>
#include <cstdio>
#include "moe_remote_hook.h"
#include "step_ticket_kernel.h"
#include "mailbox_completion.h"
#include "mailbox_inverse_kernel.h"
#include "moe_remote_shm.h"
#include "mailbox_add_rows_grid.h"
#include "rad_abi.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace r3::moe_shm;

#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))

static const RadParamSpec kPublishParams[] = {
    {"owner", RAD_P_INT, RAD_REQUIRED},   /* the owning generation's serial (mailbox_init binds to it) */
    {"layer", RAD_P_INT, RAD_REQUIRED},
    {"M", RAD_P_INT, RAD_REQUIRED},
    {"n", RAD_P_INT, RAD_REQUIRED},
    {"top_k", RAD_P_INT, RAD_REQUIRED},
    {"expert_base", RAD_P_INT, RAD_REQUIRED},
    {"n_expert", RAD_P_INT, RAD_REQUIRED},
    /* 1: the step's helper rows join the engine's fused gather (moe_mailbox_inject), which reads each helper's own plane,
     * so the step never asks for the R3_MOE_WORKER_COMBINE combine; 0: the add merges them and may use it (RAD49) */
    {"fused", RAD_P_INT, RAD_REQUIRED},
    {"bf16_input", RAD_P_INT, 0}, // derived from native expert activation layout
};
static const RadOperandSpec kPublishOperands[] = {
    {"ids", RAD_OPD_INOUT, 0},
    {"ew", RAD_OPD_IN, 0},
    {"x", RAD_OPD_IN, 0},
    {"aq", RAD_OPD_IN, 0},
    {"as", RAD_OPD_IN, 0},
    {"aq_base", RAD_OPD_IN, 0},
};
static const RadParamSpec kAddParams[] = {
    {"owner", RAD_P_INT, RAD_REQUIRED},   /* the owning generation's serial (mailbox_init binds to it) */
    {"M", RAD_P_INT, RAD_REQUIRED},
    {"n", RAD_P_INT, RAD_REQUIRED},
    {"top_k", RAD_P_INT, RAD_REQUIRED},
    {"gate_sigmoid", RAD_P_INT, RAD_REQUIRED},   /* 1: sigmoid of `shared_gate`; 0 (ungated shared expert): the value as is */
};
static const RadOperandSpec kAddOperands[] = {
    {"sorted", RAD_OPD_IN, 0},
    {"down", RAD_OPD_IN, 0},
    {"ew", RAD_OPD_IN, 0},
    {"shared", RAD_OPD_IN, 1},
    {"shared_gate", RAD_OPD_IN, 1},
    {"out", RAD_OPD_OUT, 0},
};
/* RAD49: the consumer's helper rows as extra sorted rows of the engine's fused gather + reducing write. */
static const RadParamSpec kInjectParams[] = {
    {"owner", RAD_P_INT, RAD_REQUIRED},   /* the owning generation's serial (mailbox_init binds to it) */
    {"layer", RAD_P_INT, RAD_REQUIRED},
    {"M", RAD_P_INT, RAD_REQUIRED},
    {"n", RAD_P_INT, RAD_REQUIRED},
    {"top_k", RAD_P_INT, RAD_REQUIRED},
    {"n_expert", RAD_P_INT, RAD_REQUIRED},
};
static const RadOperandSpec kInjectOperands[] = {
    {"sorted", RAD_OPD_INOUT, 0},
    {"down", RAD_OPD_INOUT, 0},
    {"ew", RAD_OPD_INOUT, 0},
    {"eoff", RAD_OPD_IN, 0},
};
#ifdef BC_MOE_REMOTE_DIAG
static const RadParamSpec kMaskRefParams[] = {
    {"owner", RAD_P_INT, RAD_REQUIRED},   /* the owning generation's serial (mailbox_init binds to it) */
    {"M", RAD_P_INT, RAD_REQUIRED},
    {"n", RAD_P_INT, RAD_REQUIRED},
    {"top_k", RAD_P_INT, RAD_REQUIRED},
    {"restore", RAD_P_INT, RAD_REQUIRED},
};
static const RadOperandSpec kMaskRefOperands[] = {
    {"sorted", RAD_OPD_IN, 0},
    {"down", RAD_OPD_INOUT, 0},
};
static const RadParamSpec kShadowParams[] = {
    {"owner", RAD_P_INT, RAD_REQUIRED},   /* the owning generation's serial (mailbox_init binds to it) */
    {"M", RAD_P_INT, RAD_REQUIRED},
    {"n", RAD_P_INT, RAD_REQUIRED},
    {"top_k", RAD_P_INT, RAD_REQUIRED},
};
static const RadOperandSpec kShadowOperands[] = {
    {"sorted", RAD_OPD_IN, 0},
    {"down", RAD_OPD_INOUT, 0},
    {"ew", RAD_OPD_IN, 0},
};
#endif
/* RHP24: the counting-only op of a layer the engine does not hand off (abi/bc_moe_remote.h route_observer). */
static const RadParamSpec kObserveParams[] = {
    {"owner", RAD_P_INT, RAD_REQUIRED},   /* the owning generation's serial (mailbox_init binds to it) */
    {"layer", RAD_P_INT, RAD_REQUIRED},
    {"M", RAD_P_INT, RAD_REQUIRED},
    {"top_k", RAD_P_INT, RAD_REQUIRED},
    {"expert_base", RAD_P_INT, RAD_REQUIRED},
    {"n_expert", RAD_P_INT, RAD_REQUIRED},
};
static const RadOperandSpec kObserveOperands[] = {
    {"ids", RAD_OPD_IN, 0},
};
static const RadOpSchema kSchemas[] = {
    {"moe_route_observe", kObserveParams, NELEM(kObserveParams),
     kObserveOperands, NELEM(kObserveOperands),
     "count a pruned layer's routed experts into the route histogram; reads the ids, writes nothing else"},
    {"moe_mailbox_publish", kPublishParams, NELEM(kPublishParams),
     kPublishOperands, NELEM(kPublishOperands),
     "publish helper-owned MoE routes and activations to the mapped GPU mailbox"},
    {"moe_mailbox_add", kAddParams, NELEM(kAddParams),
     kAddOperands, NELEM(kAddOperands),
     "merge local expert rows (slot order, f32) with the helper per-token weighted row and the shared expert"},
    {"moe_mailbox_inject", kInjectParams, NELEM(kInjectParams),
     kInjectOperands, NELEM(kInjectOperands),
     "on the layer's consumer rank, give each helper row of the step a spare sorted row (and weight 1) of the fused gather"},
#ifdef BC_MOE_REMOTE_DIAG
    {"moe_mailbox_mask_ref", kMaskRefParams, NELEM(kMaskRefParams),
     kMaskRefOperands, NELEM(kMaskRefOperands),
     "capture or restore engine down rows for the mask-only diagnostic"},
    {"moe_mailbox_shadow", kShadowParams, NELEM(kShadowParams),
     kShadowOperands, NELEM(kShadowOperands),
     "compare the helper per-token weighted row against the engine own rows without changing model output"},
#endif
};

__device__ __forceinline__ void store_sys_rel(uint32_t* p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ uint32_t load_sys_acq(const uint32_t* p) {
    return __hip_atomic_load(p, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
/* The slots a step publishes to (RAD49): helper k's slot for this rank, slot_of(k, rank, world); only the layer's consumer
 * rank (consumer_of) publishes, the routes split by which helper owns the expert. */

/* The step's exact activation operand (E4M3 codes + f32 group scales, and the bf16 rows for the host
 * reference) into each staging slot the step publishes to, across the whole grid; the publish kernel that
 * follows on the same stream signals the helpers only after it. Each helper has finished the slot's previous
 * request (the merge waited on it), so the slots are free. Copied 16 bytes a thread. */
__global__ void mailbox_stage_kernel(
    uint8_t* base, uint32_t rank, uint32_t world, const uint8_t* aq, const float* as, const uint16_t* x,
    uint32_t rows, uint32_t hidden, uint32_t stage_bf16) {
    Header* h = reinterpret_cast<Header*>(base);
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t t0 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    /* One staging copy, in helper 0's slot for this rank: every helper's slot for the rank aliases it (init). */
    {
        const uint32_t slot = slot_of(0, rank, world);
        uint8_t* staged_q = base + h->activation_offset[slot] + seg_activation_q_off(h);
        float* staged_s = reinterpret_cast<float*>(
            base + h->activation_offset[slot] + seg_activation_scale_off(h));
        const uint64_t q16 = (uint64_t)rows * hidden / 16u;
        if (stage_bf16 != 2) for (uint64_t i = t0; i < q16; i += stride)
            reinterpret_cast<uint4*>(staged_q)[i] = reinterpret_cast<const uint4*>(aq)[i];
        const uint64_t s_total = (uint64_t)rows * (hidden / kActGroup);
        if (stage_bf16 != 2) for (uint64_t i = t0; i < s_total; i += stride) staged_s[i] = as[i];
        if (stage_bf16) {
            uint16_t* staged_x = reinterpret_cast<uint16_t*>(base + h->activation_offset[slot]);
            const uint64_t x8 = (uint64_t)rows * hidden / 8u;
            for (uint64_t i = t0; i < x8; i += stride)
                reinterpret_cast<uint4*>(staged_x)[i] = reinterpret_cast<const uint4*>(x)[i];
        }
    }
}

/* Four words beyond the chunk-mirror region. The publish op copies the
 * ticket here exactly once; later ops read the per-pass copy, not the
 * overwritable rank cell (AQL tape arguments are immutable across plays). */
using r3::mailbox_completion::published_ticket_offset;

/* The router weights in the dtype the graph declares: f32 (a sigmoid router) or bf16. */
__device__ __forceinline__ float router_weight(const void* ew, uint32_t ew_f32, uint64_t i) {
    return ew_f32 ? static_cast<const float*>(ew)[i] : __uint_as_float((uint32_t)static_cast<const uint16_t*>(ew)[i] << 16);
}

__global__ void mailbox_publish_kernel(
    uint8_t* base, const uint8_t* owner0, const uint8_t* owner1, const R3MoeOwnerBinding* bindings,
    const StepTicket* ticket_cell, ConsumptionStamp* stamps, uint32_t capacity,
    uint32_t* sequence, uint32_t* published, uint32_t rank,
    uint32_t helpers, int32_t* ids, const void* ew, uint32_t ew_f32, uint32_t* heat,
    const uint8_t* aq, const uint8_t* aq_base,
    uint32_t layer, uint32_t rows, uint32_t hidden, uint32_t top_k,
    int32_t expert_base, uint32_t n_expert, uint32_t max_rows,
    uint32_t shadow, uint32_t world,
    const uint8_t* st_aq, const float* st_as, const uint16_t* st_x, uint32_t st_bf16, uint32_t combine,
    uint32_t trace_every) {
    __shared__ const uint8_t* selected_owner;
    // Counted producer scratch, ahead of the optional per-expert heat table.
    extern __shared__ uint32_t step_scratch[];
    uint32_t* step_nr = step_scratch;
    uint32_t* step_seq = step_nr + helpers;
    uint32_t* step_heat = step_seq + helpers;
    __shared__ uint32_t gen;
    /* R3_MOE_WORKER_HISTOGRAM (RHP02): this step's routes are counted in LDS and added to the histogram (pinned host memory)
     * once an expert. This kernel is one block and a rank's steps run in order, so the adds are plain loads and stores. */
    /* step_heat is the optional per-expert tail of the counted LDS allocation. */

    Header* h = reinterpret_cast<Header*>(base);
    /* Every published request takes its immutable epoch/slot from this play's
     * ticket. Later mailbox kernels refer to the Request, not this cell. */
    StepTicket ticket{};
    ConsumptionStamp* stamp = nullptr;
    uint64_t trace_enter = 0;  // thread zero's engine GPU clock; only with trace enabled
    /* One thread validates the ticket, device stamp and owner binding ONCE
     * per pass, before the already-existing block barrier. Other threads
     * neither load the ticket cell nor repeat device-stamp comparisons. */
    if (threadIdx.x == 0) {
        if (trace_every) trace_enter = wall_clock64();
        ticket = *ticket_cell;
        if (!stamps || !capacity) __builtin_trap();
        stamp = stamps + ticket.ticket_id % capacity;
        if (!r3::consumption::owns(*stamp, ticket.ticket_id, ticket.placement_epoch,
                                   ticket.generation_slot)) __builtin_trap();
        selected_owner=r3_moe_select_owner_bitmap(ticket,bindings,owner0,owner1);
        if (!selected_owner) __builtin_trap();
        published[published_ticket_offset(h->slot_count, h->max_rows)+0] = (uint32_t)ticket.ticket_id;
        published[published_ticket_offset(h->slot_count, h->max_rows)+1] = (uint32_t)(ticket.ticket_id >> 32);
        published[published_ticket_offset(h->slot_count, h->max_rows)+2] = ticket.placement_epoch;
        published[published_ticket_offset(h->slot_count, h->max_rows)+3] = ticket.generation_slot;
    }
    if (threadIdx.x < h->slot_count) published[threadIdx.x] = 0;
    if (threadIdx.x == 0) published[h->slot_count] = 0;   /* [slots]: the combine generation */
    __syncthreads();
    const uint8_t* owner=selected_owner;
    if (rows == 0 || rows > max_rows || rows > h->max_rows ||
        layer >= h->layer_count || !load_sys_acq(&h->layer_map_ready[layer])) return;
    /* FULL WIDTH ONCE (RAD49): only the layer's consumer stages, writes routes and publishes; every rank masks the
     * helper-owned routes out of its own GEMMs (the same owner bitmap, the same ids), so the helper rows enter the
     * all-reduce once, from the consumer. */
    const bool consume = consumer_of(layer, world) == rank;

    const int32_t* slot_map = reinterpret_cast<const int32_t*>(
        base + h->regions[v26::index(Region::LayerMap)].offset) + (uint64_t)layer * h->expert_count;
    uint32_t cls = kSmallClasses;                    /* the large lane unless a small class fits the step */
    for (uint32_t c = 0; c < h->small_class_count && c < kSmallClasses; ++c)
        if (rows <= h->small_class_rows[c]) { cls = c; break; }
    const uint32_t scale_cols = hidden / kActGroup;
    const uintptr_t qptr = reinterpret_cast<uintptr_t>(aq);
    const uintptr_t qbase = reinterpret_cast<uintptr_t>(aq_base);
    if (qptr < qbase || ((qptr - qbase) % hidden) != 0) __builtin_trap();

    /* R3_MOE_WORKER_FUSESTAGE: a small step's activation staging (what mailbox_stage_kernel does across a grid) done by
     * this block, ahead of the routes: ~28 KB at a decode step, so a launch and its gap saved in front of every helper
     * request. The system fence below orders these stores before every request's sequence store, as it does the routes'. */
    if (st_aq && consume) {
        const uint32_t slot0 = slot_of(0, rank, world);
        uint8_t* staged_q = base + h->activation_offset[slot0] + seg_activation_q_off(h);
        float* staged_s = reinterpret_cast<float*>(
            base + h->activation_offset[slot0] + seg_activation_scale_off(h));
        if (st_bf16 != 2) for (uint32_t i = threadIdx.x; i < rows * hidden / 16u; i += blockDim.x)
            reinterpret_cast<uint4*>(staged_q)[i] = reinterpret_cast<const uint4*>(st_aq)[i];
        if (st_bf16 != 2) for (uint32_t i = threadIdx.x; i < rows * scale_cols; i += blockDim.x) staged_s[i] = st_as[i];
        if (st_bf16) {
            uint16_t* staged_x = reinterpret_cast<uint16_t*>(base + h->activation_offset[slot0]);
            for (uint32_t i = threadIdx.x; i < rows * hidden / 8u; i += blockDim.x)
                reinterpret_cast<uint4*>(staged_x)[i] = reinterpret_cast<const uint4*>(st_x)[i];
        }
    }

    if (heat) {
        for (uint32_t e = threadIdx.x; e < h->expert_count; e += blockDim.x) step_heat[e] = 0;
        __syncthreads();
    }
    /* One pass over the step's routes for every helper, so the ids and the layer map (host memory) are read once. A route goes
     * to the first helper whose bitmap holds its expert; where the id is masked no later helper publishes it, in shadow mode
     * nothing is masked and every owner does. The per-helper counts are LDS words; route order within a helper's array is not
     * defined (the atomicAdd hands out the positions). Routes, the layer map and ownership are in the model's expert
     * numbering. The consumer publishes every helper-owned route of the step, whichever rank holds the expert (an expert
     * split); a tensor-parallel width split holds them all on every rank, from expert 0. */
    const uint32_t nexp = h->expert_count;
    const size_t own_stride = (h->owner_map_bytes + 7u) / 8u;
    for (uint32_t x = threadIdx.x; x < helpers; x += blockDim.x) step_nr[x] = 0;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < rows * top_k; i += blockDim.x) {
        const int32_t le = ids[i];
        const bool in_range = le >= 0 && (uint32_t)le < nexp;
        /* R3_MOE_WORKER_HISTOGRAM: every route to an expert this rank holds, owned or not, counted once, in LDS
         * (route_role's count_heat: on every rank). */
        if (heat && in_range && (uint32_t)(le - expert_base) < n_expert) atomicAdd(&step_heat[(uint32_t)le], 1u);
        if (!in_range || slot_map[(uint32_t)le] < 0) continue;
        for (uint32_t x = 0; x < helpers; ++x) {
            if (!r3_moe_owner_has(owner + x * own_stride, layer, (uint32_t)le, nexp)) continue;
            const RouteRole role = route_role(consume, true, true, shadow != 0u);   /* an owned route's role */
            if (role.publish) {
                Route* route = reinterpret_cast<Route*>(base + h->route_offset[slot_of(x, rank, world)]);
                const uint32_t p = atomicAdd(&step_nr[x], 1u);
                route[p] = make_route(i / top_k, (uint32_t)le, router_weight(ew, ew_f32, i), i % top_k);
            }
            if (role.mask_local) { ids[i] = -1; break; }
        }
    }
    __syncthreads();
    if (heat)   /* the loop's last barrier ordered every LDS count before this */
        for (uint32_t e = threadIdx.x; e < h->expert_count; e += blockDim.x)
            if (const uint32_t c = step_heat[e]) {
                uint32_t* p = heat + (size_t)layer * h->expert_count + e;
                __hip_atomic_store(p, __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + c,
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }

    /* Every helper's sequence, and R3_MOE_WORKER_COMBINE's decision, before any request is released: helper 0 finds the
     * generation in its own Request and the other helpers' lane/seq in combine, so no side polls for them. */
    if (threadIdx.x == 0) {
        gen = 0;
        for (uint32_t k = 0; k < helpers; ++k) {
            step_seq[k] = 0;
            if (!step_nr[k]) continue;
            const uint32_t s = atomicAdd(sequence + lane_of(slot_of(k, rank, world), cls, h->slot_count), 1u) + 1u;
            if (s == 0) __builtin_trap();
            step_seq[k] = s;
        }
        /* One device-scope add for every request this pass publishes, before any is released (L2, no link trip).
         * Ordered before this parent's seal by the stream; the seal checks consumed <= published. */
        uint32_t requests = 0;
        for (uint32_t k = 0; k < helpers; ++k) requests += step_seq[k] != 0u;
        if (requests)
            (void)__hip_atomic_fetch_add(&stamp->published_count, requests, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        /* helper 0 combines, so it needs a request of its own, and at least one other helper must have one */
        bool others = false;
        for (uint32_t k = 1; k < helpers; ++k) others |= step_nr[k] != 0u;
        CombineSignal& cs = h->combine[rank];   /* this rank's own: it is the only engine writer */
        if (combine_shape_wanted(combine != 0u, helpers, cls, step_nr[0] != 0u, others) &&
            load_sys_acq(&cs.enabled) && rows >= cs.min_rows) {
            uint32_t g = cs.request + 1u;
            if (g == 0) g = 1;
            for (uint32_t k = 0; k < helpers; ++k) {
                cs.lane[k] = lane_of(slot_of(k, rank, world), cls, h->slot_count);
                cs.seq[k] = step_seq[k];
            }
            cs.rows = rows;
            cs.request = g;
            gen = g;
        }
    }
    __syncthreads();

    /* Every helper's header, then ONE system fence, then the sequence words. The fence is the release for all of them: it
     * orders the staged activation, the routes, combine and every header before any of the relaxed stores after it. A release
     * store each would wait for the link again behind the one before it. Every wave wrote some of those, so thread 0 stores
     * only once all of them have passed their fence. */
    Request* ring = reinterpret_cast<Request*>(base + h->regions[v26::index(Region::Requests)].offset);
    if (threadIdx.x == 0)
        for (uint32_t k = 0; k < helpers; ++k) {
            if (!step_nr[k]) continue;
            const uint32_t slot = slot_of(k, rank, world);
            const uint32_t lane = lane_of(slot, cls, h->slot_count);
            const uint32_t seq = step_seq[k];
            Request* q = ring + lane * kLaneSlots + ((seq - 1u) % kLaneSlots);
            q->completion_sequence = 0;
            q->completion_epoch = 0;
            q->completion_slot = 0;
            q->consumer = rank;
            q->generation_slot = ticket.generation_slot;
            q->placement_epoch = ticket.placement_epoch;
            q->status = 0;
            q->layer = layer;
            q->slot = slot;
            q->world = world;
            q->rows = rows;
            q->hidden = hidden;
            q->route_count = step_nr[k];
            q->row_base = (uint32_t)((qptr - qbase) / hidden);
            q->route_offset = h->route_offset[slot];
            q->activation_offset = h->activation_offset[slot];
            q->activation_q_offset = h->activation_offset[slot] + seg_activation_q_off(h);
            q->activation_s_offset =
                h->activation_offset[slot] + seg_activation_scale_off(h);
            q->activation_stride = hidden * (uint32_t)sizeof(uint16_t);
            q->activation_q_stride = hidden;
            q->activation_s_stride = scale_cols * (uint32_t)sizeof(float);
            q->result_offset = h->result_offset[slot];
            q->result_stride = hidden * (uint32_t)sizeof(uint16_t);
            q->helper = k;
            q->lane = lane;
            q->lane_slot = (seq - 1u) % kLaneSlots;
            q->reserved = 0;
            q->sequence = seq;
            if (trace_every && seq % trace_every == 0) {
                q->mailbox_trace[0] = trace_enter;   // start of publish kernel
                for (unsigned t = 1; t < 6; ++t) q->mailbox_trace[t] = 0;
            }
            q->trace[0] = wall_clock64();
            q->trace[1] = 0;
            q->trace[2] = 0;
            q->trace[3] = 0;
            q->trace[4] = 0;
            q->stage_trace[0] = 0; q->stage_trace[1] = 0; q->stage_trace[2] = 0;   /* RAD40 */
            q->combine_generation = k == 0 ? gen : 0u;
        }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0)
        for (uint32_t k = 0; k < helpers; ++k) {
            if (!step_nr[k]) continue;
            const uint32_t slot = slot_of(k, rank, world);
            const uint32_t lane = lane_of(slot, cls, h->slot_count);
            const uint32_t seq = step_seq[k];
            // After the activation/route writes, immediately before the fenced requests' sequence stores.
            if (trace_every && seq % trace_every == 0)
                ring[lane * kLaneSlots + ((seq - 1u) % kLaneSlots)].mailbox_trace[1] = wall_clock64();
            __hip_atomic_store(&h->lane[lane].request_sequence, seq, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            published[slot] = 1u + cls;   /* 0: nothing published to this slot; else 1 + the lane class */
        }
    __syncthreads();

    if (threadIdx.x == 0 && gen) published[h->slot_count] = gen;   /* the merge of this step waits for combine.done */
}

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    return __uint_as_float((uint32_t)v << 16);
}

__device__ __forceinline__ float f16_to_f32(uint16_t v) {
    _Float16 h;
    __builtin_memcpy(&h, &v, 2);
    return (float)h;
}
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

/* The request a slot carries this step, or null when the step published nothing to it. */
__device__ __forceinline__ const Request* slot_request(
    uint8_t* base, const uint32_t* sequence, const uint32_t* published, uint32_t slot) {
    if (!published[slot]) return nullptr;
    Header* h = reinterpret_cast<Header*>(base);
    const uint32_t lane = lane_of(slot, published[slot] - 1u, h->slot_count);
    const uint32_t seq = sequence[lane];
    const Request* ring = reinterpret_cast<const Request*>(base + h->regions[v26::index(Region::Requests)].offset);
    return ring + lane * kLaneSlots + ((seq - 1u) % kLaneSlots);
}

/* Wait for this step's helpers (exactly their published sequences) and, on a combined step, for combine.done; stamp the
 * R3_MOE_WORKER_TRACE completion times. One thread. */
__device__ void mailbox_wait_helpers(uint8_t* base, const uint32_t* sequence, const uint32_t* published, uint32_t rank,
                                     uint32_t world, uint32_t helpers, Request** traced, uint64_t* seen_at,
                                     uint32_t trace_every) {
    Header* h = reinterpret_cast<Header*>(base);
    const uint64_t entered = wall_clock64();   /* R3_MOE_WORKER_TRACE: engine clock */
    /* R3_MOE_WORKER_COMBINE: the combiner publishes done only after every combined helper's done word, so the loop below then
     * finds them already there. */
    uint64_t combine_wait_start = 0, combine_wait_ticks = 0;
    if (const uint32_t g = published[h->slot_count]) {
        if (trace_every) combine_wait_start = wall_clock64();
        unsigned long long spins = 0;
        while (load_sys_acq(&h->combine[rank].done) != g) {
            if (load_sys_acq(&h->helper_fault)) __builtin_trap();
            __builtin_amdgcn_s_sleep(2);
            if (++spins > 4000000000ULL) __builtin_trap();
        }
        if (trace_every) combine_wait_ticks = wall_clock64() - combine_wait_start;
    }
    // Scratch is per-launch LDS sized for the validated helper count.
    // Thread zero owns it; no extra global-memory trace writes inside the wait.
    for (uint32_t k = 0; k < helpers; ++k) { traced[k] = nullptr; seen_at[k] = 0; }
    for (uint32_t k = 0; k < helpers && k < helpers; ++k) {
        const uint32_t slot = slot_of(k, rank, world);
        if (!published[slot]) continue;
        const uint32_t lane = lane_of(slot, published[slot] - 1u, h->slot_count);
        const uint32_t seq = sequence[lane];
        unsigned long long spins = 0;
        /* Exactly this request's generation: one request is in flight a lane, so the helper's done word
         * reaches seq and no further before the engine's next publish. */
        while (load_sys_acq(&h->lane[lane].done_sequence) != seq) {
            if (load_sys_acq(&h->helper_fault)) __builtin_trap();   /* a helper stopped: fail now, not hang */
            __builtin_amdgcn_s_sleep(2);
            if (++spins > 4000000000ULL) __builtin_trap();
        }
        /* Keep the completion time in a register: a store to mapped host memory inside the loop would be counted in the
         * second helper's wait. Both are written once the last wait is over. */
        seen_at[k] = wall_clock64();
        traced[k] = reinterpret_cast<Request*>(base + h->regions[v26::index(Region::Requests)].offset) + lane * kLaneSlots + ((seq - 1u) % kLaneSlots);
        /* The existing system acquire proves exactly this helper sequence.
         * Request epoch/slot/sequence are the engine's own words; route-mark
         * has already validated them on the ordered stream before any add or
         * shadow result read. Do not reread them in this hot wait. */
        if (traced[k]->status != 0) __builtin_trap();
    }
    for (uint32_t k = 0; k < helpers && k < helpers; ++k) {
        if (!traced[k]) continue;
        traced[k]->trace[1] = entered;
        traced[k]->trace[2] = seen_at[k];
        if (trace_every && traced[k]->sequence % trace_every == 0) {
            traced[k]->mailbox_trace[2] = wall_clock64();  // after wait bookkeeping
            traced[k]->mailbox_trace[5] = combine_wait_ticks;
        }
    }
}

/* Before the add: wait for the helpers -- except on a combined step, whose add kernel waits chunk by chunk (RAD42) and whose
 * full wait follows the add (mailbox_add_tail_wait_kernel). */
__global__ void mailbox_add_wait_kernel(
    uint8_t* base, const uint32_t* sequence, const uint32_t* published, uint32_t rank, uint32_t world,
    uint32_t helpers, uint32_t trace_every) {
    if (blockIdx.x || threadIdx.x) return;
    auto* h = reinterpret_cast<Header*>(base);
    if (published[h->slot_count]) return;
    extern __shared__ uint64_t scratch[];
    auto** traced = reinterpret_cast<Request**>(scratch + helpers);
    mailbox_wait_helpers(base, sequence, published, rank, world, helpers, traced, scratch, trace_every);
}

/* A combined step's full wait: combine.done and every helper's done word, after the add (so no request slot is reused
 * early) or before the shadow comparison (which reads every helper's own plane). */
__global__ void mailbox_add_tail_wait_kernel(
    uint8_t* base, const uint32_t* sequence, const uint32_t* published, uint32_t rank, uint32_t world,
    uint32_t helpers, uint32_t trace_every) {
    if (blockIdx.x || threadIdx.x) return;
    auto* h = reinterpret_cast<Header*>(base);
    if (!published[h->slot_count]) return;
    extern __shared__ uint64_t scratch[];
    auto** traced = reinterpret_cast<Request**>(scratch + helpers);
    mailbox_wait_helpers(base, sequence, published, rank, world, helpers, traced, scratch, trace_every);
}

#ifdef BC_MOE_REMOTE_DIAG
__global__ void mailbox_mask_ref_kernel(
    uint16_t* mask_ref, const int32_t* sorted, uint16_t* down,
    uint32_t slots, uint32_t hidden, uint32_t restore) {
    const uint32_t row = blockIdx.x;
    if (row >= slots) return;
    const int32_t flat = sorted[row];
    if (flat < 0 || (uint32_t)flat >= slots) return;
    for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
        uint16_t* ref = mask_ref + (uint64_t)(uint32_t)flat * hidden + col;
        uint16_t* local = down + (uint64_t)row * hidden + col;
        if (restore) *local = *ref;
        else *ref = *local;
    }
}
#endif

/* Per-step maps the merge and shadow kernels read instead of scanning the step: rmask[flat] is 1 + the
 * slot index k of the helper that computed the slot (0 when none; checked against the router's weight),
 * inv[flat] is the engine's sorted row for a slot it computed locally (-1 otherwise). Linear in the step,
 * so a 4096-row prefill step costs the same per row as a decode step. */
__device__ __forceinline__ void route_mark_body(
    uint8_t* base, const uint32_t* sequence,
    const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const void* ew, uint32_t ew_f32, uint32_t* rmask, uint32_t rows, uint32_t hidden, uint32_t top_k) {
    Header* h = reinterpret_cast<Header*>(base);
    /* The four immutable ticket words are L2-resident from publish, and
     * independent threads can decode them. No per-block LDS exchange/barrier.
     * This is the only Request identity gate before all add/shadow reads. */
    StepTicket ticket{};
    if (!r3::mailbox_completion::pass_ticket(published, published_ticket_offset(h->slot_count, h->max_rows), &ticket)) __builtin_trap();
    /* A decode or verify step runs this in one block, and each helper's checks (done word, status, Request identity: host-memory reads, a
     * link round trip each) and route loop are independent of the others': a group of 64 threads takes one helper, so a layer pays one
     * helper's round trips and not one a helper in sequence (measured 18 -> 9.5 us at three helpers). The checks and the rmask CAS are
     * the same either way; a larger grid, one helper, or a block too small for a group a helper keeps the one loop over all threads. */
    const bool by_group = gridDim.x == 1u && helpers >= 2u && blockDim.x >= 64u * helpers;
    const uint32_t kfirst = by_group ? threadIdx.x / 64u : 0u;
    const uint32_t kstep = by_group ? helpers : 1u;   /* grouped: a thread serves only its own helper */
    const uint32_t jfirst = by_group ? threadIdx.x % 64u : blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t jstep = by_group ? 64u : gridDim.x * blockDim.x;
    for (uint32_t k = kfirst; k < helpers; k += kstep) {
        const uint32_t slot = slot_of(k, rank, world);
        const Request* q = slot_request(base, sequence, published, slot);
        if (!q) continue;
        const uint32_t lane = lane_of(slot, published[slot] - 1u, h->slot_count);
        /* The routes are the engine's own, so marking them needs no helper to be done. Outside a combined step the wait
         * kernel has seen every helper finish, which is checked here; a combined step's helpers may still be writing
         * (RAD42), and its tail wait checks them after the add. */
        const bool chunked = published[h->slot_count] != 0u;
        if (!chunked && (load_sys_acq(&h->lane[lane].done_sequence) != sequence[lane] || q->status != 0))
            __builtin_trap();
        /* publish wrote rank/rows/hidden/layer, with the layer already
         * range-checked. They are engine-owned, immutable until retirement.
         * Only the sequence/epoch/slot must be revalidated at the consumer. */
        if (!r3::mailbox_completion::matches_request(ticket, sequence[lane], *q) ||
            q->route_count == 0 || q->route_count > rows * top_k)
            __builtin_trap();
        const Route* route = reinterpret_cast<const Route*>(base + q->route_offset);
        for (uint32_t j = jfirst; j < q->route_count; j += jstep) {
            const Route r = route[j];
            if ((uint32_t)r.token >= rows || r.slot >= top_k) __builtin_trap();
            const uint32_t flat = (uint32_t)r.token * top_k + r.slot;
            /* Publish generated this Route from the ticket-selected bitmap;
             * route-mark only checks its identity and router-weight integrity. */
            if (__float_as_uint(r.weight) != __float_as_uint(router_weight(ew, ew_f32, flat))) __builtin_trap();
            if (atomicCAS(rmask + flat, 0u, k + 1u) != 0u) __builtin_trap();   /* two routes for one slot */
        }
    }
}

__global__ void mailbox_route_mark_kernel(
    uint8_t* base, const uint32_t* sequence,
    const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const void* ew, uint32_t ew_f32, uint32_t* rmask, uint32_t rows, uint32_t hidden, uint32_t top_k) {
    route_mark_body(base, sequence, published, rank, world, helpers, ew, ew_f32, rmask, rows, hidden, top_k);
}

/* The fused gather's whole preparation in ONE block, one dispatch (RHP25: an ordered dispatch costs about 3 us of chain gap
 * whatever it does, and a layer paid it four times here, plus a memset): the helpers' wait (thread 0, as
 * mailbox_add_wait_kernel), the rmask clear (was a memset dispatch), the route mark (route_mark_body: the one block's threads
 * stride the routes) and the injection counter's start (was mailbox_inject_init_kernel, the first spare sorted row: the
 * scatter's live count, eoff[n_expert]; every row past it is -1). The order inside is the order of the dispatches it replaces,
 * each step behind a block barrier, and a block-wide acquire fence after the wait stands in for the kernel boundary the
 * helpers' rows used to be read after. A fused step has at most 1 + max_spec rows, so one block strides all of its slots. */
__global__ void mailbox_inject_prepare_kernel(
    uint8_t* base, const uint32_t* sequence, const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    uint32_t trace_every, const void* ew, uint32_t ew_f32, uint32_t* rmask, uint32_t rows, uint32_t hidden, uint32_t top_k,
    uint32_t* next, const int32_t* eoff, uint32_t n_expert, uint32_t slots) {
    auto* h = reinterpret_cast<Header*>(base);
    extern __shared__ uint64_t scratch[];
    if (threadIdx.x == 0 && !published[h->slot_count]) {
        auto** traced = reinterpret_cast<Request**>(scratch + helpers);
        mailbox_wait_helpers(base, sequence, published, rank, world, helpers, traced, scratch, trace_every);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    for (uint32_t j = threadIdx.x; j < rows * top_k; j += blockDim.x) rmask[j] = 0u;
    __syncthreads();
    route_mark_body(base, sequence, published, rank, world, helpers, ew, ew_f32, rmask, rows, hidden, top_k);
    if (threadIdx.x == 0) {
        const int32_t live = eoff[n_expert];
        if (live < 0) __builtin_trap();
        /* The fused step's publish never asks for the combine (its `fused` param), so no combine generation is live and the
         * wait has seen every helper finish; a generation here means the publish and the merge disagree. */
        if (published[slots] != 0u) __builtin_trap();
        *next = (uint32_t)live;
    }
}


/* The add's preparation for a decode-sized step in ONE dispatch, as mailbox_inject_prepare_kernel is for the fused gather:
 * the helpers' wait (not on a combined step, whose add waits chunk by chunk), the rmask and inverse-map clears, the route
 * mark and the inverse map, in the order of the five dispatches it replaces. One block strides every slot, so only a step
 * of at most kAddPrepareMaxSlots takes it. */
constexpr uint32_t kAddPrepareMaxSlots = 256u;
__global__ void mailbox_add_prepare_kernel(
    uint8_t* base, const uint32_t* sequence, const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    uint32_t trace_every, const void* ew, uint32_t ew_f32, uint32_t* rmask, uint32_t rows, uint32_t hidden, uint32_t top_k,
    const int32_t* sorted, int32_t* inv) {
    auto* h = reinterpret_cast<Header*>(base);
    extern __shared__ uint64_t scratch[];
    if (threadIdx.x == 0 && !published[h->slot_count]) {
        auto** traced = reinterpret_cast<Request**>(scratch + helpers);
        mailbox_wait_helpers(base, sequence, published, rank, world, helpers, traced, scratch, trace_every);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const uint32_t slots = rows * top_k;
    for (uint32_t j = threadIdx.x; j < slots; j += blockDim.x) { rmask[j] = 0u; inv[j] = -1; }
    __syncthreads();
    route_mark_body(base, sequence, published, rank, world, helpers, ew, ew_f32, rmask, rows, hidden, top_k);
    for (uint32_t i = threadIdx.x; i < slots; i += blockDim.x) {
        const int32_t flat = sorted[i];
        if (flat >= 0 && (uint32_t)flat < slots) inv[flat] = (int32_t)i;
    }
}

/* Stream-ordered identity gate: launch_maps runs mailbox_route_mark_kernel
 * first and verifies each engine-owned Request's sequence/epoch/slot against
 * the immutable pass ticket. No second per-token (or per-route) mapped-host
 * read is added here. On a combined step chunks may be read before the final
 * helper done_sequence; the ordered tail wait validates completion afterward,
 * and finish must follow both this kernel and that tail wait. */
/* Each helper returns ONE row a token: the router-weighted sum of that token's experts it computed, in slot
 * order with an f32 accumulator, narrowed once to bf16. The merge adds each helper's row to the token's
 * locally computed slots (f32, slot order) and the shared expert. Mask-only mode 1 merges the engine's own
 * captured rows for the helper's slots instead (the exact control); mode 2 merges the helpers' rows on the
 * late-publish schedule. */
/* Grid (rows, chunks): block (token, y) takes the columns y * blockDim + t + i * blockDim * chunks, so every output column is
 * computed by the same code in the same order whatever `chunks` is (1 reproduces the one-block-a-token form bit for bit). A decode
 * or verify step has one to a few blocks; split by column they cover the card instead of one compute unit a token
 * (add_rows_chunks, mailbox_add_rows_grid.h; measured 33-52 us -> 8-14 us at one row). */
__global__ void mailbox_add_rows_kernel(
    uint8_t* base, const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const int32_t* inv, const uint32_t* rmask, const uint16_t* down, const void* ew, uint32_t ew_f32,
    const uint16_t* shared, const uint16_t* shared_gate, uint32_t gate_sigmoid, uint16_t* out,
    const uint16_t* mask_ref, uint32_t mask_only,
    uint32_t rows, uint32_t hidden, uint32_t top_k) {
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    Header* h = reinterpret_cast<Header*>(base);
    const uint32_t combined = published[h->slot_count];   /* R3_MOE_WORKER_COMBINE generation, 0 when not combined */
    __shared__ int32_t local_index[kMaxTopK];
    __shared__ uint8_t remote_slot[kMaxTopK];
    extern __shared__ uint32_t from[];
    __shared__ uint32_t use_combined;
    const uint16_t* combined_row = reinterpret_cast<const uint16_t*>(base + h->result_offset[combine_index(rank, h->slot_count)]) +
                                   (uint64_t)token * hidden;
    if (threadIdx.x == 0) {
        bool live = false;
        for (uint32_t k = 0; k < helpers; ++k) live |= published[slot_of(k, rank, world)] != 0u;
        for (uint32_t k = 0; k < helpers; ++k) from[k] = 0;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            local_index[slot] = inv[flat];
            const uint32_t m = live ? rmask[flat] : 0u;
            remote_slot[slot] = (uint8_t)m;
            if (m) from[m - 1u] = 1;
            if (mask_only && m && local_index[slot] >= 0) __builtin_trap();
        }
        /* R3_MOE_WORKER_COMBINE: the combined row is fp16; a row the combiner could not hold in fp16 range carries
         * kCombineFallback in its first element and is read from the helpers' own planes instead (worker_combine.h). */
        bool any = false;
        for (uint32_t k = 0; k < helpers && k < helpers; ++k) any |= from[k] != 0u;
        const CombineChunkWait wait = combine_chunk_wait(combined != 0u, token, any);
        if (wait != CombineChunkWait::None) {   /* RAD42: this token's chunk is combined (so every helper's rows of it are written too) */
            /* Only a chunk's first block polls the host word (over the engine's link, gently), whatever its own token's
             * routing, and mirrors it into device memory, where the chunk's routed blocks wait (combine_chunk_wait). A
             * chunk's first block has the lowest index of the chunk, so it is dispatched before any of them. */
            const uint32_t c = token / kCombineChunkRows;
            uint32_t* mirror = const_cast<uint32_t*>(published) + h->slot_count + 1u + c;
            unsigned long long spins = 0;
            if (wait == CombineChunkWait::Poll) {
                while (load_sys_acq(&h->chunks[rank].done[c]) != combined) {
                    if (load_sys_acq(&h->helper_fault)) __builtin_trap();
                    __builtin_amdgcn_s_sleep(8);
                    if (++spins > 4000000000ULL) __builtin_trap();
                }
                __hip_atomic_store(mirror, combined, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                while (__hip_atomic_load(mirror, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != combined) {
                    __builtin_amdgcn_s_sleep(8);
                    if (++spins > 4000000000ULL) __builtin_trap();
                }
            }
        }
        use_combined = combined && any &&
                       __builtin_nontemporal_load(combined_row) != kCombineFallback;
    }
    __syncthreads();

    float gate = 0.0f;
    if (shared) {
        const float v = bf16_to_f32(shared_gate[token]);
        gate = gate_sigmoid ? 1.0f / (1.0f + __expf(-v)) : v;   /* ungated: the plane holds the factor itself */
    }
    for (uint32_t col = blockIdx.y * blockDim.x + threadIdx.x; col < hidden; col += blockDim.x * gridDim.y) {
        float acc = 0.0f;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            const uint16_t* src = nullptr;
            if (remote_slot[slot]) {
                if (mask_only == 1u) src = mask_ref + (uint64_t)flat * hidden;
            } else if (local_index[slot] >= 0) {
                src = down + (uint64_t)(uint32_t)local_index[slot] * hidden;
            }
            /* fmaf as the engine's f32 gather does; a bf16 x bf16 product is exact in f32, so the bits do not change there */
            if (src) acc = fmaf(router_weight(ew, ew_f32, flat), bf16_to_f32(src[col]), acc);
        }
        /* Host-mapped and rewritten every request by the helpers: read past the caches. */
        if (use_combined) {
            acc += f16_to_f32(__builtin_nontemporal_load(combined_row + col));
        } else if (mask_only != 1u)
            for (uint32_t k = 0; k < helpers; ++k) {
                if (!from[k]) continue;
                const uint32_t slot = slot_of(k, rank, world);
                const uint16_t* result = reinterpret_cast<const uint16_t*>(
                    base + h->result_offset[slot]) + (uint64_t)token * hidden;
                acc += bf16_to_f32(__builtin_nontemporal_load(result + col));
            }
        const uint16_t gathered = f32_to_bf16_rn(acc);
        if (!shared) {
            out[(uint64_t)token * hidden + col] = gathered;
            continue;
        }
        const uint16_t part = f32_to_bf16_rn(
            bf16_to_f32(shared[(uint64_t)token * hidden + col]) * gate);
        out[(uint64_t)token * hidden + col] =
            f32_to_bf16_rn(bf16_to_f32(part) + bf16_to_f32(gathered));
    }
}

/* One block a token. For each helper with a row of this token: its injection slot (inject_slot, the first slot of the token
 * whose route it computed, which the local sort left unclaimed), a spare sorted row past the live count, the helper's bf16
 * row copied into that row of the down rows, the slot recorded in `sorted` and its weight set to 1. The fused gather then
 * sums it with the token's local slots in slot order. Only the layer's consumer rank published requests for the layer, so
 * the other ranks find nothing live and inject nothing (a live slot on another rank traps: it would sum a helper row twice),
 * and the reduction holds each helper row once. The rows are read from each helper's own plane, never the combined fp16 plane (a bf16 row is exact; an fp16
 * sum is not). */
__global__ void mailbox_inject_kernel(
    uint8_t* base, const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers, uint32_t consumer,
    const uint32_t* rmask, int32_t* sorted, uint16_t* down, void* ew, uint32_t ew_f32, uint32_t* next,
    uint32_t rows, uint32_t hidden, uint32_t top_k) {
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    Header* h = reinterpret_cast<Header*>(base);
    extern __shared__ uint32_t row_of[];
    __shared__ uint32_t any;
    if (threadIdx.x == 0) {
        any = 0;
        bool live = false;
        for (uint32_t k = 0; k < helpers; ++k) live |= published[slot_of(k, rank, world)] != 0u;
        if (live && consumer != rank) __builtin_trap();
        for (uint32_t k = 0; k < helpers; ++k) row_of[k] = UINT32_MAX;
        const uint32_t cap = rows * top_k;
        for (uint32_t k = 0; live && k < helpers && k < helpers; ++k) {
            const int32_t s = inject_slot(rmask + (uint64_t)token * top_k, top_k, k);
            if (s < 0) continue;
            const uint32_t p = atomicAdd(next, 1u);
            if (p >= cap) __builtin_trap();   /* every injected slot is a masked one, so a spare row always exists */
            const uint32_t flat = token * top_k + (uint32_t)s;
            sorted[p] = (int32_t)flat;
            if (ew_f32) static_cast<float*>(ew)[flat] = 1.0f;
            else static_cast<uint16_t*>(ew)[flat] = kInjectWeightBf16;
            row_of[k] = p;
            any = 1;
        }
    }
    __syncthreads();
    if (!any) return;
    for (uint32_t k = 0; k < helpers && k < helpers; ++k) {
        if (row_of[k] == UINT32_MAX) continue;
        const uint16_t* src = reinterpret_cast<const uint16_t*>(
            base + h->result_offset[slot_of(k, rank, world)]) + (uint64_t)token * hidden;
        uint16_t* dst = down + (uint64_t)row_of[k] * hidden;
        for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x)   /* host-mapped, rewritten every request */
            dst[col] = __builtin_nontemporal_load(src + col);
    }
}

#ifdef BC_MOE_REMOTE_DIAG
/* Shadow: the engine computed every slot locally; compare, per token with helper routes, the sum of the
 * helpers' returned rows with the same weighted sum over the engine's own rows for those slots. */
__global__ void mailbox_shadow_rows_kernel(
    uint8_t* base, const uint32_t* sequence, const uint32_t* published, uint32_t rank, uint32_t world, uint32_t helpers,
    const int32_t* inv, const uint32_t* rmask, const uint16_t* down, const void* ew, uint32_t ew_f32,
    uint32_t rows, uint32_t hidden, uint32_t top_k,
    R3MoeShadowLayerStats* stats, R3MoeShadowFirst* first) {
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    Header* h = reinterpret_cast<Header*>(base);
    const Request* q = nullptr;
    for (uint32_t k = 0; k < helpers && !q; ++k) q = slot_request(base, sequence, published, slot_of(k, rank, world));
    if (!q || q->layer >= h->layer_count) return;
    __shared__ uint32_t any;
    __shared__ uint32_t missing;
    extern __shared__ uint32_t from[];
    if (threadIdx.x == 0) {
        any = 0; missing = 0;
        for (uint32_t k = 0; k < helpers; ++k) from[k] = 0;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            if (!rmask[flat]) continue;
            any = 1;
            from[rmask[flat] - 1u] = 1;
            if (inv[flat] < 0) missing = 1;
        }
    }
    __syncthreads();
    if (!any) return;
    R3MoeShadowLayerStats* st = stats + q->layer;
    if (missing) {
        if (threadIdx.x == 0) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&st->rows), 1ull);
            atomicAdd(&st->bad_rows, 1u);
        }
        return;
    }
    __shared__ float sa[256], sd2[256], sr2[256], sm[256];
    __shared__ float lref[4], lhelp[4];
    float a = 0.0f, d2 = 0.0f, r2 = 0.0f, m = 0.0f;
    for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
        float ref = 0.0f;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t flat = token * top_k + slot;
            if (!rmask[flat]) continue;
            ref = fmaf(router_weight(ew, ew_f32, flat), bf16_to_f32(down[(uint64_t)(uint32_t)inv[flat] * hidden + col]), ref);
        }
        ref = bf16_to_f32(f32_to_bf16_rn(ref));
        float hv = 0.0f;
        for (uint32_t k = 0; k < helpers; ++k) {
            if (!from[k]) continue;
            const uint32_t slot = slot_of(k, rank, world);
            hv += bf16_to_f32(reinterpret_cast<const uint16_t*>(
                base + h->result_offset[slot])[(uint64_t)token * hidden + col]);
        }
        if (col < 4) { lref[col] = ref; lhelp[col] = hv; }
        const float d = ref - hv;
        a += fabsf(d); d2 += d * d; r2 += ref * ref; m = fmaxf(m, fabsf(d));
    }
    sa[threadIdx.x] = a; sd2[threadIdx.x] = d2; sr2[threadIdx.x] = r2; sm[threadIdx.x] = m;
    __syncthreads();
    for (uint32_t stride = blockDim.x / 2; stride; stride >>= 1) {
        if (threadIdx.x < stride) {
            sa[threadIdx.x] += sa[threadIdx.x + stride];
            sd2[threadIdx.x] += sd2[threadIdx.x + stride];
            sr2[threadIdx.x] += sr2[threadIdx.x + stride];
            sm[threadIdx.x] = fmaxf(sm[threadIdx.x], sm[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float rel = sqrtf(sd2[0] / fmaxf(sr2[0], 1.0e-30f));
        atomicAdd(reinterpret_cast<unsigned long long*>(&st->rows), 1ull);
        atomicAdd(reinterpret_cast<unsigned long long*>(&st->elems), (unsigned long long)hidden);
        atomicAdd(&st->sum_abs, sa[0]);
        atomicAdd(&st->diff2, sd2[0]);
        atomicAdd(&st->ref2, sr2[0]);
        atomicMax(&st->max_abs_bits, __float_as_uint(sm[0]));
        if (!isfinite(rel) || rel >= 2.0e-3f) {
            atomicAdd(&st->bad_rows, 1u);
            R3MoeShadowFirst* f = first + q->layer;
            if (atomicCAS(&f->claimed, 0u, 1u) == 0u) {
                f->layer = q->layer; f->rank = q->consumer; f->row_base = q->row_base;
                f->token = (int32_t)token; f->slot = 0xffffu; f->expert = -1;
                f->rel_l2 = rel; f->max_abs = sm[0];
                for (uint32_t i = 0; i < 4; ++i) { f->local[i] = lref[i]; f->helper[i] = lhelp[i]; }
            }
        }
    }
}
#endif

/* Finish follows route-mark (engine Request identity check), noncombined
 * wait or combined tail wait (helper done_sequence acquire + Request identity),
 * and every add/shadow result-plane reader on the SAME ordered rank stream.
 * Therefore one pass-token check suffices to count consumption: re-reading
 * mapped Request fields here would duplicate the already-verified comparison
 * and add extra cross-device loads per helper request. The parent seal is the
 * only host-visible ACK; no per-request system-scope publication is added. */
__global__ void mailbox_add_finish_kernel(const uint32_t* sequence, uint32_t* published,
                                          ConsumptionStamp* stamps, uint32_t capacity,
                                          ConsumedRecord* rec, uint32_t slots,
                                          uint32_t lanes, uint32_t ticket_begin,
                                          uint8_t* base, uint32_t trace_every,
                                          uint32_t rank, uint32_t world, uint32_t helpers) {
    /* A combined step's full wait, after every reader of the helper planes and before this kernel retires the words it
     * waits on (it was a dispatch of its own, launched on every step to do nothing on most). One thread waits. */
    if (!blockIdx.x && base) {
        auto* h = reinterpret_cast<Header*>(base);
        extern __shared__ uint64_t scratch[];
        if (threadIdx.x == 0 && published[h->slot_count]) {
            auto** traced_wait = reinterpret_cast<Request**>(scratch + helpers);
            mailbox_wait_helpers(base, sequence, published, rank, world, helpers, traced_wait, scratch, trace_every);
        }
        __syncthreads();
    }
    if (blockIdx.x || threadIdx.x >= slots + 1u) return;
    const uint32_t idx = threadIdx.x;
    Request* traced = nullptr;
    StepTicket pass{};
    if (!r3::mailbox_completion::pass_ticket(published, ticket_begin, &pass) ||
        !sequence || !stamps || !capacity || !rec) __builtin_trap();
    /* publish validated stamp identity; finish is on that same stream.
     * seal_ready validates it again after the last result consumer. */
    ConsumptionStamp* out = stamps + pass.ticket_id % capacity;
    if (idx < slots && published[idx]) {
        const uint32_t klass = published[idx] - 1u;
        /* publish selected the legal lane class and wrote this word. */
        const uint32_t lane = lane_of(idx, klass, slots);
        if (lane >= lanes) __builtin_trap();
        const uint32_t seq = sequence[lane];
        if (trace_every && seq && seq % trace_every == 0) {
            if (!base) __builtin_trap();
            auto* h = reinterpret_cast<Header*>(base);
            auto* ring = reinterpret_cast<Request*>(base + h->regions[v26::index(Region::Requests)].offset);
            traced = ring + lane * kLaneSlots + ((seq - 1u) % kLaneSlots);
            traced->mailbox_trace[3] = wall_clock64();
        }
        ConsumedRecord& r = rec[lane];
        r.slot = pass.generation_slot;
        r.epoch = pass.placement_epoch;
        r.sequence = seq;
        /* Finish uses slots + 1 work-items, which can be less than one wave.
         * Count each validated slot directly after writing its consumption record. */
        (void)__hip_atomic_fetch_add(&out->consumed_count, 1u, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_AGENT);
    }
    if (idx == 0)
        if (const uint32_t cg = published[slots]) {
            rec[lanes].slot = pass.generation_slot;
            rec[lanes].epoch = pass.placement_epoch;
            rec[lanes].sequence = cg;
        }
    published[idx] = 0;
    if (traced) traced->mailbox_trace[4] = wall_clock64();
}

/* The terminal event makes this receipt visible to RankCompletion. A receipt only
 * proves consumption if its identity and counts both match the admitted parent. */
__device__ __forceinline__ void store_seal_stamp(ConsumptionStamp* o, const ConsumptionStamp& s) {
    __hip_atomic_store(&o->placement_epoch, s.placement_epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&o->generation_slot, s.generation_slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&o->published_count, s.published_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&o->consumed_count, s.consumed_count, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(&o->ticket_id, s.ticket_id, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);   /* publication word last */
}

/* Once per parent and rank, on the scheduler's seal, after the parent's last GPU effect and before its terminal event.
 * One thread; posted stores to host-mapped memory, records first and the stamp's ticket_id last with a system-scope
 * release. Only changed lane/combine records are copied. */
__global__ void mailbox_seal_kernel(uint8_t* base, uint32_t rank, const ConsumptionStamp* stamps, ConsumptionStamp* host,
                                    uint32_t capacity, ConsumedRecord* rec, StepTicket pass) {
    if (blockIdx.x || threadIdx.x) return;
    // No diagnostic receipt is possible without the destination or its bound.
    if (!host || !capacity) __builtin_trap();
    const uint32_t slot = pass.ticket_id % capacity;
    ConsumptionStamp* out = host + slot;
    ConsumptionStamp s = stamps ? stamps[slot] : ConsumptionStamp{};
    Header* h = reinterpret_cast<Header*>(base);
    // Values outside {0, 1} distinguish structural failures in the host's invalid-seal log.
    constexpr uint32_t kMissingSealMapping = UINT32_MAX;
    constexpr uint32_t kBadSealRank = UINT32_MAX - 1;
    constexpr uint32_t kMalformedSealTicket = UINT32_MAX - 2;
    if (!base || !stamps || !rec)
        s.generation_slot = kMissingSealMapping;
    else if (rank >= h->rank_count)
        s.generation_slot = kBadSealRank;
    else if (pass.generation_slot > 1 || pass.reserved[0] || pass.reserved[1] || pass.reserved[2])
        s.generation_slot = kMalformedSealTicket;

    /* An invalid stamp reaches the terminal event so the host can name the failure and
     * poison the ledger. Return before updating any lane/combine consumed ACK. */
    if (!r3::consumption::seal_ready(s, pass)) {
        store_seal_stamp(out, s);
        return;
    }
    for (uint32_t lane = 0; lane < h->counts.lanes; ++lane) {
        ConsumedRecord& r = rec[lane];
        if (r.sequence == r.flushed) continue;
        __hip_atomic_store(&h->lane[lane].consumed_slot, r.slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&h->lane[lane].consumed_epoch, r.epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&h->lane[lane].consumed_sequence, r.sequence, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        r.flushed = r.sequence;
    }
    if (rec[h->counts.lanes].sequence != rec[h->counts.lanes].flushed) {
        __hip_atomic_store(&h->combine[rank].result_consumed_slot, rec[h->counts.lanes].slot, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&h->combine[rank].result_consumed_epoch, rec[h->counts.lanes].epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&h->combine[rank].result_consumed_generation, rec[h->counts.lanes].sequence, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        rec[h->counts.lanes].flushed = rec[h->counts.lanes].sequence;
    }
    store_seal_stamp(out, s);
}

long long geti(const RadArgs* a, const char* key, long long bad = -1) {
    long long v = bad;
    return rad_args_geti(a, key, &v) ? v : bad;
}

/* The host side starts these two itself, so each rank's init hands them over (R3MoeMailboxLaunch). Before every
 * run_pass an ordinary (non-chained, barrier-bit) dispatch sets the ticket, so queued tape plays cannot overtake it. After
 * the parent's last GPU effect on this rank, before its terminal event, one single-thread kernel copies the parent's
 * device stamp and the rank's consumed lane/combine records to host-mapped memory (posted stores, one system-scope
 * release), which the terminal event's system-scope release makes visible to the host before the event reads complete. */
static int r3_moe_ticket_launch(const R3MoeMailboxDevice* d, StepTicket value, void* stream) {
    if (!d || !d->ticket || !d->stamps || !d->consumed_capacity || !stream || !value.ticket_id ||
        !value.placement_epoch || value.generation_slot > 1)
        return RAD_E_STATE;
    /* This kernel is deliberately not r4dchain*: AQL emits its barrier bit. */
    hipLaunchKernelGGL(mailbox_set_ticket_kernel, dim3(1), dim3(1), 0, (hipStream_t)stream,
                       d->ticket, d->stamps, d->consumed_capacity, value);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

static int r3_moe_seal_launch(const R3MoeMailboxDevice* d, StepTicket value, void* stream) {
    if (!d || !d->mailbox || !d->stamps || !d->consumed || !d->consumed_rec || !d->consumed_capacity || !stream ||
        !value.ticket_id || !value.placement_epoch || value.generation_slot > 1 ||
        value.reserved[0] || value.reserved[1] || value.reserved[2])
        return RAD_E_STATE;
    hipLaunchKernelGGL(mailbox_seal_kernel, dim3(1), dim3(1), 0, (hipStream_t)stream,
                       static_cast<uint8_t*>(d->mailbox), d->rank, d->stamps, d->consumed, d->consumed_capacity,
                       d->consumed_rec, value);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

static const R3MoeMailboxLaunch kLaunch{sizeof(R3MoeMailboxLaunch), r3_moe_ticket_launch, r3_moe_seal_launch};

int mailbox_init(const RadParam* params, int n_params, int rank, int world_size, void** out) {
    if (!out) return RAD_E_INVAL;
    /* The engine passes its claimed tp_group (the span base its remote-MoE generation opened) to every init, and puts the
     * serial of the generation that owns the op in the op itself: init binds to exactly that generation. */
    long long group = -1, owner = 0;
    for (int i = 0; params && i < n_params; ++i) {
        if (!params[i].key) continue;
        if (std::strcmp(params[i].key, "tp_group") == 0) group = params[i].ival;
        else if (std::strcmp(params[i].key, "owner") == 0) owner = params[i].ival;
    }
    const uint64_t hook = r3_moe_hook_for_owner((uint64_t)owner, group, rank, world_size);
    if (!hook) return RAD_E_STATE;
    R3MoeMailboxDevice* d = nullptr;
    const int rc = r3_moe_mailbox_device(hook, rank, world_size, &kLaunch, &d);
    if (rc != RAD_OK) return rc;
    *out = d;
    return RAD_OK;
}

bool router_weight_dtype(uint32_t dtype) { return dtype == RAD_BF16 || dtype == RAD_F32; }

int publish_launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || !stream || a->n_t != 6) return RAD_E_INVAL;
    auto* d = static_cast<R3MoeMailboxDevice*>(a->instance);
    const long long layer = geti(a, "layer");
    const long long hidden = geti(a, "n");
    const long long top_k = geti(a, "top_k");
    const long long expert_base = geti(a, "expert_base");
    const long long n_expert = geti(a, "n_expert");
    const long long fused = geti(a, "fused");
    const long long rows = a->t[3].rank > 0 ? a->t[3].shape[0] : 0;
    const bool bf16_input = geti(a, "bf16_input", 0) != 0;
    const uint32_t stage_mode = bf16_input ? 2u : d->cpu_ref;
    /* Every refusal says why, once: "this kernel does not serve the shape" alone cost a debugging round (RAD13). */
    auto reject = [&](const char* why) {
        static std::atomic<int> said{0};
        if (said.fetch_add(1) < 6)
            std::fprintf(stderr, "libr3moe: moe_mailbox_publish refused: %s (layer %lld n %lld top_k %lld n_expert %lld rows %lld; segment hidden %u top_k %u experts %u)\n",
                         why, layer, hidden, top_k, n_expert, rows, d->hidden, d->top_k, d->experts);
        return RAD_E_SHAPE;
    };
    if (layer < 0 || layer >= (long long)d->layer_count) return reject("layer outside the protocol bound");
    if (fused != 0 && fused != 1) return reject("fused is neither 0 nor 1");
    if (rows <= 0 || rows > (long long)d->max_rows) return reject("rows outside the protocol bound");
    if (hidden != (long long)d->hidden) return reject("hidden differs from the segment's");
    if (top_k != (long long)d->top_k) return reject("top_k differs from the segment's");
    if (expert_base < 0 || n_expert <= 0 || n_expert > (long long)d->experts - expert_base)
        return reject("expert range outside the segment's");
    for (int i = 0; i < 6; ++i) if (!a->t[i].data) return reject("a null operand");
    for (int i = 0; i < 6; ++i) if (a->t[i].rank < 2) return reject("an operand of rank below 2");
    if (a->t[0].shape[0] != rows || a->t[1].shape[0] != rows || a->t[2].shape[0] != rows || a->t[4].shape[0] != rows)
        return reject("operand row counts differ");
    if (a->t[0].shape[1] != top_k || a->t[1].shape[1] != top_k) return reject("ids/weights width is not top_k");
    if (a->t[2].shape[1] != hidden || a->t[3].shape[1] != hidden || a->t[5].shape[1] != hidden) return reject("an activation width is not hidden");
    if (a->t[4].shape[1] != (bf16_input ? hidden : hidden / kActGroup)) return reject("scale plane width is not hidden / group");
    if (a->t[0].dtype != RAD_I32 || !router_weight_dtype(a->t[1].dtype) || a->t[2].dtype != RAD_BF16 ||
        (bf16_input ? a->t[3].dtype != RAD_BF16 : a->t[3].dtype != RAD_F8E4M3 && a->t[3].dtype != RAD_I8) ||
        a->t[4].dtype != (bf16_input ? RAD_BF16 : RAD_F32) || a->t[5].dtype != a->t[3].dtype)
        return reject("operand dtypes");
    for (int i = 0; i < 6; ++i)
        if (!rad_tensor_is_contiguous(&a->t[i])) return reject("a non-contiguous operand");

    const uintptr_t row_bytes = uintptr_t(hidden) * (bf16_input ? 2u : 1u);
    const uintptr_t q = reinterpret_cast<uintptr_t>(a->t[3].data);
    const uintptr_t qb = reinterpret_cast<uintptr_t>(a->t[5].data);
    if (q < qb || ((q - qb) % row_bytes) != 0 ||
        (long long)((q - qb) / row_bytes) + rows > a->t[5].shape[0])
        return reject("the staged rows are not inside the full activation buffer at a whole-row offset");

    /* The hidden width is a multiple of 16, so the 16-byte copies cover every row exactly. */
    const uint32_t blocks16 = ((uint32_t)rows * (uint32_t)hidden / 16u + 255u) / 256u;
    /* R3_MOE_WORKER_FUSESTAGE (default on): a step of at most 16 rows is staged by the publish kernel itself. */
    const bool fuse_stage = rows <= 16 && d->fuse_stage != 0;
    if (fuse_stage) {   /* the activation marker component.toml names, printed once */
        static const bool announced = [] {
            std::fprintf(stderr, "r3_moe: R3_MOE_WORKER_FUSESTAGE on - decode-sized staging in the publish kernel\n");
            return true;
        }();
        (void)announced;
    }
    /* Only the layer's consumer stages (RAD49): the other ranks publish nothing for this layer. */
    if (!fuse_stage && consumer_of((uint32_t)layer, d->world) == d->rank)
    hipLaunchKernelGGL(mailbox_stage_kernel, dim3(blocks16 > 512u ? 512u : blocks16),
                       dim3(256), 0, (hipStream_t)stream, static_cast<uint8_t*>(d->mailbox), d->rank,
                       d->world, static_cast<const uint8_t*>(a->t[3].data),
                       static_cast<const float*>(a->t[4].data),
                       static_cast<const uint16_t*>(a->t[2].data), (uint32_t)rows, (uint32_t)hidden,
                       stage_mode);
    /* The route-count scratch is one LDS word per expert of the container, only when the histogram is on. */
    const size_t heat_lds = d->heat ? size_t(d->experts) * sizeof(uint32_t) : 0;
    if (heat_lds + 2u * sizeof(uint32_t) * d->helpers > r3::moe_shm::kMaxHeatLdsBytes) return reject("the route histogram of this expert count does not fit LDS");   /* refuse, never truncate */
    hipLaunchKernelGGL(mailbox_publish_kernel, dim3(1), dim3(256), heat_lds + 2u * sizeof(uint32_t) * d->helpers, (hipStream_t)stream,
                       static_cast<uint8_t*>(d->mailbox), d->owner[0], d->owner[1], d->owner_binding,
                       d->ticket, d->stamps, d->consumed_capacity,
                       d->sequence, d->published, d->rank,
                       d->helpers, static_cast<int32_t*>(a->t[0].data),
                       a->t[1].data, a->t[1].dtype == RAD_F32, d->heat,
                       static_cast<const uint8_t*>(a->t[3].data),
                       static_cast<const uint8_t*>(a->t[5].data),
                       (uint32_t)layer, (uint32_t)rows, (uint32_t)hidden, (uint32_t)top_k,
                       (int32_t)expert_base, (uint32_t)n_expert, d->max_rows,
                       d->shadow, d->world,
                       fuse_stage ? static_cast<const uint8_t*>(a->t[3].data) : nullptr,
                       static_cast<const float*>(a->t[4].data),
                       static_cast<const uint16_t*>(a->t[2].data), stage_mode,
                       fused ? 0u : d->combine, d->trace_every);   /* a fused step never asks for the combine (see kPublishParams) */
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#ifdef BC_MOE_REMOTE_DIAG
int mask_ref_launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || !stream || a->n_t != 2) return RAD_E_INVAL;
    auto* d = static_cast<R3MoeMailboxDevice*>(a->instance);
    if (!d->mask_only || !d->mask_ref) return RAD_E_STATE;
    const long long hidden = geti(a, "n");
    const long long top_k = geti(a, "top_k");
    const long long restore = geti(a, "restore");
    const long long slots = a->t[1].rank > 0 ? a->t[1].shape[0] : 0;
    if (hidden != (long long)d->hidden || top_k != (long long)d->top_k ||
        (restore != 0 && restore != 1) || slots <= 0 || slots % top_k != 0 ||
        slots / top_k > (long long)d->max_rows ||
        !a->t[0].data || !a->t[1].data || a->t[0].dtype != RAD_I32 ||
        a->t[1].dtype != RAD_BF16 || a->t[0].rank < 1 || a->t[1].rank < 2 ||
        a->t[0].shape[0] < slots || a->t[1].shape[1] != hidden ||
        !rad_tensor_is_contiguous(&a->t[0]) || !rad_tensor_is_contiguous(&a->t[1]))
        return RAD_E_SHAPE;

    if (!restore)
        (void)hipMemsetAsync(d->mask_ref, 0,
            (size_t)slots * (size_t)hidden * sizeof(uint16_t), (hipStream_t)stream);
    hipLaunchKernelGGL(mailbox_mask_ref_kernel, dim3((uint32_t)slots), dim3(256), 0,
                       (hipStream_t)stream, d->mask_ref,
                       static_cast<const int32_t*>(a->t[0].data),
                       static_cast<uint16_t*>(a->t[1].data),
                       (uint32_t)slots, (uint32_t)hidden, (uint32_t)restore);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#endif

/* Wait for the helper, then build the step's slot maps (see mailbox_route_mark_kernel). */
int launch_maps(R3MoeMailboxDevice* d, RadStream stream, const int32_t* sorted, const RadTensor& ew,
                uint32_t rows, uint32_t hidden, uint32_t top_k) {
    const uint32_t slots = rows * top_k;
    if (slots <= kAddPrepareMaxSlots) {
        hipLaunchKernelGGL(mailbox_add_prepare_kernel, dim3(1), dim3(256), 2u * sizeof(uint64_t) * d->helpers, (hipStream_t)stream,
                           static_cast<uint8_t*>(d->mailbox), d->sequence, d->published, d->rank, d->world, d->helpers,
                           d->trace_every, ew.data, ew.dtype == RAD_F32, d->rmask, rows, hidden, top_k, sorted, d->inv);
        return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    }
    hipLaunchKernelGGL(mailbox_add_wait_kernel, dim3(1), dim3(1), 2u * sizeof(uint64_t) * d->helpers, (hipStream_t)stream,
                       static_cast<uint8_t*>(d->mailbox), d->sequence, d->published, d->rank, d->world, d->helpers, d->trace_every);
    if (hipMemsetAsync(d->rmask, 0, (size_t)slots * sizeof(uint32_t), (hipStream_t)stream) != hipSuccess ||
        hipMemsetAsync(d->inv, 0xff, (size_t)slots * sizeof(int32_t), (hipStream_t)stream) != hipSuccess)
        return RAD_E_DEVICE;
    hipLaunchKernelGGL(mailbox_route_mark_kernel, dim3((slots + 255u) / 256u), dim3(256), 0,
                       (hipStream_t)stream, static_cast<uint8_t*>(d->mailbox),
                       d->sequence, d->published, d->rank, d->world, d->helpers, ew.data, ew.dtype == RAD_F32, d->rmask, rows, hidden, top_k);
    hipLaunchKernelGGL(r3_mailbox_inverse::mailbox_inverse_kernel, dim3((slots + 255u) / 256u), dim3(256), 0,
                       (hipStream_t)stream, sorted, d->inv, slots);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* The column chunks of the merge for this step on the current device (mailbox_add_rows_grid.h). */
uint32_t add_rows_chunks_for_device(uint32_t rows, uint32_t hidden, uint32_t threads) {
    int dev = 0, cus = 0;
    if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || cus < 1)
        cus = 1;   /* unknown card: one chunk, the original grid */
    return add_rows_chunks(rows, hidden, threads, (uint32_t)cus);
}

int add_launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || !stream || a->n_t != 6) return RAD_E_INVAL;
    auto* d = static_cast<R3MoeMailboxDevice*>(a->instance);
    const long long hidden = geti(a, "n");
    const long long top_k = geti(a, "top_k");
    const long long gate_sigmoid = geti(a, "gate_sigmoid");
    const long long rows = a->t[5].rank > 0 ? a->t[5].shape[0] : 0;
    const bool has_shared = a->t[3].data || a->t[4].data;
    const bool ok = rows > 0 && rows <= (long long)d->max_rows &&
        hidden == (long long)d->hidden && top_k == (long long)d->top_k &&
        a->t[0].data && a->t[1].data && a->t[2].data && a->t[5].data &&
        a->t[0].dtype == RAD_I32 && a->t[1].dtype == RAD_BF16 &&
        router_weight_dtype(a->t[2].dtype) && a->t[5].dtype == RAD_BF16 &&
        a->t[0].rank >= 1 && a->t[1].rank >= 2 && a->t[2].rank >= 2 &&
        a->t[5].rank >= 2 && a->t[0].shape[0] >= rows * top_k &&
        a->t[1].shape[0] >= rows * top_k && a->t[1].shape[1] == hidden &&
        a->t[2].shape[0] == rows && a->t[2].shape[1] == top_k &&
        a->t[5].shape[1] == hidden &&
        (!has_shared || (a->t[3].data && a->t[4].data &&
                         a->t[3].dtype == RAD_BF16 && a->t[4].dtype == RAD_BF16 &&
                         a->t[3].rank >= 2 && a->t[4].rank >= 2 &&
                         a->t[3].shape[0] == rows && a->t[3].shape[1] == hidden &&
                         a->t[4].shape[0] == rows && a->t[4].shape[1] == 1)) &&
        rad_tensor_is_contiguous(&a->t[0]) && rad_tensor_is_contiguous(&a->t[1]) &&
        rad_tensor_is_contiguous(&a->t[2]) && rad_tensor_is_contiguous(&a->t[5]) &&
        (!has_shared || (rad_tensor_is_contiguous(&a->t[3]) &&
                         rad_tensor_is_contiguous(&a->t[4]))) &&
        (!d->mask_only || d->mask_ref) && (gate_sigmoid == 0 || gate_sigmoid == 1);
    if (!ok) return RAD_E_SHAPE;

    if (launch_maps(d, stream, static_cast<const int32_t*>(a->t[0].data), a->t[2],
                    (uint32_t)rows, (uint32_t)hidden, (uint32_t)top_k) != RAD_OK)
        return RAD_E_DEVICE;
    hipLaunchKernelGGL(mailbox_add_rows_kernel, dim3((uint32_t)rows, add_rows_chunks_for_device((uint32_t)rows, (uint32_t)hidden, 256u)), dim3(256), sizeof(uint32_t) * d->helpers,
                       (hipStream_t)stream, static_cast<uint8_t*>(d->mailbox),
                       d->published, d->rank, d->world, d->helpers, d->inv, d->rmask,
                       static_cast<const uint16_t*>(a->t[1].data),
                       a->t[2].data, a->t[2].dtype == RAD_F32,
                       static_cast<const uint16_t*>(a->t[3].data),
                       static_cast<const uint16_t*>(a->t[4].data), (uint32_t)gate_sigmoid,
                       static_cast<uint16_t*>(a->t[5].data),
                       d->mask_ref, d->mask_only,
                       (uint32_t)rows, (uint32_t)hidden, (uint32_t)top_k);
    /* This is after every true output-plane reader, and for a combined step it
     * makes the full helper tail wait first. The parent seal, not this kernel, posts the
     * host-visible result-consumed ACK once per parent/rank. */
    hipLaunchKernelGGL(mailbox_add_finish_kernel, dim3(1), dim3(d->finish_threads), 2u * sizeof(uint64_t) * d->helpers, (hipStream_t)stream,
                       d->sequence, d->published, d->stamps,
                       d->consumed_capacity, d->consumed_rec, d->slots, d->lanes,
                       d->ticket_begin,
                       static_cast<uint8_t*>(d->mailbox), d->trace_every, d->rank, d->world, d->helpers);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

/* RAD49 fused gather: the consumer's helper rows into the fused gather's inputs (see mailbox_inject_kernel). Every rank issues
 * the same sequence as the add (wait, mark, finish: the finish retires the pass's published words on every rank); a rank that
 * is not the layer's consumer published nothing for it and injects nothing. */
int inject_launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || !stream || a->n_t != 4) return RAD_E_INVAL;
    auto* d = static_cast<R3MoeMailboxDevice*>(a->instance);
    const long long layer = geti(a, "layer");
    const long long hidden = geti(a, "n");
    const long long top_k = geti(a, "top_k");
    const long long n_expert = geti(a, "n_expert");
    const long long rows = a->t[2].rank > 0 ? a->t[2].shape[0] : 0;   /* the pass's rows: the router weights' */
    const bool ok = layer >= 0 && layer < (long long)kMaxLayers && rows > 0 && rows <= (long long)d->max_rows &&
        hidden == (long long)d->hidden && top_k == (long long)d->top_k && n_expert > 0 &&
        n_expert <= (long long)d->experts && d->inject_next &&
        a->t[0].data && a->t[1].data && a->t[2].data && a->t[3].data &&
        a->t[0].dtype == RAD_I32 && a->t[1].dtype == RAD_BF16 && router_weight_dtype(a->t[2].dtype) && a->t[3].dtype == RAD_I32 &&
        a->t[0].rank >= 1 && a->t[0].shape[0] >= rows * top_k &&
        a->t[1].rank >= 2 && a->t[1].shape[0] >= rows * top_k && a->t[1].shape[1] == hidden &&
        a->t[2].rank >= 2 && a->t[2].shape[0] == rows && a->t[2].shape[1] == top_k &&
        a->t[3].rank >= 1 && a->t[3].shape[0] >= n_expert + 1 &&
        rad_tensor_is_contiguous(&a->t[0]) && rad_tensor_is_contiguous(&a->t[1]) &&
        rad_tensor_is_contiguous(&a->t[2]) && rad_tensor_is_contiguous(&a->t[3]) &&
        !d->shadow;
    if (!ok) return RAD_E_SHAPE;
    if (d->mask_only) {   /* mask-only restores the local rows for the add; the fused gather never reads them */
        static std::atomic<int> said{0};
        if (said.fetch_add(1) == 0)
            std::fprintf(stderr, "libr3moe: moe_mailbox_inject refused: R3_MOE_WORKER_MASK_ONLY does not serve a step whose "
                                 "gather the engine's reducing write takes (layer %lld)\n", layer);
        return RAD_E_STATE;
    }
    const uint32_t consumer = consumer_of((uint32_t)layer, d->world);
    /* the helpers' completion and the requests' identity, as the add checks them (the route-mark reads the router weights
     * before the inject overwrites the injected slots' weights). A fused step has no combine (the prepare kernel checks), so the
     * wait sees every helper done and there is no combine tail to wait for. */
    hipLaunchKernelGGL(mailbox_inject_prepare_kernel, dim3(1), dim3(256), 2u * sizeof(uint64_t) * d->helpers, (hipStream_t)stream,
                       static_cast<uint8_t*>(d->mailbox), d->sequence, d->published, d->rank, d->world, d->helpers,
                       d->trace_every, a->t[2].data, a->t[2].dtype == RAD_F32, d->rmask, (uint32_t)rows, (uint32_t)hidden,
                       (uint32_t)top_k, d->inject_next, static_cast<const int32_t*>(a->t[3].data), (uint32_t)n_expert, d->slots);
    hipLaunchKernelGGL(mailbox_inject_kernel, dim3((uint32_t)rows), dim3(256), sizeof(uint32_t) * d->helpers, (hipStream_t)stream,
                       static_cast<uint8_t*>(d->mailbox), d->published, d->rank, d->world, d->helpers, consumer,
                       d->rmask, static_cast<int32_t*>(a->t[0].data), static_cast<uint16_t*>(a->t[1].data),
                       a->t[2].data, a->t[2].dtype == RAD_F32, d->inject_next,
                       (uint32_t)rows, (uint32_t)hidden, (uint32_t)top_k);
    /* after every reader of the helper planes: the consumption records, as the add's */
    hipLaunchKernelGGL(mailbox_add_finish_kernel, dim3(1), dim3(d->finish_threads), 2u * sizeof(uint64_t) * d->helpers, (hipStream_t)stream,
                       d->sequence, d->published, d->stamps,
                       d->consumed_capacity, d->consumed_rec, d->slots, d->lanes,
                       d->ticket_begin,
                       static_cast<uint8_t*>(d->mailbox), d->trace_every, d->rank, d->world, d->helpers);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

#ifdef BC_MOE_REMOTE_DIAG
int shadow_launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || !stream || a->n_t != 3) return RAD_E_INVAL;
    auto* d = static_cast<R3MoeMailboxDevice*>(a->instance);
    if (!d->shadow || !d->shadow_stats || !d->shadow_first) return RAD_E_STATE;
    const long long hidden = geti(a, "n");
    const long long top_k = geti(a, "top_k");
    if (hidden != (long long)d->hidden || top_k != (long long)d->top_k ||
        !a->t[0].data || !a->t[1].data || a->t[0].dtype != RAD_I32 ||
        a->t[1].dtype != RAD_BF16 || a->t[1].rank < 2 ||
        a->t[1].shape[1] != hidden || !rad_tensor_is_contiguous(&a->t[0]) ||
        !rad_tensor_is_contiguous(&a->t[1]) || !a->t[2].data || !router_weight_dtype(a->t[2].dtype) ||
        !rad_tensor_is_contiguous(&a->t[2]))
        return RAD_E_SHAPE;
    const long long slots = a->t[1].shape[0];
    if (slots <= 0 || slots % top_k != 0 || slots / top_k > (long long)d->max_rows)
        return RAD_E_SHAPE;
    const uint32_t rows = (uint32_t)(slots / top_k);

    if (launch_maps(d, stream, static_cast<const int32_t*>(a->t[0].data), a->t[2], rows, (uint32_t)hidden,
                    (uint32_t)top_k) != RAD_OK)
        return RAD_E_DEVICE;
    hipLaunchKernelGGL(mailbox_add_tail_wait_kernel, dim3(1), dim3(1), 2u * sizeof(uint64_t) * d->helpers, (hipStream_t)stream,
                       static_cast<uint8_t*>(d->mailbox), d->sequence, d->published, d->rank, d->world, d->helpers, d->trace_every);
    hipLaunchKernelGGL(mailbox_shadow_rows_kernel, dim3(rows), dim3(256), sizeof(uint32_t) * d->helpers,
                       (hipStream_t)stream, static_cast<uint8_t*>(d->mailbox),
                       d->sequence, d->published, d->rank, d->world, d->helpers, d->inv, d->rmask,
                       static_cast<const uint16_t*>(a->t[1].data),
                       a->t[2].data, a->t[2].dtype == RAD_F32,
                       rows, (uint32_t)hidden, (uint32_t)top_k,
                       d->shadow_stats, d->shadow_first);
    /* This is after every true output-plane reader and (for combined steps)
     * the full helper tail wait. The parent seal, not this kernel, posts the
     * host-visible result-consumed ACK once per parent/rank. */
    hipLaunchKernelGGL(mailbox_add_finish_kernel, dim3(1), dim3(d->finish_threads), 2u * sizeof(uint64_t) * d->helpers, (hipStream_t)stream,
                       d->sequence, d->published, d->stamps,
                       d->consumed_capacity, d->consumed_rec, d->slots, d->lanes,
                       d->ticket_begin,
                       static_cast<uint8_t*>(d->mailbox), d->trace_every, d->rank, d->world, d->helpers);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
#endif

/* RHP24: a layer the graph dropped still counts its routes. One block, so a rank's passes add in order (the histogram's
 * plain loads and stores need no atomics over the link); the count is the publish kernel's: a route to an expert this
 * rank holds, once per route, in LDS and then added to the layer's row of the pinned host histogram. */
__global__ void route_observe_kernel(const int32_t* ids, uint32_t* heat, uint32_t layer, uint32_t rows,
                                     uint32_t top_k, int32_t expert_base, uint32_t n_expert, uint32_t experts) {
    extern __shared__ uint32_t observed[];
    for (uint32_t e = threadIdx.x; e < experts; e += blockDim.x) observed[e] = 0;
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < rows * top_k; i += blockDim.x) {
        const int32_t le = ids[i];
        if (le >= 0 && (uint32_t)le < experts && (uint32_t)(le - expert_base) < n_expert) atomicAdd(&observed[(uint32_t)le], 1u);
    }
    __syncthreads();
    for (uint32_t e = threadIdx.x; e < experts; e += blockDim.x)
        if (const uint32_t c = observed[e]) {
            uint32_t* p = heat + (size_t)layer * experts + e;
            __hip_atomic_store(p, __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) + c,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
}

int observe_launch(const RadArgs* a, RadStream stream) {
    if (!a || !a->instance || !stream || a->n_t != 1) return RAD_E_INVAL;
    auto* d = static_cast<R3MoeMailboxDevice*>(a->instance);
    const long long layer = geti(a, "layer");
    const long long top_k = geti(a, "top_k");
    const long long expert_base = geti(a, "expert_base");
    const long long n_expert = geti(a, "n_expert");
    const long long rows = a->t[0].rank > 0 ? a->t[0].shape[0] : 0;
    if (layer < 0 || layer >= (long long)d->layer_count || top_k != (long long)d->top_k || rows <= 0 ||
        rows > (long long)d->max_rows || expert_base < 0 || n_expert <= 0 || n_expert > (long long)d->experts - expert_base ||
        !a->t[0].data || a->t[0].dtype != RAD_I32 || a->t[0].rank < 2 || a->t[0].shape[1] != top_k ||
        !rad_tensor_is_contiguous(&a->t[0]))
        return RAD_E_SHAPE;
    if (!d->heat) return RAD_OK;   /* no histogram this launch: the op is a no-op, and the layer is not counted */
    const size_t lds = size_t(d->experts) * sizeof(uint32_t);
    if (lds > r3::moe_shm::kMaxHeatLdsBytes) return RAD_E_SHAPE;   /* refuse, never truncate */
    hipLaunchKernelGGL(route_observe_kernel, dim3(1), dim3(256), lds, (hipStream_t)stream,
                       static_cast<const int32_t*>(a->t[0].data), d->heat, (uint32_t)layer, (uint32_t)rows,
                       (uint32_t)top_k, (int32_t)expert_base, (uint32_t)n_expert, d->experts);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

const RadKernelInfo kObserve = [] {
    RadKernelInfo x{};
    x.name = "r3_moe_route_observe";
    x.op = "moe_route_observe";
    x.family = "moe";
    x.computes = "route histogram counts of a layer the graph does not hand off";
    x.shape = "decode and prefill rows; top_k, expert range and layer from the op's params";
    x.dtypes = "i32";
    x.domain = RAD_DOMAIN_DEVICE;
    x.priority = 1000;
    x.init = mailbox_init;
    x.launch = observe_launch;
    return x;
}();

const RadKernelInfo kPublish = [] {
    RadKernelInfo x{};
    x.name = "r3_moe_mailbox_publish";
    x.op = "moe_mailbox_publish";
    x.family = "moe";
    x.computes = "GPU-only remote MoE mailbox publication";
    x.shape = "decode rows, hidden=2560, top_k=10";
    x.dtypes = "i32,bf16,f8e4m3,f32,i8";
    x.domain = RAD_DOMAIN_DEVICE;
    x.priority = 1000;
    x.init = mailbox_init;
    x.launch = publish_launch;
    return x;
}();

const RadKernelInfo kAdd = [] {
    RadKernelInfo x{};
    x.name = "r3_moe_mailbox_add";
    x.op = "moe_mailbox_add";
    x.family = "moe";
    x.computes = "GPU-only exact slot-order merge of local and remote MoE rows";
    x.shape = "decode rows, hidden=2560, top_k=10";
    x.dtypes = "bf16";
    x.domain = RAD_DOMAIN_DEVICE;
    x.priority = 1000;
    x.init = mailbox_init;
    x.launch = add_launch;
    return x;
}();

const RadKernelInfo kInject = [] {
    RadKernelInfo x{};
    x.name = "r3_moe_mailbox_inject";
    x.op = "moe_mailbox_inject";
    x.family = "moe";
    x.computes = "the consumer rank's helper rows as spare sorted rows of the fused MoE gather + reducing write";
    x.shape = "decode and prefill rows; hidden, top_k, n_expert and layer from the op's params";
    x.dtypes = "i32,bf16,bf16,i32";
    x.domain = RAD_DOMAIN_DEVICE;
    x.priority = 1000;
    x.init = mailbox_init;
    x.launch = inject_launch;
    return x;
}();

#ifdef BC_MOE_REMOTE_DIAG
const RadKernelInfo kMaskRef = [] {
    RadKernelInfo x{};
    x.name = "r3_moe_mailbox_mask_ref";
    x.op = "moe_mailbox_mask_ref";
    x.family = "moe";
    x.computes = "diagnostic engine-row capture/restore around masked rescatter";
    x.shape = "decode rows, hidden=2560, top_k=10";
    x.dtypes = "i32,bf16";
    x.domain = RAD_DOMAIN_DEVICE;
    x.priority = 1000;
    x.init = mailbox_init;
    x.launch = mask_ref_launch;
    return x;
}();

const RadKernelInfo kShadow = [] {
    RadKernelInfo x{};
    x.name = "r3_moe_mailbox_shadow";
    x.op = "moe_mailbox_shadow";
    x.family = "moe";
    x.computes = "diagnostic compare of helper and engine unweighted down rows";
    x.shape = "decode rows, hidden=2560, top_k=10";
    x.dtypes = "i32,bf16";
    x.domain = RAD_DOMAIN_DEVICE;
    x.priority = 1000;
    x.init = mailbox_init;
    x.launch = shadow_launch;
    return x;
}();
#endif

}  // namespace

extern "C" int r3_moe_mailbox_schema_count(void) { return NELEM(kSchemas); }
extern "C" const RadOpSchema* r3_moe_mailbox_schema_at(int i) {
    return (i < 0 || i >= NELEM(kSchemas)) ? nullptr : &kSchemas[i];
}
extern "C" const RadKernelInfo* r3_moe_mailbox_row(int i) {
    static const RadKernelInfo* const rows[] = {
        &kPublish, &kAdd,
#ifdef BC_MOE_REMOTE_DIAG
        &kShadow, &kMaskRef,
#endif
        &kInject, &kObserve,
    };
    return i >= 0 && i < NELEM(rows) ? rows[i] : nullptr;
}

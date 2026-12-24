#pragma once

#include <cstdint>
#include <cstddef>

struct R3MoeShadowLayerStats {
    uint64_t rows = 0;
    uint64_t elems = 0;
    float sum_abs = 0.0f;
    float diff2 = 0.0f;
    float ref2 = 0.0f;
    uint32_t max_abs_bits = 0;
    uint32_t bad_rows = 0;
};

struct R3MoeShadowFirst {
    uint32_t claimed = 0;
    uint32_t layer = 0;
    uint32_t rank = 0;
    uint32_t row_base = 0;
    int32_t token = -1;
    uint16_t slot = 0;
    uint16_t reserved0 = 0;
    int32_t expert = -1;
    float rel_l2 = 0.0f;
    float max_abs = 0.0f;
    float local[4]{};
    float helper[4]{};
};

/* Rank-local, GPU-resident cell. The queue-ordered setter overwrites it only
 * after the previous pass's lane-1-to-lane-0 join. Mailbox requests capture
 * epoch/slot before they are released to the helpers. */
struct StepTicket {
    uint32_t placement_epoch = 0;
    uint8_t generation_slot = 0;
    uint8_t reserved[3]{};
    uint64_t ticket_id = 0;
};
static_assert(sizeof(StepTicket) == 16 && offsetof(StepTicket, ticket_id) == 8);

/* One completion slot per outstanding parent per rank, indexed by
 * ticket_id % capacity. capacity is the admission ledger's ceiling
 * (Ledger::capacity()), which rad0002 derives from the engine as its
 * RouteSlot ring extent plus its issue-ahead depth (ADMISSION.md); live
 * ticket IDs are consecutive and never exceed it, so slots never alias.
 * Two rings of this layout per rank:
 *  - device memory: the ticket setter arms the slot on a parent's first pass;
 *    publish and finish count with device-scope atomics, no host traffic;
 *  - host-mapped: once per parent step the seal kernel copies the device slot
 *    there (fields, then ticket_id with a system-scope release) ahead of the
 *    parent's terminal event; only the host ledger reads it. */
struct ConsumptionStamp {
    uint64_t ticket_id = 0;
    uint32_t placement_epoch = 0;
    uint32_t generation_slot = 0;
    uint32_t published_count = 0;
    uint32_t consumed_count = 0;
};
static_assert(sizeof(ConsumptionStamp) == 24);
/* Bound to each device generation after its bitmap copy on the private stream. */
struct R3MoeOwnerBinding {
    uint64_t epoch = 0;
    uint64_t digest = 0;
};
static_assert(sizeof(R3MoeOwnerBinding) == 16);
#if defined(__HIPCC__)
#define R3_MOE_OWNER_HD __host__ __device__
#else
#define R3_MOE_OWNER_HD
#endif
R3_MOE_OWNER_HD inline bool r3_moe_owner_binding_valid(const StepTicket& t,
                                                        const R3MoeOwnerBinding& b) {
    return t.ticket_id && t.placement_epoch && t.generation_slot < 2 &&
           !t.reserved[0] && !t.reserved[1] && !t.reserved[2] &&
           b.epoch == t.placement_epoch && b.digest != 0;
}
R3_MOE_OWNER_HD inline const uint8_t* r3_moe_select_owner_bitmap(
        const StepTicket& ticket, const R3MoeOwnerBinding* binding,
        const uint8_t* slot0, const uint8_t* slot1) {
    if (ticket.generation_slot > 1 || !binding) return nullptr;
    if (!r3_moe_owner_binding_valid(ticket, binding[ticket.generation_slot]))
        return nullptr;
    return ticket.generation_slot ? slot1 : slot0;
}
/* One host/device bit predicate; producer and fake tests share the exact
 * layer-major, helper-strided, byte-and-bit interpretation. */
R3_MOE_OWNER_HD inline bool r3_moe_owner_has(const uint8_t* bits,
        uint32_t layer,uint32_t expert,uint32_t experts) {
    if (!bits) return false;
    const uint64_t bit=(uint64_t)layer*experts+expert;
    return (bits[bit>>3] & uint8_t(1u<<(bit&7u))) != 0;
}
#undef R3_MOE_OWNER_HD
namespace r3 { namespace moe_shm { struct ConsumedRecord; } }
struct R3MoeMailboxDevice {
    void* mailbox = nullptr;
    const uint8_t* owner[2]{};  /* fixed pointers, indexed by this pass's ticket */
    const R3MoeOwnerBinding* owner_binding = nullptr; /* device-resident metadata per slot */
    StepTicket* ticket = nullptr;  /* fixed device address, independent per engine rank */
    ConsumptionStamp* consumed = nullptr;  /* mapped coherent rank-local completion ring (seal kernel writes) */
    ConsumptionStamp* stamps = nullptr;    /* device-memory counting ring, same index */
    r3::moe_shm::ConsumedRecord* consumed_rec = nullptr;  /* device memory: last consumed request a lane, last combine */
    uint32_t consumed_capacity = 0;
    uint32_t* sequence = nullptr;   /* [lanes] request counters; this rank uses only its own slots' lanes */
    uint32_t* published = nullptr;  /* [slots]: 0, or 1 + the lane class of this step's request; then [slots]:
                                       the step's R3_MOE_WORKER_COMBINE generation, 0 when the step merges two rows; then
                                       [ceil(max_rows/kCombineChunkRows)]: the generation whose chunk c the engine has seen combined (RAD42, device
                                       mirror of Header::chunks.done, so only one block a chunk polls host memory) */
    uint16_t* mask_ref = nullptr;
    int32_t* inv = nullptr;     /* [max_rows * top_k] engine sorted row of each locally computed slot, else -1. */
    uint32_t* rmask = nullptr;  /* [max_rows * top_k] 1 where the helper computed the slot. */
    uint32_t* inject_next = nullptr;  /* moe_mailbox_inject: the next spare sorted row (device memory, one word) */
    R3MoeShadowLayerStats* shadow_stats = nullptr;
    R3MoeShadowFirst* shadow_first = nullptr;
    uint32_t layer_count = 0;
    uint32_t finish_threads = 0; /* validated against the physical device limit */
    uint32_t trace_every = 0; /* strict manifest's existing lanes.trace_level; no events when 0 */
    uint32_t max_rows = 0;
    uint32_t hidden = 0;    /* the segment's model shape: every launch is checked against it */
    uint32_t top_k = 0;
    uint32_t experts = 0;
    uint32_t rank = 0;
    uint32_t world = 0;   /* engine TP ranks; the helper always computes full expert width, and a layer's consumer
                             rank (consumer_of(layer, world)) is the one that publishes and adds it (RAD49) */
    uint32_t slots = 0;     /* total validated helper/rank slots */
    uint32_t lanes = 0;     /* count of lane sequences and consumed records */
    uint32_t ticket_begin = 0; /* offset in published scratch, sized from the shared segment layout */
    uint32_t published_words = 0;
    uint32_t helpers = 1; /* helper h is served from this rank's slot slot_of(h, rank, world) */
    uint32_t* heat = nullptr;   /* [kMaxLayers][kExperts] route counts (R3_MOE_WORKER_HISTOGRAM) */
    uint32_t shadow = 0;
    uint32_t mask_only = 0;
    uint32_t cpu_ref = 0;
    uint32_t combine = 0;   /* R3_MOE_WORKER_COMBINE=1: ask helper 0 for one combined fp16 row a token on the large lane */
    uint32_t fuse_stage = 0; /* the engine's fuse-stage setting; read on the host only */
};

/* The two kernels the host side starts itself. They are in the kernel library of the rank's card, which hands this
 * table over at each row init. */
struct R3MoeMailboxLaunch {
    uint32_t struct_size;   /* sizeof(R3MoeMailboxLaunch) */
    int (*ticket)(const R3MoeMailboxDevice*, StepTicket, void* stream);
    int (*seal)(const R3MoeMailboxDevice*, StepTicket, void* stream);
};

/* One engine generation's hook identity: a nonzero serial that is never reused (the hook state itself is the `self` of
 * the EnginePlugin the factory returned and is opaque). It is the first argument of every direct entry point below.
 * A handle that is 0, from a generation that has closed (even when a later hook sits at the same address) or from
 * another engine is refused with RAD_E_STATE before any side effect. Kernels find theirs with r3_moe_hook_for_owner (the owner serial the engine put in the op, plus its span, width and rank)
 * (0: none; the span, the width and the rank must all match the live generation's). */
extern "C" uint64_t r3_moe_hook_for_owner(uint64_t owner, long long tp_group, int rank, int world_size);
extern "C" int r3_moe_mailbox_device(uint64_t hook, int rank, int world_size, const R3MoeMailboxLaunch* launch,
                                     R3MoeMailboxDevice** out);

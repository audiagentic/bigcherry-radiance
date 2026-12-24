#pragma once

#include "mailbox_device.h"

#include <cstdint>
#include <cstddef>

/* Controller-facing quiescence API. Absolute CLOCK_MONOTONIC nanosecond
 * deadline; only these APIs wait. No GPU device synchronization is used. */
struct R3MoeDrainSnapshot {
    uint64_t closure_id;
    uint64_t cutoff_ticket_id;
    uint32_t old_epoch;
    uint32_t outstanding;
    uint32_t high_water;
    uint32_t capacity;
};
extern "C" int r3_moe_close_admission(uint64_t hook, R3MoeDrainSnapshot* snapshot);
extern "C" int r3_moe_wait_drained(uint64_t hook, const R3MoeDrainSnapshot* snapshot, uint64_t deadline_monotonic_ns);
/* Nonblocking, 1 only when every ticket admitted under this exact closed
 * snapshot has retired after every rank's seal/event. 0 = pending,
 * negative = invalid snapshot or fault; no helper drain or GPU sync. */
extern "C" int r3_moe_all_ranks_consumed(uint64_t hook, const R3MoeDrainSnapshot* snapshot);
extern "C" int r3_moe_reopen_admission(uint64_t hook, uint32_t epoch, uint32_t generation_slot);

extern "C" int r3_moe_mailbox_schema_count(void);

/* Transition-only API: asynchronous upload on a rank-private stream; event
 * query does not synchronize serving. Live coordinator wiring is later work. */
extern "C" int r3_moe_owner_generation_upload(uint64_t hook, int rank, uint32_t slot, uint64_t epoch, uint64_t digest);
extern "C" int r3_moe_owner_generation_ready(uint64_t hook, int rank, uint32_t slot, uint64_t epoch, uint64_t digest);

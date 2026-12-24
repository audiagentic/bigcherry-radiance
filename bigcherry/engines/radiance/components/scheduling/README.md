# Prefill scheduling

The [governor](bc_prefill_governor.h) controls admission and ordering of
long prompts. Arrival order, a concurrent prompt cap and a token budget
are separate choices from kernel pipelining and grouped expert work.
The [scheduler integration](prefill_scheduler.inc) applies the policy.

Use the [feature report](../../../../docs/guides/RADIANCE_EXTENSIONS.md#trace-a-feature-from-implementation-to-run)
to check the configured governor and native tuning receipts. Measure
time to first token alongside decode gaps under mixed workloads. Use
the existing [recorder](../recorder/README.md) for additional counters.

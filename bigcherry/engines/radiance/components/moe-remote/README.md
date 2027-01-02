# moe-remote: remote-MoE hand-off helper and host library

## Summary

Helper cards hold selected routed experts and process their rows over a pinned-host mailbox with GPU-side signals. The default uses one `r3_moe_worker` process per card; an optional `libbc_expert_runners.so` mode runs helpers on threads inside the engine.

## Engine integration

The [engine directory](engine/) owns the factory ABI, generation lifetime, placement and block helpers, and architecture test fakes. The route observer and idle-prefetch hooks live here too. Both sides of the factory use the same ABI header. Tickets and expert forms cross into the mailbox field by field, with size and offset checks at compile time.

The native build checks for the rad0002 include in `core/engine.h` before adding the engine source, header paths, SDK headers and factory test. The unpatched native recipe skips them. The host scheduler gate snapshots the remote MoE component and uses the same CMake entry point with HIP off, so it links admission into `rad_core` and skips the GPU worker. Changes here leave the helper protocol, layout keys and cache budget unchanged.

## Outcome

The **engine hand-off patch** is validated in the Radiance production `serving-core` set; the component's individual settings retain their own states in `component.toml` (some are experimental/diagnostic rather than production defaults). See the [Flash-Next results](../../../../docs/reference/engines/radiance/models/qwen3.8-flash-next.md) for measured helper deployments.

The optional `x-bigcherry.helper.run: engine` mode is available in bundle 2140.9.2. The production layout `flashnext-4gpu` selects it. Private Flash-Next comparisons covered start, stop, restart, matching expert placement, image input, one long retrieval case and short greedy probability agreement. A lost helper was simulated by raising its fault flag; one that really crashes on a card remains untested. Forced expert moves are refused in 2140.9.2 in this mode and work from the next release on. See the [ENG29 qualification](../../../../docs/planning/active/tuning-radiance-engine/ENG29.md). These tests are not exact-release performance qualification.

## Detail

`libbc_moe_host.so` provides the engine side of the `rad0002_moe_remote_handoff` hooks; `libr3moe` supplies the helper kernels. In engine mode the serving front includes helper cards in the same memory plan, reads per-helper reports from the engine log and identifies a failed runner before teardown. A runner fault ends the engine. The process mode is unchanged by default.

The worker checks each provider and its target card through the registry. Its W4 launcher uses the [default engine snapshot](RSC06_KERNEL_CONFIG.md). Older stored plans can be [converted once](../serving/README.md#converting-stored-manifests-records-migrate).

For live placement control, read [ADMISSION.md](ADMISSION.md): the per-step **admission ledger**, GPU consumption proof, safe lane/helper **drain**, placement quiescence and reopen, and same-placement **epoch cycles**. Draining gates admission and requires proof that the old placement has finished before a new epoch can begin; epoch cycles alone do **not** move expert ownership or migrate weights.

`spec.experiment.placement.epoch_cycle_s` of the serving manifest (lab profile only) is **diagnostic-only**: absent (the default) disables periodic same-placement epoch cycles. A positive representable integer period in seconds exercises the drain/reopen protocol; it is not a normal serving policy or a live expert migration setting. See ADMISSION.md for semantics, limits and validation evidence.

The helper receives its whole configuration as typed `HelperSettings` (`serving/v2/helper_settings.h`) on one inherited sealed descriptor (`r3_moe_worker --settings-fd FD --role helperN`; the owner computes them from the manifest it holds, `measuring` is a field): its strict reader refuses an unknown, missing or ill-typed member, a role that is not the process's own and an index outside the helper count before any GPU work. The lab scripts start one helper alone through `bc-serve helper-exec`. No helper `R3_*` environment variable is read; the one environment write is `GPU_MAX_HW_QUEUES`. The live placement policy is `spec.handoff.placement.live_policy`, the forced schedule `spec.experiment.placement.forced`. Setting descriptions and defaults are in `component.toml`. `R3_MOE_WORKER` enables the helper; `R3_MOE_WORKER_DEVICES` selects devices in the benchmark harness; `R3_MOE_WORKER_SHM` names the diagnostic shared-memory segment; `R3_MOE_WORKER_CPU` uses the CPU reference computation. Card-free component tests include `r3_moe_shm_test`, `r3_moe_backend_test`, `r3_moe_fp8_ref_test`, and the admission/epoch tests.

Startup timing: each helper logs one `r3_moe_worker: bootstrap_stage_timing {json}` line when its bootstrap ends, before the `ready shm` line (`worker_bootstrap_timing.h`). Stages `map_wait` (waiting for the engine's layer map), `read` (buffered source-plane pread), `relayout` (CPU W4 relayout), `h2d` (synchronous per-plane copy), `table` (pointer tables), `layer_load` (the whole per-layer load, containing the four before it) and `seal`, each as `[bytes, calls, total_ns, max_ns]`, in `totals` and per layer. The engine logs one `libr3: layer_map_wait {json}` line (calls, total_ns, max_ns, per layer) with its first rank attach after the seal: its wait for helpers to consume the maps it publishes while declaring layers. Both are startup-only; nothing is timed on the decode path.

## A failed helper (RUM31)

`Header::helper_fault` records who raised it first: 1 the engine, 2 + i helper i; the engine's waits test only for zero.
When the engine reaches its own failure path (a helper lost while idle, at registration or between steps), every queued
or running request fails with `remote MoE helper <i> (pid <p>) failed` (or `refused a request (status <s>)` if a slot
holds a refusal) and the engine stops.

A helper lost or refusing a request during a step is different: the engine's GPU wait traps, the queue stops and the
process exits at once, so no request can be answered from inside. `bc-serve` then names the cause: the session record
gets a `child_gone` event as soon as the exits are seen, and `bc-serve front` adds it to the client's error
(`managed connection closed: helper 1 was killed (signal 9)`, or `helper 1 refused a request (status -22)`; no PID or
log path). A client of a plain `bc-serve serve` sees a closed connection, and the owner log names the helper.

There is no failover: a helper's experts cannot be computed elsewhere at run time.

## Expert read ahead at start (RSC63)

While one expert layer uploads, `expert_reader.h` reads the next one: the planes of the experts the runtime map keeps,
in file order, eight direct reads in flight, into one of two ordinary-memory buffers of at most 1 GiB each. What is
not in a buffer (over the cap, a failed read) is read as before. The buffers are not counted in the start's host-memory
check: both are freed before the engine pins its n-gram table, which is the start's peak.

## W4 expert rows

The helper has no GEMM or GEMV kernel of its own for W4NL64 experts: every call goes through the card library's `moe_gemm_q` row. Each card's library carries
an owned row over its stock row: libr2d-bc's `moe_gemm_w4a8_rows_bc` (gfx1030; Gemv, OutputLane and many-row forms), libr3d-bc's and libr4d-bc's
`moe_gemm_w4a8_gemv_bc` (gfx1100, gfx1201). The streaming Gemv kernel is `moe_w4_gemv_rows.h`; the band of M a card runs it in is derived from the
harness tables (`w4_gemv_bands/`, `tools/lab/radiance/w4_gemv_bands.py`). `r3_moe_worker --replay-sweep MODEL FILE...` replays captures in one process.

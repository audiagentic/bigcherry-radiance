# serving

For current native YAML, init, explain and feature discovery, start with the
[configuration guide](https://github.com/audiagentic/bigcherry/blob/main/layouts/radiance/README.md) and
[diagnostics workflow](../../../../docs/guides/RADIANCE_EXTENSIONS.md#trace-a-feature-from-implementation-to-run).

## Summary

The `bc_serving` C++ library and `bc-serve` tool provide a strict typed
TOML loader, hardware detection, configuration validation and a canonical
serving manifest with provenance.

## Outcome

The strict TOML loader, `bc-serve` inspection and manifest generation,
the shared strict manifest reader, and the engine-side memory-plan measurement and
admission check are implemented. The serving component now includes an
owner-map verifier that checks the planner's owned expert sets and exact
device byte totals. Card-free tests cover the verifier. The engine and the
helpers read their whole configuration from the serving manifest the owner
writes from the config's native YAML (`r3_moe_worker --settings-fd FD --role
helperN`: typed `v2/helper_settings.h` on a sealed descriptor; RSC06). Planning is native-only: a fresh start
needs an admitted native config YAML, and there is no other planning path.


## Native YAML candidate

Build the patched `radiance` source with the `stock` recipe: the engine, `bc-serve` and
the MoE worker all use wire edition 3. Each build generates
the codec from the same registry.

For a fresh v3 start, select the BigCherry hardware profile and author the
Radiance settings in YAML. Relative YAML paths resolve under the model root.

```sh
bc-serve start CONFIG --native-config fleet.yaml --model-root MODEL_DIR --run-dir RUN_DIR
```

It reads the YAML bytes and resolution root from the admitted manifest.

## Data files: card types, calibration seeds, helper settings

The release ships three YAML files under `data/` that bc-serve reads at run time with the engine's YAML library (rapidyaml):
`archs.yaml` (card types: kernel plugin, weight formats, roles, reserve), `calibration.yaml` (the seeds of the resource
plan's derivation rules, each with its evidence) and `helper_profile.yaml` (the helper settings written into the manifest).
Nothing of them is compiled in. A host that needs different values puts a file of the same name in its work root
(`--work-root`): it replaces the shipped file as a whole, and bc-serve says so on stderr. Calibration refits written by the
engine stay in the calibration cache (TOML), layered over the seeds.

Seeds fitted on one machine name the shipped config they were measured on (`match: {layout: flashnext-4gpu, ...}`), so
they apply only to that config: a config created for other hardware (another name) never picks them up, and a parameter
without a matching seed is an error rather than a silent guess.

## RSC02 managed native entry (rad0070): how the owner starts every engine

The owner starts the stock `radiance --config FILE` and adds `--bc-admission-fd FD`: one sealed, strict JSON document
(`v2/engine_admission.h`) with only what the owner derived (ordered rank BDFs, host pool/KV/reserve/checkpoint sizes, the
rad0011 expected plan and KV floor, the typed engine/remote settings, the not-yet-typed engine switches). It is not a copy
of any native setting. After the YAML is parsed, `bc_serving_managed_bind` applies each derived value to an absent or auto
option, accepts an agreeing authored one and refuses a disagreement naming both; one model, loopback, no per-card headroom
map. Fleet's usable cards are the admitted ranks (Radiance's own filter keeps one architecture and would refuse mixed TP; the owner has restricted visibility to exactly those cards), and its chosen cards must be that order before the Engine exists. A managed process refuses SIGHUP and
`/admin/reload` and model admin (403) and ends, failing, when its engine stops. Without the flag nothing changes. Card-free
tests: `bc_native_managed_test` (engine build), the admission wire in `bc_serving_v3_wire_test`.

The owner starts the measuring engine, the serving engine, a replayed engine and an offline KL run this way
(`engine_inputs` in session.cpp: the YAML of the admitted manifest sealed as `--config /proc/self/fd/N`, the admission
sealed beside it, the measuring flags and the heat/phase flags after them). The manifest stays the owner's own record
(power, guards, replay) until RSC11; no engine reads it. A KL run's files travel in the admission (`quality`), not as
flags. Clients that were not told a model ask `GET /v1/models` (`bigcherry.bench.served_model`); the implicit
"default" alias is gone.

## RSC02 step 3: manifest-bound power and native runtime guards

The foreground `bc-serve serve` and detached `bc-serve start` owner authenticate
the pre-measurement `v2::Manifest` with the strict reader and bind power to its
ordered engine/helper PCI addresses. On a replay of a stored measured manifest (a named start that reuses one), that manifest is
the initial power admission; on a miss, the unmeasured manifest is admitted
**before** any helper or engine measuring process. Both are journaled and
the final measured manifest is checked against the admitted role/address order,
profile digest and tuning. An owner that fails to record admission durably
cannot launch a measuring child. The owner reaps all registered child
process groups before calling `SessionPower::finish()`; every returned power
or receipt error surfaces as a failed session, never a clean stop.

The power profile is the config's `x-bigcherry.power.profile`, `default` when absent, a profile of
`<work-root>/power-profiles.yaml` (read at run time through the engine's YAML parser; nothing is compiled in; creation,
`extends` are described in `configs/README.md`, "Power profile"). A profile whose `default_mode` is `apply`
is applied at start; one that observes applies only with the opt-in `--allow-power-apply`; a profile without settings
never writes, whatever its name. The S10 plan makes that decision once. Every write requires settings inside the card's
probed ranges, the gfx1100 pairing rule (a VDDGFX offset needs an SCLK maximum) and the work root's power owner lock
(below); the transaction reads every write back, journals it and restores the originals at stop. A card that shows a
voltage offset of zero and lists no range for it (the RX 6900 XT) takes clock and cap settings; its offset is not
written and must still read zero. Scheduling who may use
the cards is the host platform's business: bc-serve reads no lease or scheduler record.
The capability probe is the transaction's own read of the card. The S10 output (the typed manifest) goes straight to the
power transaction; power is admitted once, before any measuring child, and the final serving manifest must carry the same
effective settings. Power is not part of the live-policy calibration key; a record keeps the
profile name, or `name@digest` of the applied per-BDF settings, in `measured_under` as provenance.
Per-card settings go in the same file, `power-profiles.yaml`, as a `devices` section (`devices: {BDF: {settings, evidence}}`);
they replace the selected profile's settings for that card only.
New physical applies require one shared work root per host, passed as `--work-root`; where the host sets
`BC_WORK_ROOT` it must be the same directory. Native
`power/journals` and platform `power/platform-journals` each inspect the
other owner's durable journal envelope before admitting a new apply.
Both owners also use a nonblocking host-local exclusive lock at
`<work-root>/power/owner.lock`. The native session holds it until owner
exit; platform prepare, apply, restore and recovery hold it for their
durable mutation. A busy or unavailable lock refuses the operation.
Do not remove or replace the lock file. The durable journal checks remain mandatory.
Since bundle 2140.7.1, a new power-applying start attempts recovery of a single unresolved native journal after acquiring the owner lock, and only when the GPU process inventory establishes idleness. Busy cards or an unreadable inventory do not authorise recovery; unresolved journals still block admission. Card-free acceptance tests cover the busy and idle cases.
Run one power-changing server on a host, and do not share its cards with another GPU job while it runs: the lock is
per work root and nothing checks other users of a card. Scheduling the cards is the host's business.
Do not create per-arm work roots for physical writes. Legacy private or
XDG journal directories require an operator inventory and recovery before
adopting the shared root; a scan of the shared root does not prove they
are clear.

Recover an existing native transaction with the actual original session
directory, the work root that owned its journal, and its journal run ID:

```sh
bc-serve power-recover --run-dir DIR --work-root DIR --run-id ID --processes-exited
```

The operator identifies the original session; the command takes the power owner lock and verifies owner and
child-group exit, fresh KFD idleness, journal/receipt binding and exact restoration. It keeps
prior failure events and records the recovery. Do not apply any new candidate until the
old unresolved journal is reconciled.

No unit test calls the real Linux write interface: power tests use injected
`power::Hardware`, `power::Records` and `power::Sensor`.
PWR06 captures a no-process floor after measurement children exit, before
the serving helpers and engine start; it captures loaded-idle evidence after
health and before requests, evaluates the typed `power::Verdict`, and persists
the advisory result in the session power receipt. Missing sensors cannot
be misreported as healthy GFXOFF.

`--dispatch-stamps N` (serve and start, a diagnostic) makes the serving engine write the start and end of every
dispatch of one recorded pass in N on card 0 to `RUN/dispatch-stamps.csv` (the engine's own
`RADIANCE_AQL_STAMP`, which an inherited environment cannot set). Stamping costs throughput, so no speed from such a
run is quoted. Read it with the engine's `scripts/stampgaps.py` and `tools/lab/radiance/stamp_gap_kinds.py`.

A successful canary is followed by a **manifest-driven** MTP replay guard
(depth greater than one, not profiled: neither the native YAML's `profile-ops`, as the
engine's inspector reports it, nor a lab experiment's `profile_ops`): an engine log must include a
recorded nonzero draft pass, with exactly one retry canary before refusal.
The heat-stream guard reads the unchanged engine histogram producer layout:
native-endian cumulative `uint32_t[128][model.experts]`, including zero-padded
inactive model layers. Its model dimensions are authenticated from the strict
manifest and must fit the common `moe_shm::kMaxLayers` and expert-count domain.
Each publication is an atomic replacement; the guard accepts new inodes when
the full record and all per-cell counters remain consistent, and fails closed
on resets or counter wrap rather than fabricating positive deltas.

A serving owner mints a 128-bit nonce immediately before spawning each engine
and passes the launch-only `--bc-heat-launch-nonce` flag to only that engine.
The strict manifest reader validates and strips the flag, then binds its value
in the immutable `BcEngineSettings` snapshot, never the environment. The
engine-side histogram publisher retains the *exact* raw `.rankN` layout for
the worker reader and optionally writes a versioned `.rankN.bcproof` companion
containing that nonce and the published file's generation. The owner requires
a matching proof and a post-launch, fresh, nonzero sample for every successful
poll; it never treats an unproved legacy rank file as authenticated session
evidence. Standalone engines without the nonce remain backward-compatible
with existing raw-histogram workers. Since the two renames are separate,
the owner retries a bounded number of times over a transient mismatch.
This token guards against stray and previous-launch producers, not a
same-UID adversary capable of inspecting the child environment or forging the
publication. The sidecar is not a signature or an authority over arbitrary
writers with access to the owner's credentials.

For a manifest requesting live policy, the C++ runtime guard verifies the
startup decision, samples the actual rank histogram without following
symlinks, rejects empty/stale/future files, and checks live worker transport
identity and placement journals through the typed runtime receipt reader.
A live degradation or stale transport fails the owner; polling is bounded.

Card-free tests: `bc_manifest_power_test`, `bc_session_guards_test` and
`bc_session_test_part1` to `_part4` (the session tests, in four groups; as well as existing `bc_power_transaction_test`).
Every executable is a CMake target and declared in `component.toml`.

## MRC03 native feature states

At startup, after the exact measured or sealed strict manifest has been
selected and before serving children launch, the `bc-serve` owner serializes
`run_dir/feature-states.v1.json` (platform JSON array). Its seven
manifest-derived entries cover the live placement policy and its startup
decision/provenance skip reason, MTP depth, prefix cache, host KV tier, helper
combine, vision tower placement and maximum image patches. Each entry names
the engine, observation time, state and reason; this is a configuration/start
snapshot, **not** evidence that the engine's runtime activation was verified.

A start of a named config says whether it reused the stored measurement, on
stderr: `bc-serve: stored plan reused (...)` (nothing moved: the stored manifest
is replayed), `bc-serve: stored plan carried (...)` (naming what changed: the
stored measurement is sealed again, no measuring engine runs), or `bc-serve: no
stored plan reused (<reason>); measuring`. The reason is one of `no stored
entry`, `stored entry unreadable`, `stored manifest missing`, `stored manifest
bytes changed`, `stored plan unusable: <why>` or `live admission refused:
<why>`. `session.json` records the same outcome under
`plan_reuse` and the monotonic milliseconds of each start phase under
`phases_ms` (`yaml_inspect`, `runtime_identity`, `store_lookup`, `replay` or
`measure`, `helper_start`, `engine_start_to_ready`), written once per start.

The same entries are saved in `session.json` and returned by
`bc-serve status --run-dir DIR --json`. For helper-backed production starts,
inactive/degraded live placement emits a single-line `WARNING production
feature live_policy` with reason code and detail to the owner log. An
engine-only or otherwise not-applicable policy does not warn. The snapshot is
archived on a subsequent owner start so an old run cannot masquerade as a
new startup decision. Other optional features are reported without
implicitly being declared production-required. The native mapping and
file/status/warning paths have the card-free `bc_feature_state_test`
and `bc_session_test_part1` to `_part4` CTest targets.

## Callback boundary and source scanner

Injected callbacks in the current serving component use private typed
`callback::Guarded` / `GuardedSymbol` storage or private virtual methods
dispatched by guarded adapters. The callback source scanner (`tools/tests/core/serving_callback_guard.py`, a platform test: the component is C++ only) is a **best-effort pattern tripwire, not proof** that a future
callable type cannot bypass this boundary.

REVIEW4 found two compiling **known gaps** (both missed by the scanner,
neither a passing safety test):

```cpp
int callback_impl(int) { throw 17; }
using Hook = decltype(&callback_impl);
struct Owner { Hook callback; int invoke(int x) { return callback(x); } };
```

```cpp
class Injected { public: virtual int callback(int) = 0; };
class Throwing : public Injected {
  public: int callback(int) override { throw 17; }
};
int use(Injected& cb) { return cb.callback(3); }
```

The private wrappers protect current injection sites; the scanner alone
cannot inventory arbitrary aliases, layouts, virtual interfaces or
indirect calls. [RSC13](../../../../docs/planning/completed/run-serving-configuration/RSC13.md)
plans a clang AST inventory and CI gate with negative counterexamples.

## Detail

Managed multi-rank starts prepend `libexchange_gfx11,libexchange` to the kernel list when neither is named.
Inspection and startup use the same rule. A direct `radiance --config` start bypasses this rule.
If listing kernels by hand, place each engine architecture's exchange provider before its ordinary plugins.
The [serving manifest](../../../../docs/reference/engines/radiance/SERVING_MANIFEST.md) describes validation.

CPU-only static library `bc_serving` and `bc-serve`, packaged at
`radiance_home/bin/bc-serve`. One C++ schema and strict TOML loader;
no Python schema or shell parser; session and helper/engine process ownership
are native C++.

Build with `-DCMAKE_PREFIX_PATH=<installed radiance>` and
`-DRADIANCE_SRC=<radiance source>`; build `bc-serve bc_serving_test`
then run `ctest --output-on-failure`. Tests are CPU-only, including a
synthetic KFD/PCI/proc/sysfs tree. The resolver tests are engine-free: they select a
config through a C++ preset (`test_config_fixture.h`), read at run time from the layout of that name under
`layouts/radiance`; no layout value is copied into this folder.

Use `--detect [--json]` for machine facts, `--schema` for the resolver fields and `explain NAME --json`
for a layout. `--sys-root DIR` selects a synthetic filesystem in tests. One native YAML file supplies the
serving settings. To try different settings, copy the layout into a private directory, edit that YAML and
point `--configs` at the directory. The session owner supplies measured budgets and runtime paths separately.

Resolved fields
- `service`: objective, max_sessions, max_context, retention, quality
- `layout`: name, engine_card (PCI BDF), helper_cards (PCI BDFs)
- `memory`: host_pool_mib, host_kv_mib,
  helper_budgets_mib (in helper order)
- `handoff`: shm, max_rows, small_rows, small_lanes (up to four ascending
  pre-queued row counts, instead of small_rows; unstated, one lane; `auto`, small_rows
  and small_rows x sessions up to 32 where the helper pre-queues), moe_down_tile (no
  longer used, accepted for stored manifests),
  skip_owned, heat, histogram, histogram_period_s, placement; these are
  the launcher's COMMON mailbox settings, not WorkerConfig fields
- `helper`: **exactly** the ten WorkerConfig fields: count, index,
  engine_ranks, cpu, power_save, combine, combine_min_rows,
  combine_threads, cpu_set_auto
- `engine`: model, radiance_home, port, kernels, placement,
  ngram_placement, host_pool_mib, prefix_cache_mib, tp, max_num_seqs,
  max_num_batched_tokens, checkpoint_interval, kv_cache_dtype,
  num_speculative_tokens, max_model_len, rope_scaling, prefix_resume

WorkerConfig's index is expanded per helper in `process_helpers`.
The layout names the model. The verified installation or matching build supplies the runtime home.
For helpers, set `heat` and `heat-form` under `x-bigcherry.handoff`. A `hot-first` file holds the maximum
minus each route count. A `counts` file holds the raw counts. The histogram defaults to `heat.live`
in the run directory. Set `histogram: "off"` in that same mapping to disable recording.

The JSON Schema `x-origin` annotations document every default source.
Interim memory baselines and named layout GPU budget baselines come from
the 2026-11-02 launcher; RSC03
will derive them from detected resources. A first-slice snapshot of the
named layouts is used to select cards from live KFD discovery rather
than reading any per-host configured GPU index list. Unsupported layouts
and unavailable GPUs fail closed; layout/catalog generalization is later
RSC05 work.

The one document processes load is the serving manifest (edition 3, written by the owner from the config's sealed native YAML; spec in
`docs/design/serving-manifest-v2/`), read by the shared strict reader. `explain`'s record is not a file any process reads. The engine and
the engine starts from the native YAML and the owner's sealed admission (rad0070), the helpers from their typed settings; the shared `bc_serving_v2` library carries both documents.
The owner launches and verifies the measuring and serving process groups.

Vendor: toml++ v3.4.0 root single header and MIT license (`third_party/`; the repository ignores every `vendor/` directory);
reuse radiance's existing nlohmann/json v3.12.0.

## RSC02 step 6: native named-config inspection (RSC12)

`bc-serve explain CONFIG --configs layouts/radiance/production --model-root ROOT [--json]`
inspects the effective RSC12 named configuration using the **same native
detector, config loader and resolver** as `serve/start CONFIG`. It starts the device-free inspector only. In text mode it
prints engine/helper counts and each provenance record; JSON includes
`config`, `values`, `provenance`, `hash` and the resolved template
`manifest`. An unknown config, unknown option or extra positional argument fails.
The resolver reads the named YAML through the engine inspector. `bc_serving_test` execs the
actual `bc-serve` binary with a synthetic KFD/PCI/proc filesystem and a real
config file, checks base/variant provenance, JSON/text behaviour and refusal
cases without requiring any GPU, permission failure or fake planner.

## RSC02 step 5: named configs and immutable stored replay

A foreground owner can start an RSC12 config with `bc-serve serve CONFIG --run-dir DIR
--configs layouts/radiance/production` or `BIGCHERRY_CONFIGS` set to the config file/directory.
`bc-serve start CONFIG` detaches the **same** owner, which restores power settings when it stops. A named start reuses a
stored startup measurement when the work root (`--work-root`) holds one for the
same **reuse key**; otherwise it measures, writes a strict manifest and stores
it in `<work-root>/cache/named-configs/`: an index per key, and beside it the
store's own copy of the manifest, its S8 evidence and the measuring attempt (one
copy per key, replaced). Deleting a run directory loses nothing.

The key holds only what the engine's own `--plan-memory` run depends on and
bc-serve cannot recompute: the model (its container identity: size, header and
tables, never its path or mtime, so a moved model keeps its plan),
the ordered engine and helper cards (role, architecture, total VRAM), the
configured host pool (`memory.host_pool_mib`) and helper budgets, and the engine settings `tp`, `tp_ownership`, `max_model_len`,
`max_num_seqs`, `max_num_batched_tokens`, `kv_cache_dtype`,
`state_cache_dtype`, `num_speculative_tokens`, `checkpoint_interval`,
`no_prefix_cache`, `placement`, `ngram_placement`, `gpu_headroom_mib` and any
`limits`/`lora`/`vision` settings. `kernels`, `tp_wire`, `p2p`,
`pipelined_prefill`, `pipelined_prefill_min_rows`, `prefill_interleave`,
`prefix_resume` are keyed as a precaution: their effect
on the measurement has **not** been measured one by one. **Known limit:** a
carried measurement keeps the helper resident memory measured with the helper
build of the time; the plan check does not compare it, so only the live room
check covers a helper build that needs more. Not in the key: engine,
helper and bc-serve builds, the config's name and YAML bytes,
calibration and heat files, the power profile, card bus addresses, ports and
paths, derived host budgets, the prefill governor and every other setting.

The key decides only whether to **measure**. The stored manifest's bytes are
replayed only when every input recorded beside the key is also unchanged (and
the build still accepts them); otherwise the stored plan, rank demand and
resident host memory are sealed again under the current build and settings (the
draft and measured writers run, no helper or measuring engine does). The live
host and card room checks apply to carried values as to measured ones; the old
attempt and build are kept as `plan_carried_from` and in `carried-from.json`.

A stored measurement that turns out wrong does not fail the start. If bc-serve
cannot use it while planning (a short-of-room refusal included), it warns and
measures in the same start; the stored entry stays until a new measurement
replaces it, so a start that then fails leaves it as it was. A serving engine that cannot bind its port
(`server: cannot bind`) also keeps the entry: it says nothing about the plan. If the **serving
engine's** plan check refuses it (`config: plan_mismatch`, which compares the
plan's stable memory facts exactly; rank demand and helper resident memory are
not compared there), the owner removes the entry, stops every child, restores
power, records `restarting`, and runs the start once more, which measures. That
happens at most once, and not at all if a child's exit or the power restore is
unverified or a stop was asked for. The
run directory's lock and control socket stay held between the two, so a `stop`
sent in the gap is answered and prevents the second attempt. When the engine
fails on a stored or carried plan in any other way, a host-room refusal (the
engine's own exit) keeps the entry, and a crash or any other failure drops it;
neither is retried. Storing a measurement never fails a start: if it cannot be
published, the start warns and goes on, and the store is unchanged. Without
`--work-root` every start
measures.

**Free memory that shrank while starting** is handled the same way. If the
owner's own host-memory check before the launch refuses the plan, or the serving
engine exits with its room refusal (host RAM, pinned memory or a card), the
stored entry stays and the start runs once more, sized to the memory free now: a
usable stored plan is sealed again with a smaller RAM cache, and a measurement is
made only where one is needed. Not for lab, quality or calibration runs, which
need the stated sizes, nor with `--strict-production-features`. The second start
lists a `memory:` warning in its start report, `effective.v1.json` and `status`,
with the resource and the needed and available bytes where the refusal names
them. If it is refused too, it stops.

A stated `x-bigcherry.limits.detached-start-s` or `stop-wait-s` below what its
phases allow is not used: the sum of the phases is, with a warning.
`--strict-production-features` stops a start before `running` when its report has
any warning; use it for speed tests and release checks, so that they never pass
on a value that was changed.

A named start replays a stored manifest only after the static, live and power checks below (there is no command that replays an arbitrary manifest file); the stored manifest's bytes stay immutable, with a separate atomic `FILE.replay-index.json` attestation (its original byte fingerprint, model stat identity and RSC12 static key).
A missing attestation or config source, changed input, changed model/
selected device, invalid digest, stale calibration or insufficient current
RAM/cgroup/memlock/pin/per-card VRAM stops that replay before any GPU child; a named start then carries the measurement (above). The owner
still performs the authenticated power admission, durable process
record, start health/canary, runtime guards, verified shutdown and power
restore. The session record is per start; it is **not** the manifest or the
cache index. The original bytes are checked again immediately before
launching a serving child. No engine, helper or bc-serve build identity is
compared with the one that measured: a rebuild replays the stored manifest, a
build in another runtime home seals the stored measurement again with its own
paths. The recorded build identities are provenance; only a build that changes
on disk during a start stops it. The stored measurement includes its expert owner
map: a rebuild that changes how owner maps are computed keeps the stored map until
the config, model or cards change, or the stored entry is removed.

A config that selects a different power profile than the recorded one is
refused. A stored lab manifest is refused: replay is production-only. There is no `--power-profile` flag.

CPU-only acceptance: `bc_stored_manifest_test` (strict bytes and typed
identity refusals), `bc_stored_manifest_cache_test` (static reuse and
invalidation), `bc_session_stored_test` (real owner call graph with fake
GPU processes/OS facts). The dependency probes used by tests are explicit
C++ callbacks; production always uses `detect`, the single RSC12 resolver,
the strict manifest reader and P1 live-room measurement.

## RSC02 step 6: typed lab inputs, not shell flag aliases

The RSC12 native registry already owns the launcher-mode values:
`engine.port`, `handoff.heat`, `handoff.histogram`,
`handoff.histogram_period_s`, `engine.kv_cache_dtype`,
`engine.ngram_placement`, `engine.num_speculative_tokens`,
`service.max_context`, and `memory.host_pool_mib`/`host_kv_mib`/
`helper_budgets_mib`. Explicit helper budgets belong in
`x-bigcherry.helpers[].budget-mib`. The resolver records where each setting came from.
`--ngram-device` has no typed contract field and remains refused.

**Design source:** RSC04's mode table, RSC12 named-config precedence,
and the native serving manifest process contract. **Difference from a shell
launcher:** no second syntax translates `--port`, `--heat`, `--budget`,
or other legacy flags into environment variables; the one resolver writes
the typed manifest (edition 3, sealed with the native YAML). `bc_typed_settings_test` executes the compiled `bc-serve
explain` against a synthetic KFD/
PCI/proc filesystem, real named configs, and producer-shaped route heat,
checking provenance, manifest fields and typed refusal cases. The test's
unmeasured manifest is not serving authorization. GPU parity remains S15.

## Re-keying the named-config store (records-rekey)

Stored plans written before the key took the model's container identity are keyed by its canonical path, size and mtime.
Convert each config once, while its model is still where it was measured:
`bc-serve records-rekey [--dry-run] CONFIG --work-root DIR --model-root DIR` (plus whatever `--configs` or
`--native-config` its start passes). It reads the config as `explain` does (no card is used) and prints `re-keyed`
(`would re-key` under `--dry-run`), `already new` or `no stored plan`. The old entry is removed only after the new one is
written; running it again changes nothing. Serving never computes the old key.

## Converting stored manifests (records-migrate)

After upgrading, run `bc-serve records-migrate --root <work-root>/cache/named-configs --apply` once to reuse
measurements. Otherwise the first start of each affected layout measures again. Conversion removes helper
kernel switches `native`, `fp16`, `ahalf`, `fuseroute` and `lane_quant`, the diagnostic `gemv/probe_mode`
and their provenance. It preserves the engine settings `moe_native`, `moe_fp16` and `moe_ahalf`.
It also drops the removed expert split settings (`placement.balance` and `placement.balance_speeds_milli` of a
helper) and the shelved `runtime.queue_warm`, and turns a helper's single `plugin_file` into its `plugins` list, and
declares `heat_form: hot-first` on a heat file named without its form, which is how it was read
then.

Stored measured manifests written before the helper's private GEMV was removed carry `spec.handoff.transport.gemv_large_rows`,
`spec.processes.helper_common.gemv` (and a helper's `settings.gemv`); the strict reader refuses those fields and serving has no
reader for the old form. `bc-serve records-migrate --root DIR [--root DIR ...] [--apply]` converts them once, by hand. Without
`--apply` it writes nothing and prints, per root, how many stored manifests it found, how many are already current, how many it
would convert and which would fail the strict re-read. With `--apply` it drops the fields and rebuilds what follows from the
bytes: the manifest's plan `cache_key` and `content_digest`, the sibling `.s8-evidence.json` `manifest_digest`, and the `digest` and
`s8_digest` of the `.replay-index.json` beside it and of any named-config index in the root that names the run directory. The
measurement itself (plan cache entries, owner receipts, the static key) is not touched, so no plan is lost: the removed field
leaves the static inputs, so the next start finds the stored plan `carried` (sealed again without a card measurement). A second
`--apply` changes nothing. A manifest that fails for another reason is reported and left as it is. The live-policy stores need no conversion: `measured_under` is provenance, never matched.

## One listener for several managed configurations

Run the front with a dedicated run directory. This example listens on
127.0.0.1 port 8080. The named environment variable must contain a nonempty
Bearer token. The front removes it from the environment before starting a child.

```sh
bc-serve front --configs layouts/radiance/production --work-root WORK_DIR --model-root MODEL_DIR \
  --run-dir RUN_DIR --api-key-env FRONT_KEY --idle-stop 30m
```

A swap stops the engine. Its RAM cache of conversations is kept over the stop
(`--keep-cache ram`, the default) and loaded at the model's next start, so a
returning conversation need not read its whole prompt again. The front passes
each `serve` a private folder, `/dev/shm/bc-front-UID-ID`, one per run folder.
The files are host memory: the oldest ones, and last the starting model's own,
are dropped when a start needs the room, each with a log line. A start is sized
as if they were free memory, so they never make the next model's cache smaller.
On the shared-memory mount, each cache folder remembers the largest helper
mailbox seen there. Saves reserve that space minus the current mailbox,
which already occupies space. If the size record cannot be read or updated,
the owner logs a warning and reserves zero extra bytes for that save.
The first start with larger helpers can
still need to move or discard files.
Before starting helpers, the owner also checks that their mailbox fits in
shared memory. If needed it moves older kept files to the configured disk
folder or drops them, with the starting model’s file last.
At shutdown the engine measures free space in each folder. In a memory-backed
folder it also protects the host memory reserve. It selects the longest
resumable prefix that fits for each conversation, starting with the most
recent. Shared blocks count once. When a snapshot is required, its bytes
must fit too. Smaller conversations can still fit after a larger one is
skipped. The engine copies the selected blocks that exist only on the cards
and writes one file after the scheduler stops.

With overflow enabled, the engine chooses the folder that holds more tokens.
RAM wins ties. A 32 GiB folder can therefore keep part of a 65 GiB cache.
If removing an existing file is needed to keep more tokens, the engine logs
that removal. An interrupted replacement can then leave no saved file.
Nothing is kept when the RAM cache is off or a card shares memory with the CPU.
The explicit `prefix-cache-save` option remains unavailable with resumable checkpoints.

The stop grace restarts while copies complete or the temporary file grows.
The latest block in a conversation determines its rank. If a card copy
fails, the writer keeps the other conversations and shortens the affected
one to its last complete resumable prefix. It flushes every 64 MiB so
that a large disk save can continue to show progress.
A stalled save can time out. Check `bc-serve stop` and the session's
`cache_save` result for saved, empty or failed status. A completed report
includes kept and held tokens, bytes, the limiting budget, and copy and
write times in milliseconds. A failure to keep conversations can occur even
when the engine stops successfully.

A file that does not match the engine is removed. `--keep-cache off`
drops conversations at a swap and removes what was kept. The files stay when the
front exits: delete the folder to free the memory. `bc-serve serve` alone does
the same with `--keep-cache-dir DIR`.

To keep files on disk instead, use `front --keep-cache disk`. For RAM first,
add `--keep-cache-overflow disk` to the default RAM policy. Overflow normally
drops files. The disk folder is `WORK/cache/kept/bc-front-UID-ID`. It can
contain conversation data. Use a private work root and keep it stable for
the same run directory. Switching back to RAM with drop clears retained
disk files there. Turning keeping off clears both folders.

A standalone `serve` takes `--keep-cache-disk-dir DIR` alone for disk or
alongside `--keep-cache-dir DIR` for overflow. Use distinct private folders
(mode 0700) dedicated to one owner. With neither option it keeps nothing.
Only RAM files count toward memory the owner can recover. Disk transfers
must leave at least the file size free after copying. A failed transfer or
two conflicting copies discard the saved conversation. The log reports
bytes and seconds for each move. The engine checks length and checksum
before reuse. A crash can lose this disposable cache.

Without a key the front accepts only a loopback bind. Use a TLS terminator
for network access. The child must bind 127.0.0.1 on a different port.
`--configs` can be given more than once, and `BIGCHERRY_CONFIGS` (folders
separated by `:`) is used without it. The first folder that holds a name wins.
Without a folder, or without one layout to serve, the front stops at once.
Use a trusted config directory and restart the front after editing its files.
`GET /v1/models` lists the layouts it can serve. Each other layout is left out with one
line at the start, `front: not served: FILE: reason`: a file that cannot be read, a
`min-release` above this release, several models, a model file that is not under
the model root, or an engine that does not listen on 127.0.0.1 with its own port.

Use a config name in the request's `model` field. A unique engine model key
also works. For shared keys, select a config with `--default KEY=CONFIG`.
The front accepts JSON POST requests to `/v1/chat/completions`,
`/v1/completions`, `/v1/responses` and `/v1/embeddings`. The selected
engine must support the endpoint. A different config waits until current
generations finish and the owner stops. Later requests cannot bypass the swap.
Waiting streams receive SSE comments and failures arrive as error events.
Other waiting requests get HTTP 503 with Retry-After on timeout or start failure.

`--swap-wait` defaults to the session health timeout. It bounds queue time only.
`--idle-stop` is off by default. Supply positive seconds or use s, m or h.
`--hold 'COMMAND ARG ... --'` prefixes the managed child with a command,
split on whitespace without shell expansion. The prefix must keep the child
in its process group and wait for its exit. A prefix refusal may expose the
first 2 KiB of diagnostics to the requesting client. Keep secrets out of diagnostics.
Power changes still require explicit `--allow-power-apply`.

If the front is killed abruptly, its owner can survive. Run
`bc-serve stop --run-dir RUN_DIR` and verify teardown before restarting.

### Changes since the last successful start

With a work root, a named production start compares its effective settings
with the last start of the same config that reached `running`. The owner
saves a small summary under `cache/named-configs/effective/` only after
writing that journal event. Calibration, quality and lab runs leave it alone.
If diagnostics fail, the last complete summary stays in place.
A missing or unreadable summary never prevents a start.

The `changes` array in `effective.v1.json` and status contains only fields
observed on both starts. It compares sizes, per-card expert counts and
feature states. Cards are matched by PCI address, so moving a card to a
different rank does not by itself produce a change. Each entry gives
`field`, `before` and `after`. The summary omits unchanged fields.

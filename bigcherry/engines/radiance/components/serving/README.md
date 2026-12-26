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
(below); the transaction reads every write back, journals it and restores the originals at stop. Scheduling who may use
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

CPU-only static library `bc_serving` and `bc-serve`, packaged at
`radiance_home/bin/bc-serve`. One C++ schema and strict TOML loader;
no Python schema or shell parser; session and helper/engine process ownership
are native C++.

Build with `-DCMAKE_PREFIX_PATH=<installed radiance>` and
`-DRADIANCE_SRC=<radiance source>`; build `bc-serve bc_serving_test`
then run `ctest --output-on-failure`. Tests are CPU-only, including a
synthetic KFD/PCI/proc/sysfs tree. The resolver tests are engine-free: they select a
config through a C++ preset (`test_config_fixture.h`), generated from the shipped `layouts/radiance/test/NAME.yaml` by
`gen_fixture_presets.py` (a test fails when they drift); the production resolver reads a config only from its YAML.

Commands: `--detect [--json]`, `--schema`, `--validate <site> [profile]`, `--explain [--json]` (read-only). The manifest is written
by the session owner in-process (there is no `--write-manifest` command); the engine admits the plan its own start was given.
Use `--site FILE`, `--profile FILE`, and repeated
`--set section.key=value` with the latter three.
`--sys-root DIR` overrides the filesystem root for fake-tree tests.
Site-only `[hard_caps.memory]` defines maximum MiB; caps may only
tighten the discovered/default baseline. Neither profiles nor CLI may
modify hard caps. Unknown keys fail closed with their dotted path,
source file and closest valid key.

Schema:
- `service`: objective, max_sessions, max_context, retention, quality
- `layout`: name, engine_card (PCI BDF), helper_cards (PCI BDFs)
- `memory`: host_pool_mib, host_kv_mib,
  helper_budgets_mib (in helper order)
- `handoff`: shm, max_rows, small_rows, small_lanes (up to four ascending
  pre-queued row counts, instead of small_rows; unstated, one lane), moe_down_tile (no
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
The `engine.model`, `engine.radiance_home`, `handoff.heat`, `handoff.heat_form` and
`handoff.histogram` fields have no portable defaults and are required.
`handoff.heat_form` declares how the heat file ranks experts: `hot-first` (max minus the route count; the shipped seeds)
or `counts` (raw route counts, as a profiling run writes them). A file is never read in a form it did not declare.
Use `handoff.histogram = "off"` to disable recording. Values for heat
and histogram should be supplied as paths from the site/profile.
For example, for a read-only explanation:

```
bc-serve --explain --set engine.model=/models/model.rad \
  --set engine.radiance_home=/runtime \
  --set handoff.heat=/data/heat.hot-first \
  --set handoff.heat_form=hot-first \
  --set handoff.histogram=/data/heat.live
```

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

`bc-serve explain CONFIG --configs layouts/radiance/production --site SITE --model-root ROOT [--set key=value] [--json]`
inspects the effective RSC12 named configuration using the **same native
detector, config loader and resolver** as `serve/start CONFIG`. It starts no
children and does not measure a plan. In text mode it
prints engine/helper counts and each provenance record; JSON includes
`config`, `values`, `provenance`, `hash` and the resolved template
`manifest`. An unknown config, unknown option, extra positional argument or
`--set layout.name=...` override is refused rather than silently selecting
another layout.

**Design source:** RSC12's one named configuration plus provenance and RSC02's
single native resolver. **Difference from the retired interfaces:** this is
not a Python `bigcherry serve explain` wrapper and does not derive defaults
from a shell option parser. The existing `bc-serve --explain`
remains a lower-level, site/profile-oriented resolver inspection; no
compatibility flags are introduced. `bc_serving_test` execs the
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
helper and bc-serve builds, the config's name and YAML bytes, site, profile,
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
measures. The old `--set layout.name=...` serving path remains on its original
planner.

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
`[[config.NAME.helpers]] budget_mib`. Named variants, site files, and
recorded `--set key=value` values are resolved with source provenance;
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
`bc-serve records-rekey [--dry-run] CONFIG --work-root DIR --model-root DIR` (plus whatever `--set`, `--configs` or
`--native-config` its start passes). It reads the config as `explain` does (no card is used) and prints `re-keyed`
(`would re-key` under `--dry-run`), `already new` or `no stored plan`. The old entry is removed only after the new one is
written; running it again changes nothing. Serving never computes the old key.

## Converting stored manifests (records-migrate)

Stored measured manifests written before the helper's private GEMV was removed carry `spec.handoff.transport.gemv_large_rows`,
`spec.processes.helper_common.gemv` (and a helper's `settings.gemv`); the strict reader refuses those fields and serving has no
reader for the old form. `bc-serve records-migrate --root DIR [--root DIR ...] [--apply]` converts them once, by hand. Without
`--apply` it writes nothing and prints, per root, how many stored manifests it found, how many are already current, how many it
would convert and which would fail the strict re-read. With `--apply` it drops the fields and rebuilds what follows from the
bytes: the manifest's plan `cache_key` and `content_digest`, the sibling `.s8-evidence.json` `manifest_digest`, and the `digest` and
`s8_digest` of the `.replay-index.json` beside it and of any named-config index in the root that names the run directory. The
measurement itself (plan cache entries, owner receipts, the static key) is not touched, so no plan is lost: the removed field
leaves the static inputs, so the next start finds the stored plan `carried` (sealed again without a card measurement). A second
`--apply` changes nothing. A manifest that fails for another reason (for example one written before `heat_form` became required)
is reported and left as it is. The live-policy stores need no conversion: `measured_under` is provenance, never matched.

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

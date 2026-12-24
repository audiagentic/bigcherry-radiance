# RHP16 per-plan live-policy calibration

The calibration store is a TOML file with `schema_version = 1`, supplied with `bc-serve --calibration FILE` or found as
`live-policy-calibration.toml` in the work root. It holds resource `[[entry]]` parameters and `[[live_policy_record]]`
rows. A record holds `kind = "radiance.live_policy"`, `layout`, `objective`, `seeded`, `evidence`, its `identity`, what it
was `measured_under`, its `provenance`, the measured `costs` and `priors` (and `costs_absent`, `priors_absent`), and the
earlier measurements of the same identity in `history`:

```toml
[[live_policy_record]]
kind = "radiance.live_policy"
layout = "flashnext-4gpu"
objective = "balanced"
seeded = "2026-12-15"
evidence = "bc-serve calibrate"

[live_policy_record.identity]
engine_cards = [{arch = "gfx1201"}]
helper_cards = [{arch = "gfx1100"}, {arch = "gfx1100"}, {arch = "gfx1030"}]
model = "flash-next"

[live_policy_record.costs]
txn_p50_ns = 1593403198
# ... txn_p95_ns, copy_bytes_per_s, lane_lost_ns, abort_quiescent_ns

[live_policy_record.priors]
hot_set_k = 5931
# ... the other measured quantities in the table below
```

`costs` are what one transaction costs on this layout (`txn_p50_ns`, `txn_p95_ns`, `copy_bytes_per_s`, `lane_lost_ns`,
`abort_quiescent_ns`); `priors` are every other measured quantity.

All measurements are integers. Only `lane_lost_ns` and `heat_watermarked` can be zero. An unobserved
quantity must have an explicit reason in `costs_absent` or `priors_absent`;
partial records are preserved but cannot derive a production live policy.
A valid but incomplete or non-derivable record (including an unresolvable
noise window or out-of-range budget) **never blocks production serving**:
`bc-serve` omits `live_policy`, writes the record identity and specific reason
on stderr and under the existing `/spec/handoff/placement` manifest provenance
record. A malformed file or row is reported the same way (see Store identity).

| Required measured field | Meaning and units |
|---|---|
| txn_p50_ns, txn_p95_ns | Committed transaction wall time, ns |
| copy_bytes_per_s | Slowest receiver helper's observed transfer rate |
| heat_gap_max_ns | Maximum consumed heat-delta gap |
| heat_watermarked | 1 if every accepted delta has a complete observation watermark; 0 if any accepted delta lacks it |
| hot_set_k | Tail capacity / expert stride |
| marginal_error_ppm, marginal_observations | Marginal expert sampling error and the observations it is computed from: the retained heat intervals within one drift half-life of the newest, pooled (both from the same counts; absent until the half-life is observed, never extrapolated) |
| drift_half_life_observations | Measured top-K overlap half-life |
| observation_rate_per_s | Observations per second |
| tail_share_gain_ppm | Positive predicted tail-share reduction from a committed plan |
| tail_lane_service_ns_per_s | Sampled tail service per wall second |
| tail_lane_row_ns | Same-interval tail large-lane service ns / completed routed rows (ns/row), via RESERVED ACK |
| lane_lost_ns | Observed quiesce-to-reopen downtime (zero permitted) |
| effect_rows_per_s | Observed sampled-lane routed rows per wall second |
| effect_noise_max_ns | Maximum absolute quiet-window difference; **not** a statistical quantile |
| effect_row_noise_ns | Diagnostic per-row dispersion σ (not used to size a correlated window) |
| effect_window_noise_ladder | Array of [routed rows, RMS adjacent-window fractional difference in ppm] of r = tail ns/row / row-weighted mean peer ns/row, over the same published service windows; at least three measured lengths spanning a lab cadence |
| abort_quiescent_ns | Optional abort-to-quiescent p95, ns |

The helper accumulates consecutive quiet-window per-row means and their actual routed-row
counts. For each signed delta of two adjacent means of sizes n_previous and
n_current, it records `delta / sqrt(1/n_previous + 1/n_current)`. The SD of
these normalized deltas estimates per-row σ; for equal-size n this is
`SD(delta) * sqrt(n/2)`. This is actual observed dispersion, not a configured
gate count. A positive observed quiet deviation and at least two variable
signed comparisons are required for convergence. The helper cannot see the objective
false-revert rate, so the measured maximum (renamed from `effect_noise_quantile_ns`) is
retained as a diagnostic only. It is not a false-revert quantile and does not
rescale the fractional quiet-window noise at the effect gate.

`calibration.live_policy.transaction_effect_windows` (T) and
`calibration.live_policy.false_revert_rate_ppm` (α in parts per million) are
**declared objectives**, never helper measurements. The removed record fields
`effect_window_samples`, `effect_quiet_windows` and
`noise_false_revert_rate_ppm` are refused, not silently accepted.

## Derived policy

With α = false_revert_rate_ppm / 1000000, let z(α) be the two-sided
Gaussian quantile defined by `erfc(z/sqrt(2)) = α`. The gate compares
**relative service** `r = (tail lane service ns / tail routed rows) /
(sum(peer lane service ns) / sum(peer routed rows))`, using all other
policy-enabled helpers and the same published sampling interval. The
peer denominator is the **row-weighted mean**, not a mean of helper
ratios. Large and small lanes remain separate.

Let `g = tail_share_gain_ppm / 1000000`, the committed plan's predicted
*fractional* tail-share reduction. Assuming tail per-row service is
proportional to predicted tail share and that the peers' row-weighted
per-row service remains unchanged after moving, `r_after = r_before * (1-g)`,
so the predicted **fractional reduction in r is g**. This is a model
assumption, not an observed per-row saving. The earlier absolute prediction
`E = ceil(tail_lane_row_ns * g)` cannot be used as a verdict against a
workload-wide shift, since all helpers can become slower together.

The helper retains a bounded CPU-epoch-tick history of the same
published tail and peer helper service counters that the effect gate judges. For
geometrically increasing routed-row lengths L, starting at the largest
single observed tick and continuing only while at least four disjoint
windows fit, it computes RMS fractional differences between consecutive
non-overlapping window ratios r (tail ns/row divided by peer row-weighted ns/row). At least three differences per length
are required; the worse measured lane class sets each point. It emits
`effect_window_noise_ladder = [[L, noise_ppm], ...]` with at least three
lengths spanning one lab cadence. Otherwise the ladder is absent
with a named short-series reason and cannot activate the effect gate;
production may still derive the planner policy with `effect_gate=false`.

Let `f = g` be the predicted relative effect on r.
The smallest *observed* L satisfying `noise_ppm(L)/1e6 * z(alpha) <= f`
sets `effect_window_samples`. At that L,
`p = erfc(f / (sqrt(2) * noise_ppm(L)/1e6))` (p=0 if noise=0), and
the minimum positive k satisfies `T * p^k <= alpha`. Gaussian window
tails and independence of successive crossings remain assumptions;
**routed rows are not assumed independent**. If no measured L resolves
f, derive `effect_gate=false` with the unresolvable-ladder reason in
provenance. The planner policy remains active; no shorter fictitious
window or i.i.d. extrapolation is substituted.

Let `W = ceil(L * 1e9 / effect_rows_per_s)`; the legacy
`effect_window_samples` control counts routed rows. Cadence is
`txn_p95_ns + k * W`, growing to fit the chosen measured length and
every required quiet comparison. The same derived cadence feeds
heat-age, sample-count, eligibility and revert TTLs.

- cadence_ns = transaction p95 + k * W, never capped to an earlier
  shorter cadence. The ONE-transaction byte allowance is
  min(slowest helper budget, copy_bytes_per_s * transaction p95 / 1e9),
  not T times the window copy allowance; max_moves = floor(bytes / stride).
- min_residency_ns = (committed transaction p95 + observed lane downtime) /
  (predicted tail-share gain * sampled tail service per wall second).
- half_life_observations_milli = 1000 * top-K drift half-life observations:
  the helper applies exp2(-routed_observations / half_life), not a heat-window decay.
- max_heat_age_ns = cadence + largest accepted heat-delta gap.
- Let H = min(marginal observations, drift half-life observations): the heat
  the planner can hold before the hot set moves on. margin_ppm =
  ceil(marginal_error_ppm * sqrt(marginal observations / H)), the multinomial
  sampling error of the k-th hottest expert's share over H observations (never
  below the measured error); no workload shift is treated as noise.
  min_samples = ceil(H / ceil(observation rate * cadence)), in accepted heat
  WINDOWS, not routed requests. Using the whole calibration's error as the
  margin made the gate demand the whole calibration's sample, which grows with
  calibration length (production calib: 522 windows, 43 min, against a 7.4 min
  drift half-life; zero proposals).
- abort_cooldown_ns = max(max_heat_age_ns, measured abort-to-quiescent or cadence).
- Let recovery = (k + 1) * W: the quiet gate needs its initial window plus
  k consecutive comparisons after an abort or effect judgment.
  learned_eligibility_ttl_ns = max_heat_age_ns + recovery, and
  effect_revert_ttl_ns = max(drift half-life / observation rate, learned TTL,
  transaction p95 + min_residency_ns + cadence). The revert ban survives
  the rollback and the earliest per-expert residency-expired retry.
- effect_window_samples = n **routed rows** (the legacy member name is
  retained in v1); effect_min_quiet_windows = k.
- effect_noise_multiplier_milli = ceil(1000 * z(alpha)). The effect gate
  already compares fractional rates against fractional observed quiet noise;
  dividing absolute service-time noise by E multiplied noise twice.
  Both the quiet fraction and verdict compare the tail/peer service ratio r,
  whose predicted fractional effect is g; the legacy measured absolute
  per-row sigma is diagnostic only; variable request sizes would inflate
  noise by mixing 27K-row prefills and short decodes if divided by requests.

| Derived effect setting | Inputs | Rule |
|---|---|---|
| effect_window_samples (routed rows) | observed relative-service ladder, predicted tail-share gain g, declared α | smallest measured L with `noise_ppm(L)/1e6 * z(α) <= g` |
| effect_min_quiet_windows | selected window noise(L), predicted fractional effect, declared T and α | minimum k with `T * p^k <= α`, using the measured-window Gaussian crossing probability |
| effect_noise_multiplier_milli | declared false-revert fraction alpha | `ceil(1000 * z(alpha))` |

Equivalent observed noise ladders from different configured gate
windows derive the same n, k and multiplier. The legacy row-σ
diagnostic and observed quiet-window maximum may differ, but neither
determines the selected window length.

Each emitted policy setting has `origin = derived` provenance. A record
missing **planner-required** evidence (transaction time, helper copy rate,
heat-gap, marginal error/observations, drift, tail gain/service or lane
downtime) omits the policy; serving continues without live placement.
Effect-only evidence (`effect_rows_per_s`, `effect_noise_max_ns`,
`effect_row_noise_ns`, `effect_window_noise_ladder`) may instead be
absent with explicit reasons. In that case the derived policy stays active
with `effect_gate=false`; the gate-specific window and quiet controls
are inert positive v1 schema values (1, 1), not alleged measurements.
Cadence derives from max(transaction p95, observed heat-feed gap),
with no imaginary quiet wait;
heat age, samples, residency, margin, move caps and TTLs still derive from
planner evidence. A non-judgable lane (tail LARGE with no peer LARGE
rows on flashnext-4gpu) is never compared using absolute tail service.
The gate-off provenance records why the relative effect cannot be
judged, and that margin, residency and move caps bound churn.

The policy derives `accept_unwatermarked_heat`
from the measured `heat_watermarked` (zero means allow the authenticated
histogram-file feed; one means refuse unwatermarked deltas). RHP02's
watermarked engine producer changes the feed, so a record measured on the
histogram-file feed should be measured again. It leaves
protected_layers empty until model metadata supplies globally protected IDs
(the helper separately guards missing weights).

The synthetic quiet-window, drift and lane-service fixture measurements in
`live_policy_test.cpp` are test inputs, not production hardware evidence.

## Store identity

A record is found by plain equality of its `identity`: the architecture of each engine card and each helper card in role
order, and the model's name (the file name of the model container, without its extension). Layout name, service objective,
power profile and applied settings, card VRAM and PCI addresses, heat period, helper and remote-service settings, and
engine build are not part of it. The policy is derived from the record's measurements with the **current**
configuration's objective, budgets and expert stride.

There is one record an identity. A later measurement becomes the active one and the earlier one moves whole to `history`;
a partial measurement beside a complete one goes to `history` without displacing it. Nothing stored is dropped. `history`
is not read by serving; to go back to an earlier measurement, exchange its tables with the active ones.

What a record was measured under is kept as provenance and never matched: `measured_under` (layout, objective, power
profile with a digest of applied settings, cards with addresses and helper roles, heat period, helper and remote-service
settings) and `provenance` (source plan, engine build, revision, run). A start that uses a record logs one line naming
it, what it was measured under, what it is derived for, and whether those conditions differ. A measurement taken under
other conditions can be less accurate for this start; the line is how that is seen.

`bc-serve serve`, `start`, `quality` and `explain` read `live-policy-calibration.toml` in `--work-root` when it exists.
`--calibration FILE` overrides it. There is no other location. Calibration is optional and never fails a start, whichever
store is used: a `[[live_policy_record]]` row that is refused (an unknown key, a second record of one identity) is skipped
with its reason and the other rows still count; a `[[entry]]` that is invalid is skipped with its reason and the release's
seeds and the other entries apply; a file that cannot be read or is not TOML is reported and the start serves on the seeds
without a live policy. The reasons are on stderr and are the manifest's policy skip reason. A store file is never
rewritten by a start. Only a path that is not a regular file is not used. The writer's own check of a record it just wrote
(`calibrate`, ingest) stays strict. Memory-safety refusals do not depend on the store.

The one stored measurement that depends on the heat period is `heat_gap_max_ns` (the largest gap between accepted heat
deltas). When the current period is longer than `measured_under.histogram_period_s`, the derivation adds the difference;
a shorter one (or a record that does not state its period) keeps the measured gap. The other measurements are times,
sizes, counts of routed observations and rates per second.

## Converting an older store

Stores written before the identity form keyed each row by a hash. Serving does not read such rows: a start says so once,
naming the store and this command, and serves without a live policy.

```sh
bc-serve calibration-migrate --store FILE --model-root DIR --layouts-from DIR --dry-run
bc-serve calibration-migrate --store FILE --model-root DIR --layouts-from DIR
```

`--model-root` is the directory of the `.rad` models (a stored model digest becomes the file's name) and `--layouts-from`
the config directory (a row that stored no cards takes those of its layout). Every earlier row is kept whole, the newest
complete one of an identity active and the others in its `history`; a row whose identity cannot be resolved keeps an
`unresolved` identity that nothing matches until it is edited. The command writes a read-only backup first, checks that
the converted store carries every measured value, and changes nothing on a second run. A release older than this one does
not read the converted store; restore the backup to go back.

### Calibration bounds and drift retention (RHP16 step 5 follow-ups 13-14)

Helper 0 lists unmet planner measurements in a deduplicated
"calibration waiting:" line with specific reasons. The watchdog cannot
start at the initial heartbeat or a heat baseline: its first basis is
accepted heat deltas with a positive measured inter-delta gap and a
retained drift snapshot. Copy-ACK requires the first committed transaction;
tail service and lane-loss require the first non-revert committed transaction
involving the tail. A condition with no measurable opportunity has no
expiring deadline, even if the process has run for a long time.

Once armed, each missing condition has its own no-progress watch, bounded
by the larger of measured heat gap, policy cadence and maximum heat age,
multiplied by the drift ring capacity. The duration freezes on arming;
later heat gaps cannot extend it. Progress in that *specific* missing
measurement renews the watch, whereas unrelated activity does not.
Effect-only missing evidence follows the same basis and tracks its own
quiet/ladder progress; the relative publisher timeout also cannot arm
before the accepted heat feed. On expiry, a partial record contains actual
observations and explicit absent entries. Valid partial planner records
serve without live policy; malformed records are reported and skipped. Effect-only
absences can instead derive an effect-gate-off policy when planner inputs
are present.

The drift series retains source-interval route counts with growing
observation-count spacing, adaptively thinning its bounded ring in
pairs. The newest source interval remains available for comparison
without overwriting the spaced samples. The measured route rate and
ring capacity determine the initial spacing, and the observed span
determines subsequent coarsening, independent of evaluation cadence.

## Owner ingest (off by default)

A session given a calibration store path (`Session::calibration_ingest_store`; empty is off, and no start sets it yet)
watches helper 0's log for the single `RHP16_CALIBRATION_JSON` line and stores it with provenance taken from its own
running manifest (`live_policy_target_from_manifest`, `CalibrationWatch`). The first complete marker line decides, once.
The writer keeps one record an identity and moves the earlier measurement to its `history` (Store identity). A store with
rows in an old form is not written. A store that cannot be written, or a record that is refused, is a warning on stderr and a
`calibration_ingest` event in the session record, never a serving failure.

A record that settled through a timeout is not filed. The helper separates settling from qualifying: a record is qualified
only when the planner evidence did not stall and any absent effect judgement is structural (the layout cannot be judged), not
a timed-out or non-converging effect signal. Otherwise it prints `RHP16_CALIBRATION_UNQUALIFIED_JSON` (the reasons and the row
it would have filed) in place of `RHP16_CALIBRATION_JSON`, adopts no derived policy, and the owner writes the row and reasons
to the sidecar `<store>.unqualified.toml` (overwritten each run), prints its path with the reasons, records a
`calibration_ingest` event with status `unqualified`, and ingests nothing. The store is unchanged.


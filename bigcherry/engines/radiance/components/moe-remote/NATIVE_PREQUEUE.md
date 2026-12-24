# Native helper prequeue (ENG11)

The prequeue compiles into the helper whenever the core carries the managed device weight-table ownership patch
(`rad0102_native_device_weight_tables`, promoted and composed into the managed Radiance source); a stock core
compiles it out and retains the original non-prequeued native helper path. There is no build option. Whether a helper
uses it is the manifest field `spec.processes.helper_common.runtime.prequeue` (`auto` or `off`), set with
`x-bigcherry.handoff.prequeue` (default `auto`): `auto` takes the prequeue where the helper qualifies (below) and the
original path otherwise, and logs which; `off` never takes it. A weight-table claim that is refused is not a
fault: the lane takes the original path. Only a failure after a claim faults the helper.

The prequeue takes IQ8R, IQR and W4NL64 helpers with power save enabled (W4NL64 has not run on a card), without forced
moves or a placement policy. Only small lanes are pre-queued: the
large-lane combine is not part of it. The native MoeQ program still chooses
existing registered device rows. Only the mailbox front/finish and
native-input staging are new; there is no alternate expert GEMM launcher.

After preparation, the helper warms each small native lane, drains its
stream, and claims its existing native weight-table allocations. It then
maps the current resident generation's tables (including inert pointer
slots for unrouted experts) and leaves them device-owned until shutdown.
The queued front reads the published request on device, checks the
placement bank/epoch, route bounds, ownership and duplicated token/slot
assignments, and updates the claimed table before the native program
executes. The completion kernel publishes only requests that passed the
cancel/publication fence. A canceled queued wait cannot publish results.
The existing small-lane park path first narrows the mapped publication
limit, releases outstanding waits and drains the stream, then re-arms
the limit. Native contexts and resident weight views are destroyed only
after stream synchronization.

The CPU-only Claim contract checks generation matching, monotonically
queued requests, cancellation limits, and refusal to re-arm or release
before a drain. Set `x-bigcherry.handoff.prequeue: off` to compare with the
original path on the same build. Qwen4 whole-expert splitting is a separate
model opt-in; `prequeue: auto` does not select it.

**Live placement (RHP11):** `Claim::retarget(bank, epoch, stable, valid_bank)` moves a drained, idle claim to
a newer generation (epoch must advance; refused while a wait is queued, while cancelling, unstable, or released), restarting
the sequence as `arm` does. At a placement commit the migration participant calls `Operations::retarget_bank` right after
`activate_bank`; every lane is then parked and drained (the helper acknowledged the drain before COMMIT), so the runner
rebuilds each prequeue lane's source and live tables for the new resident generation and retargets its claim. A claim that
refuses fails the commit: the helper does not acknowledge COMMITTED and a retry repeats only the retarget. The prequeue now
qualifies with epoch cycling; the placement policy and forced moves still disable it until a card run covers them.

## Hardware evidence and limits

[RUM47 step B](../../../../docs/evidence/2026-12-10-rum47-native-prequeue/README.md)
compared `off` and `auto` on one static Qwen4 IQ8R whole-expert helper layout.
Greedy token IDs matched in sequential runs. In the interleaved concurrent
canary, each `auto` output matched one already seen with `off`. All six
cancellation rounds completed the remaining streams, and subsequent requests
returned the same IDs as before cancellation. This does not cover live
placement, a second helper, 262K sessions or managed DFlash2 throughput.

## Card-free receipt (2026-12-09)

- The managed rad0102 source rebase check reported 44/44 clean, no failures.
- The C++17 native prequeue contract passed with -Werror and -DNDEBUG.
- Existing cancellation and completion host contracts passed (60 and 23 checks).
- The two Python default-off/opt-in admission tests passed.
- The helper HIP translation unit compiled and linked ON and OFF for gfx1201, gfx1100 and gfx1030 against a preexisting device-table-patched core. This was the card-free check before the hardware run above.

# Host exchange libraries

## Summary

The exchange libraries provide host-memory collectives for multi-rank engines on gfx1100 and gfx1201.

## Outcome

Managed multi-rank starts add both providers automatically if neither is named.
Multi-rank engines load the exchange provider for each participating engine
architecture before its ordinary kernels. Use libexchange_gfx11 on gfx1100
and libexchange on gfx1201. Single-rank engines need neither library.

## Detail

Both providers use the ten host rows in kernel-shared/exchange, for groups of two and three ranks. The rows' size limits set
the number and order of rendezvous instances, so a change to them must reach every card's library at once.

The build makes its own copy of libr4d's sources and applies the block rules in kernel-shared/exchange to three files. Upstream's
files stay as they are, and a rule whose text upstream changed stops the build.

| Rule file | What it adds |
|---|---|
| rad_ar_entry.h.rw | one rendezvous for both libraries (share.h), link weights at three ranks, the hand-over of decode-sized messages from the one-shot to the two-shot, pieces and duplex weights, the reduced shard written once, the coded exchange (coded3.h) |
| r4d_ar_twoshot_Nrank_exact.hip.rw | the three-rank two-shot's kernel and launch for the same (coded3.inc) |
| r4d_ar_oneshot_2rank_exact.hip.rw | a buffer that cannot be cleared is freed |

exchange.h declares what these files use beyond libr4d's headers. ar_tunables.h holds the settings: upstream's and the `ts_*`
ones of the three-rank form. Measured gains are with the patches these rules replace (rad0021, rad0024, rad0032 and rad0033 in
patches/archive). The gfx11 copy also gets the store wait that gfx1100 has. Only host exchange rows are registered.

Both libraries export the 2.14 scratch hooks `r4d_ar_park`, `r4d_ar_parked_bytes` and `r4d_ar_restore` from the
rewritten upstream entry unit. Each operates on its own instance cache. A shared rendezvous does not combine the
two caches. On a mixed engine, check the freed bytes per device and restore both providers before reusing the group.

Ranks meet in a named slot of the engine (rad0017). Its key, BC_EXCHANGE_KEY in core/plugin/bc_shared_slot.h, carries the
protocol's version. Raise it when the protocol or the slot's layout changes.

### A kernel list without the exchange library

bc-serve refuses such a start before the engine runs ("kernel list lacks topology plugin"). An engine started by hand with an
incomplete list takes libr4d's or libr3d's own rows on that rank. Those wait in another place, so the start ends after 60
seconds with an error. It does not run on.

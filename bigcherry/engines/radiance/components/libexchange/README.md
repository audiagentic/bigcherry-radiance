# Host exchange libraries

## Summary

The exchange libraries provide host-memory collectives for multi-rank engines on gfx1100 and gfx1201.

## Outcome

Managed multi-rank starts add both providers automatically if neither is named.
Multi-rank engines load the exchange provider for each participating engine
architecture before its ordinary kernels. Use libexchange_gfx11 on gfx1100
and libexchange on gfx1201. Single-rank engines need neither library.

## Detail

Both providers use the eleven host rows in kernel-shared/exchange. Keep the
eight-rank row even on smaller groups. Its 8,193-element boundary affects
the number and order of rendezvous instances built on every rank.

The exchange entry points still use the composed libr4d sources, including
the shared fused quantizer launch and its group-size helper. Only the host
exchange rows are exported. The gfx11 build applies the existing store wait
rewrite. The host mailbox protocol and the engine slot are unchanged.

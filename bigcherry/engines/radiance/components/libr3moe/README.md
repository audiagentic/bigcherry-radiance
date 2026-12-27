# libr3moe

## Summary

The engine-side mailbox of the remote-MoE hand-off: the publish, merge, inject and observe kernels, one library per engine card (`libr3moe.so` for gfx1201, `libr3moe_gfx11.so` for gfx1100).

## Outcome

A layout with helpers lists the library of each engine card; `archs.yaml` names it (`mailbox:`).

## Detail

Both libraries are built from one source (KSR08) and link to `helpers/libbc_moe_host.so`, which holds the shared segment and the one live generation, so ranks of two card types share one ledger. The host side and the helper process are in `../moe-remote`, whose CMake includes this directory.

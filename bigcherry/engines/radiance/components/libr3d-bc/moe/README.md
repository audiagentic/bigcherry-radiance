# XTX routed experts

The family build unit lists the registration tables and layout, generates the routed expert wrappers and checks whether the architecture supports grouped ownership. The parent registers the families in plugin order.

The component root keeps four files used across build units or sensitive to their paths.

- RadAddPlugin derives the compilation unit ID (`-cuid`) from each source path. Moving `w4_gemv_row.hip` or `moe_mxfp4_gate.hip` would change those IDs.
- The layout and `native/r4d_moe.hip.rw` both use `moe_i8_tile.h`.
- The registry includes `grouped_quant_and_gdp_rows.h` when the architecture supports grouped ownership.

## Grouped MXFP4 on gfx1100

The sorted output has one row per route. Up to 640 routes the small
launcher receives the original arguments, including `no_zero_tail`.
For larger batches Radiance 2.14's native launcher refuses that hint.
The host wrapper omits it on a private copy so the launcher can zero
unused rows as it did in 2.13. Peer routes have negative gather indices
and the clamped activation uses the local expert end. Other parameters,
including the total expert count, retain their original order and values.

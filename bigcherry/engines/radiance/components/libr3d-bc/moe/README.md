# XTX routed experts

The family build unit lists the registration tables and layout, generates the routed expert wrappers and checks whether the architecture supports grouped ownership. The parent registers the families in plugin order.

The component root keeps four files used across build units or sensitive to their paths.

- RadAddPlugin derives the compilation unit ID (`-cuid`) from each source path. Moving `w4_gemv_row.hip` or `moe_mxfp4_gate.hip` would change those IDs.
- The layout and `native/r4d_moe.hip.rw` both use `moe_i8_tile.h`.
- The registry includes `grouped_quant_and_gdp_rows.h` when the architecture supports grouped ownership.

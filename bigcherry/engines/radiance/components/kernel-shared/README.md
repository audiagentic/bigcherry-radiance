# kernel-shared

Source that more than one kernel library compiles, each for its own card. It builds no library of its own and holds no policy and no model names
(docs/reference/engines/radiance/KERNEL_LIBRARIES.md, rules 2 and 6). Every file is listed in `engine.toml` `repo-inputs`.

- `iqr/`: the owned IQR GEMM rows (`iqr.cmake`: `bc_add_iqr_rows(target)`), built by libr4d-bc (gfx1201) and libr3d-bc (gfx1100). Its units are tracked
  in `../libr4d-bc/origins.toml`. The gfx1100 path still includes `shim/bc_gfx11_i8.h` (GLM11).
- `mxfp4/` holds the group-32 activation constraints and the fused operand shape extractor for `libr2d-bc` and `libr3d-bc`. Both build against the same pinned upstream row table.
- `generic/` builds the upstream generic fallback under the plugin name for each card. Both `libr2d` and `libgeneric-gfx11` include `bc_generic.cmake` and call `bc_add_generic(name targets)`.
- `host/registry.cpp` registers the rotated input quantiser and the component's extra rows for `libr2d-bc` and `libr4d-bc`. Each component compiles upstream `libr4d/r4d_shapes.cpp` directly.
- `w4/` holds the W4 GEMV launch, host row contract, per-card row bands and decode kernels for all three card libraries.

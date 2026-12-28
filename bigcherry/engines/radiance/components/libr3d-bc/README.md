# libr3d-bc

## Summary

BigCherry's RDNA3 (gfx1100) IQ8R tiled and Hadamard FP8 activation override library. To preserve
decode performance, configure `server.kernels` in the order
`libr3d-bc`, `libr3`, then `libr3d` (if included). Upstream source
is compiled unchanged, except libr4d's int8 GEMM unit (below), which is built from a rewritten copy.

It also builds the owned IQR GEMM rows (`bc_gemm_iqr_nt_m64`, `bc_gemm_iqr_tiled`) for gfx1100, for the 4-bit bf16 table and the 5-bit row-f32 trellis
(`../kernel-shared/iqr`; one table and one unit, built once per card).

## Outcome

`had_quant_act_fp8_bc` (bf16, `group=128`,
`n % 128 == 0`) is libr4d's entry from `r4d_quant_act_fp8.hip`, as in libr3: its scales leave the sqrt(128) of the unnormalised transform to the
stored weight scale. An earlier own launcher over libr3d's kernel divided it out a second time (docs/evidence/2026-12-08-rcs29-had-quant-fp8-scale).

`hc_read_e4m3_bc` and `hc_write_read_e4m3_bc` are upstream libr3d's rows, unit and hooks, registered here so that they are reached ahead of
`libgeneric_gfx11` (GLM11 C1).

Also registered (RCS29):
`gemm_i8a8_*_bc` / `gemm_iq8r_*_bc` rows over libr4d's `r4d_gemm_i8a8` unit with libr4d's own layout hooks
(`dense/i8a8_rows.cpp`, `i8a8.hip` generated in the build). That unit is built from a copy of libr4d made by
`engines/radiance/rewrite/r3_rewrite.py` with the block rules in `native/` (12 statement-level blocks in the unit, 2 in the
prefill header it includes) through the standalone shim `bc_gfx11_compat.h` + `bc_gfx11_i8.h`; its device code is
byte-identical to libr3's. The same rules still sit in libr3, which keeps serving the shipped configs until the cutover;
`test_i8a8_unit_in_libr3d_bc.py` keeps the two copies equal.

`quant_act_i8g_bc` and `had_quant_act_i8g_bc` (`vision/quant_vit_rows.cpp`) serve libr4d's `r4d_quant_act_fp8` unit through `had_quant_act_fp8.hip` with the gfx11 conversion header (RCS29 S08e part 2). The vision tower's `attn_vit_h72_bf16_bc` and the IQ8R quantiser `had_quant_act_iq8r_bc` are gone (RUM32 D3-2): stock libr3d serves both, no slower.

`moe_gemm_iqr_bc` serves libr4d's `r4d_moe_iqr` unit unchanged (`moe/moe_iqr_rows.cpp`, `moe_iqr.hip`). The unit calls
four run-map helpers that libr4d defines inside its MoE unit `r4d_moe.hip`, which is built here too (`units/moe.hip`).

`moe_gemm_w4a8i8_bc` and `moe_gemm_i8a8_bc` (`moe/moe_w4i8_rows.cpp`) are the int8-activation rows of that unit (dtype `w4nl64a8i8h` is what
Flash-Next's routed experts use). The unit is libr4d's text with libr3's rewrite (`native/r4d_moe.hip.rw`): the native E4M3 W4 form the gfx1100 MoE
helper serves, chosen per launch from the worker defaults or engine snapshot (`r3_moe_settings.h`), and the allocation extent of the activation tile in shared
memory, sized for halves (removing it makes Flash-Next's gate_up projections 1.8 to 2.5 percent slower, `docs/evidence/2026-12-07-rcs29-moe-w4i8-ab`).
The form's helper functions are `shim/bc_moe_native.h`. `moe_gemm_w4a8_bc` and `gated_had_quant_fp8_bc` (`moe/moe_helper_rows.cpp`) are the rows that helper
selects (`docs/evidence/2026-12-08-rcs29-helper-rows`).
`r4d_cfg_gemm` (libr4d defines it in the row table, not built here) is `r4d_cfg.cpp`. Exit: RUM42 steps 1 and 5.

`had_quant_act_fp8_bc` (`moe/wfmt_rows.cpp`) is the Hadamard-rotated E4M3 quantiser the gfx1100 MoE helper selects (libr4d's descriptor, unit `r4d_quant_act_fp8`; `docs/evidence/2026-12-08-rcs29-wfmt-rows`). The MXFP4 GEMM rows, `quant_act_fp8_bc` and `rmsnorm_had_quant_i8g_bc` left with the 27B q4bc, q6 and q6bc configurations (RUM42; restore point: tag `archive/rum42-27b-mxfp4-configs-20261213`).

The five `attn_prefill_h256_gqa6_*_bc` rows (`attention/attn_prefill_rows.cpp`: E4M3, the opt-in qk8/pv8 forms and bf16) are the paged-prefill attention rows of libr4d's unit
`r4d_attn_paged_h256_gqa6` (built in `units/attn.hip`). The unit is libr4d's text with rad0051's gfx11 native implementation
(`BC_LIBR3_NATIVE`, `O_R3NATIVE`, both defined in `shim/bc_attn_native.h`, owner rad0051; the r3_-named helpers those headers call are
`shim/bc_gfx11_attn.h`), plus the launch-site blocks of `native/r4d_attn_paged_h256_gqa6.hip.rw`: the native or the original instantiation is chosen
per launch from the `attn_native` serving setting (`bc_engine_settings_snapshot()`, the plugin's one accessor call). No owned launcher replaces them:
the choice is inside the static `prefill_launch` template, which also owns the geometry, the split count, `CHK()` and `prefill_combine()`. The E4M3 cache is read through `shim/bc_attn_fp8_f16.h`: libr4d's unchanged `r4d_dt16.h` plus an explicit specialisation of `fp8x8_to_16x4w<DT16<1>>`, the direct E4M3-to-f16 conversion of `bcg_e4m3_f16.h` (our copy of libr3's conversion until libr3 goes). Device code of all 123 kernels of the unit (prefill and decode) and the host code of every entry point match libr3's build of the same unit. `r4d_cfg_split` is `r4d_cfg.cpp`. Exit: RUM42 steps 2 and 3.


## Detail

Each family has a `units.cmake` file in `dense/`, `residual/`, `attention/`, `kv/`, `vision/` or `moe/`.
The parent keeps one plugin and controls registration order. The [MoE unit](moe/README.md) groups
`moe_bf16_rows.cpp`, `moe_helper_rows.cpp`, `moe_iqr_rows.cpp`, `moe_w4i8_rows.cpp`,
`wfmt_rows.cpp` and `moe_i8_tile_layout.cpp`.

Upstream `libhalo/halo_fp8_layout.cpp` (the `halo_rad_*_i8_block` hooks) is compiled directly, as are the libr3d and libr4d shapes, libr4d FP8 layout and fusion hooks. The keyed allocation unit uses default visibility so the core can call `rad_plugin_freed`. The version script limits exports to the plugin ABI.

## Remaining qualification (requires gfx1100)

Verify `M=64` goes to `libr3` and `M=65` goes to `libr3d-bc` with
the library order above. Compare IQ8R layout and numerical hashes against
the engine reference across representative N/K, split_n and TP ranks;
then validate cold/warm latency, throughput and mixed decode/prefill.
Until then this row must not be reported as engine-qualified.

The seven rows of `attention/attn_decode_rows.cpp` retain gqa-6 page-16 prefill/decode, gqa-6 and gqa-4 E4M3 decode, gqa-6 and gqa-4 bf16 decode and windowed gqa-8 int8 decode. The shared scratch dispatcher still references all four geometry units, so their wrappers remain linked.

RUM32 D3-2b retires the rows no shipped graph or helper reaches; see `docs/design/radiance-libr3-row-disposition.md` for the exact list and restore point.

## Owned W4 Gemv row (RUM26 S3c)

`moe_gemm_w4a8_gemv_bc` (`w4_gemv_row.hip`) is the owned W4NL64 Gemv row for gfx1100, selected ahead of `moe_gemm_w4a8_bc` (priority one above). Inside the card's measured
band of M (`kernel-shared/w4/w4_gemv_bands.h`, derived from the recorded harness table `gfx1100.table` by `tools/lab/radiance/w4_gemv_bands.py`: GU and DN M 1-32, where the Gemv
beat the stock row, which is 3.7-6.5x slower at M <= 24) it runs the streaming Gemv kernel of `kernel-shared/w4/moe_w4_gemv_rows.h`; every other M, class or operand form launches
`moe_gemm_w4a8_bc`. The launch is shared with libr2d-bc and libr4d-bc (`kernel-shared/w4/r2_w4_gemv_launch.h`).
The row declares no ceiling on M, on purpose: the remote-MoE helper selects its `moe_gemm_q` row once, at its row capacity, and launches it at
every row count, so the band is chosen inside `launch` (the same in libr4d-bc).

## Packed 16/8 cache at head 256, page 4 (RSC46)

Five rows read and write a `bf16_i8` cache (BF16 keys, INT8 values): two KV stores, and prefill, decode and rotated
gated decode at GQA8 (Qwen4), built from upstream's XTX attention templates by `kernel-shared/packed`. They take only
`bf16_i8`, so a layout with another cache format never reaches them. No production layout uses `bf16_i8` at head 256, page 4
(the 27B and Glimmer use it at other shapes). Served on Qwen4 and Flash-Next at these shapes it is slower than `i8` at
its own settings, because an entry takes 46 % more memory and leaves less room for experts. On Qwen4 it is closer to a
BF16 cache than `i8`, by a twentieth of the arithmetic noise (RSC46). Set
`kv-cache-dtype: bf16_i8` to use it.


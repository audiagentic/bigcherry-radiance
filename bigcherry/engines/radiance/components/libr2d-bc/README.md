# libr2d-bc

## Summary

BigCherry's RDNA2 library for gfx1030, listed ahead of upstream's `libr2d` in a helper's libraries (RUM32 D2-4; the gfx1030 helper's only own library, `libr2` is gone): the rotated FP8 activation quantiser
(`had_quant_act_fp8`, native gfx1030 wave32, four BF16 inputs per lane), the gated Hadamard E4M3 quantiser `gated_had_quant_fp8_bc` (native gfx1030 wave32 in `had_quant_act_fp8.hip`), the gather `moe_gather_bf16_bc` and the routed-expert GEMM rows `moe_gemm_{w4a8,i8a8}_bc`
(`extra_rows.cpp`; libr4d's descriptors, unit `r4d_moe.hip` read from the Radiance tree unchanged and compiled through the compatibility header with
the owned int8 tile `r2_i8_tile.h`), and the owned W4 row `moe_gemm_w4a8_rows_bc` (`r2_w4_rows.hip`): a streaming Gemv form inside the card's measured band of M (kernel-shared/w4/w4_gemv_bands.h, derived from the harness tables; the helper's lane_moe_gemv_w4h2 moved in with its arithmetic unchanged, RUM26 S3a), then the OutputLane and Quad16 many-row forms. No unit is copied or rewritten.

## Outcome

[GLM11 gated comparison](../../../../docs/evidence/2026-12-23-glm11-gfx1030-gated/README.md) measured the native gated kernel against 2120.6.0 on RX 6900 XT. All 216 cases matched and median launch times fell 3.9–29.1%.

Built. The one gfx1030 comparison against libr2 (RUM32 D2-3 window 2) covered `moe_gemm_i8a8` (identical output, time ratio 0.976); that comparison did not cover the W4 rows, gather or gated quantiser (`docs/planning/completed/patching-radiance-upstream/RUM32.md`). The libr2 rows not carried over (IQ2 ggml, activation and kv-store rows, mod4 and E4M3 GEMM) are not selected by any shipped gfx1030 configuration; restore point: the commit before D2-4.

## Detail

The input and gated output quantisers share the FWHT128 and software E4M3 packer. For Flash-Next, each helper row takes 640 gate values followed by 640 up values. Five wave32 groups process one row. The product rounds to BF16 before the transform even if the caller omits the BF16 output. Each group writes a separate FP32 scale. The grouped expert unit still uses `r3_compat.h`.
Settings and coupling are in [component.toml](component.toml).

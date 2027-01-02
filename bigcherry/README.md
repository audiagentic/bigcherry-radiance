# BigCherry's build of Radiance: bc-radiance-2.14.0-r16

BigCherry generates this branch from Radiance v2.14.0 and the
[BigCherry release source](https://github.com/audiagentic/bigcherry/tree/ed574a8cf0c9e04a1eb161a28cdac20ffec1e327).
Submit changes to BigCherry. A later release replaces this generated tree.

The patch commits describe the changes listed below. The `bigcherry/`
directory contains additional sources.
Build with Bash, CMake, Ninja, C++20, Python 3, FFmpeg development libraries
and the ROCm SDK. From the root of this clone run

```sh
bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build
export RADIANCE_HOME="$(realpath ../build/radiance_home)"
```

The engine is in ../build/bin and bc-serve is in $RADIANCE_HOME/bin.
Use CMAKE_BUILD_PARALLEL_LEVEL to limit parallel compilation. The build covers
these GPU targets: `gfx1201;gfx12-generic;gfx11-generic;gfx1100;gfx1150;gfx1151;gfx1152;gfx10-3-generic;gfx1030;gfx906;gfx908`. `--targets` takes a shorter semicolon
list and compiles much faster. Each BigCherry kernel library builds for the
cards in its own declaration, whatever the list says. BigCherry's own release
bundle and its tests cover gfx1201, gfx1100 and gfx1030; the other targets are
upstream's kernels, which BigCherry does not test.

[What each feature does and how to turn it on](docs/BIGCHERRY_FEATURES.md)

[Source at this tag](https://github.com/audiagentic/bigcherry-radiance/tree/bc-radiance-2140.10.0)

Supply your own configurations and heat files. The serving integration tests
use fixtures from the BigCherry checkout. Build here with BUILD_TESTING=OFF.

bigcherryrad-c683d518fb522b70f5433b2897ae307c.tar.gz SHA-256: 4571d82cda39cc5234d8ac7b2b3b993c445938522ce15cb04098db95bb8d260a

## Licensing

BigCherry's files under `bigcherry/` are licensed under the [Apache License 2.0](../LICENSE).

Third-party code retains the licences listed here.

- [`engines/radiance/components/serving/third_party/LICENSE.tomlplusplus`](engines/radiance/components/serving/third_party/LICENSE.tomlplusplus)
- [`engines/radiance/components/serving/third_party/nlohmann/LICENSE.MIT`](engines/radiance/components/serving/third_party/nlohmann/LICENSE.MIT)

## Modified upstream files

- `abi/rad_abi_layout_rows.h`
- `abi/rad_builder.h`
- `abi/rad_op_schemas.h`
- `abi/rad_runtime.h`
- `arch/common/rad_arch.h`
- `arch/common/rad_block_attn_gated_q.h`
- `arch/common/rad_block_dflash1.h`
- `arch/common/rad_block_dflash2.h`
- `arch/common/rad_block_gdn_q.h`
- `arch/common/rad_block_hc.h`
- `arch/common/rad_block_mlp_q.h`
- `arch/common/rad_block_moe_q.h`
- `arch/common/rad_linear.h`
- `arch/hyv4flash/hyv4flash.cpp`
- `arch/hyv4flash/hyv4flash_common.h`
- `arch/hyv4flash/hyv4flash_moe.h`
- `arch/mistrallarge5/mistrallarge5.cpp`
- `arch/mistrallarge5/rad_block_gdp.h`
- `arch/mistrallarge5/rad_block_latent_moe.h`
- `arch/mistrallarge5/rad_block_ml5_mtp.h`
- `arch/mistrallarge5/rad_block_sdsa.h`
- `arch/museglimmer/museglimmer.cpp`
- `arch/qwen35_fp8/qwen35_fp8.cpp`
- `arch/qwen4exp_fp8/qwen4exp_fp8.cpp`
- `arch/qwen4exp_fp8/rad_block_mtp_hc.h`
- `core/CMakeLists.txt`
- `core/build/rad_build.h`
- `core/build/rad_builder.cpp`
- `core/config.cpp`
- `core/device/aql.cpp`
- `core/device/aql.h`
- `core/diag/checks.cpp`
- `core/diag/diag.h`
- `core/diag/report.cpp`
- `core/engine.cpp`
- `core/engine.h`
- `core/engine_bringup.cpp`
- `core/engine_diag.cpp`
- `core/engine_draft.cpp`
- `core/engine_kv.cpp`
- `core/engine_load.cpp`
- `core/engine_priv.h`
- `core/engine_server.cpp`
- `core/fleet/config.cpp`
- `core/fleet/fleet.cpp`
- `core/format/machine_key.cpp`
- `core/format/table_copy.cpp`
- `core/kvstream/bringup.cpp`
- `core/main.cpp`
- `core/mem/kv.cpp`
- `core/mem/kvtier.h`
- `core/mem/prefix.h`
- `core/mem/vram_budget.cpp`
- `core/mem/vram_budget.h`
- `core/place/mover.cpp`
- `core/place/mover.h`
- `core/place/planner.cpp`
- `core/place/planner.h`
- `core/plugin/bands.cpp`
- `core/plugin/loader.cpp`
- `core/plugin/registry.h`
- `core/plugin/select.cpp`
- `core/plugin/testplugin/CMakeLists.txt`
- `core/plugin/testplugin/testplugin.cc`
- `core/rad_core.h`
- `core/runtime/ctx.cpp`
- `core/runtime/ctx.h`
- `core/runtime/issue.cpp`
- `core/runtime/kvbind.cpp`
- `core/runtime/tierexec.cpp`
- `core/runtime/tierexec.h`
- `core/runtime/xp_state.h`
- `core/runtime/xprefetch.cpp`
- `core/runtime/xprefetch.h`
- `core/sched/batch.cpp`
- `core/sched/geometry.cpp`
- `core/sched/geometry.h`
- `core/sched/mem_iface.h`
- `core/sched/metrics_common.h`
- `core/sched/scheduler.cpp`
- `core/sched/scheduler.h`
- `core/server/bridges.h`
- `core/server/dashboard.cpp`
- `core/server/front.cpp`
- `core/server/front.h`
- `core/server/iface.h`
- `core/server/metrics.cpp`
- `core/server/metrics.h`
- `docs/GUIDE.md`
- `kernelcommon/rad_gpu_shapes.h`
- `libgeneric/gen_rows.cpp`
- `libr4d/r4d.h`
- `libr4d/r4d_attn_decode_h256_gqa6.hip`
- `libr4d/r4d_attn_mqa_sparse_h256.hip`
- `libr4d/r4d_attn_paged_gqa8.hip`
- `libr4d/r4d_attn_paged_h128_gqa4.hip`
- `libr4d/r4d_attn_paged_h256_gqa6.hip`
- `libr4d/r4d_attn_prefill_h256_gqa6.hip`
- `libr4d/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip`
- `libr4d/r4d_gemm_i8a8.hip`
- `libr4d/r4d_model_bf16.hip`
- `libr4d/r4d_moe.hip`
- `libr4d/r4d_moe_mxfp4.hip`
- `libr4d/r4d_plugin.h`
- `libr4d/r4d_qk_norm_rope_gate.hip`
- `libr4d/r4d_rows.cpp`
- `libr4d/r4d_shapes.cpp`
- `libref/ref_attn.cpp`
- `libref/ref_sdsa.cpp`
- `spec.md`
- `tests/CMakeLists.txt`
- `tests/abi_layout_test.cpp`
- `tests/arch_fakes.h`
- `tests/arch_test.cpp`
- `tests/build_test.cpp`
- `tests/config_test.cpp`
- `tests/fleet_config_test.cpp`
- `tests/front_test.cpp`
- `tests/mem_test.cpp`
- `tests/museglimmer_test.cpp`
- `tests/place_test.cpp`
- `tests/plugin_test.cpp`
- `tests/ref_test.cpp`
- `tests/sched_fakes.h`
- `tests/sched_test.cpp`

## Files added by the patches

- `arch/museglimmer/rad_museglimmer_pipeline.h`
- `core/bc_exchange_park.h`
- `core/bc_plan_memory.cpp`
- `core/bc_plan_memory.h`
- `core/mem/packed_kv.h`
- `core/plugin/bc_rank_devices.cpp`
- `core/plugin/bc_rank_devices.h`
- `core/plugin/bc_rank_engine.cpp`
- `core/plugin/bc_rank_engine.h`
- `core/plugin/bc_shared_slot.cpp`
- `core/plugin/bc_shared_slot.h`
- `libr4d/bc_b16_decode_impl.h`
- `libr4d/bc_b16_prefill_impl.h`
- `libr4d/bc_kv_rows.h`
- `libr4d/r4d_b16_kv.h`
- `tests/bc_b16_kv_runtime_test.cpp`
- `tests/bc_kv_layout_contract_test.c`
- `tests/bc_rad0018_options.inc`
- `tests/bc_rad0020_options.inc`
- `tests/bc_rad0027_arch_test.inc`
- `tests/bc_rad0028_arch_test.inc`
- `tests/bc_rad0081_options.inc`
- `tests/bc_rad0082_options.inc`
- `tests/bc_rad0132_mem_test.inc`
- `tests/bc_rad0143_mem_test.inc`
- `tests/bc_rad0153_draft_vocab_ref_test.inc`
- `tests/bc_rank_devices_test.cpp`
- `tests/bc_shared_slot_test.cpp`

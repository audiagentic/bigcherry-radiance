# Use unchanged Radiance units from the selected engine source: no forked kernel source.
cmake_minimum_required(VERSION 3.21)
project(libr3d_bc LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree for native libr3d units")
if(NOT EXISTS "${RADIANCE_SRC}/libhalo/halo_fp8_layout.cpp" OR
   NOT EXISTS "${RADIANCE_SRC}/libr3d/r3d_shapes.cpp")
  message(FATAL_ERROR "libr3d-bc: -DRADIANCE_SRC must name a radiance source tree with native IQ8R units")
endif()
set(r3d "${RADIANCE_SRC}/libr3d")
set(r4d "${RADIANCE_SRC}/libr4d")
foreach(f r4d_hc_bf16.hip r4d_shapes.cpp r4d_fp8_layout.cpp r4d_hc_fp8.h r4d_hsimd.cpp r4d_hsimd_kernels.cpp)
  if(NOT EXISTS "${r4d}/${f}")
    message(FATAL_ERROR "libr3d-bc: -DRADIANCE_SRC lacks libr4d/${f}")
  endif()
endforeach()
# bc_gfx11_compat.h (engines/radiance/shim/, shared with libr4d-bc) supplies the gfx12 instructions the HC unit uses on gfx11.
# The E4M3 relayout's hot loop, once per CPU level, picked at run time (the same objects libr4d and libr3 link).
include("${RADIANCE_SRC}/cmake/RadSimdLevels.cmake")
rad_simd_level_objects(r4d_hsimd "${r4d}/r4d_hsimd_kernels.cpp" r4d_simd_objects
  DEFINE R4D_HSIMD_LEVEL INCLUDES "${r4d}")

# The libr4d int8 GEMM unit (i8a8.hip): libr4d's sources copied into the build tree with this component's native block rules
# applied (native/*.rw, by the shared script in engines/radiance/rewrite/), compiled through bc_gfx11_i8.h.
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(r4d_rw ${CMAKE_CURRENT_BINARY_DIR}/r4d-src)
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py --source ${r4d} --out ${r4d_rw}
          --rules ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt --native ${CMAKE_CURRENT_SOURCE_DIR}/native
  RESULT_VARIABLE rewrite_rc OUTPUT_VARIABLE rewrite_out ERROR_VARIABLE rewrite_err)
message(STATUS "libr3d-bc: ${rewrite_out}")
if(NOT rewrite_rc EQUAL 0)
  message(FATAL_ERROR "libr3d-bc: r3_rewrite.py failed: ${rewrite_err}")
endif()
# The ops libr3d-bc declares schemas for (those of libr4d's row table, as libr3 did): read from the composed source at configure time.
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/gen_schema_ops.py --compiler ${CMAKE_HIP_COMPILER} --source ${RADIANCE_SRC}
          --out ${CMAKE_CURRENT_BINARY_DIR}/bc_schema_ops.inc
  RESULT_VARIABLE schema_rc OUTPUT_VARIABLE schema_out ERROR_VARIABLE schema_err)
if(NOT schema_rc EQUAL 0)
  message(FATAL_ERROR "libr3d-bc: gen_schema_ops.py failed: ${schema_err}")
endif()
message(STATUS "libr3d-bc: ${schema_out}")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/gen_schema_ops.py)
file(GLOB bc_native_rules CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/native/*.rw ${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/gfx1100/*.rw)
file(GLOB r4d_inputs CONFIGURE_DEPENDS ${r4d}/*.hip ${r4d}/*.h ${r4d}/*.cpp ${r4d}/*.inc)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${bc_native_rules} ${r4d_inputs}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt)
set(i8a8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/i8a8.hip)
# r4d_keyed.hip defines rad_plugin_freed (frees the split counters with their output); the preset below hides it unless the include is
# wrapped in default visibility.
set(keyed_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/keyed.hip)
file(GENERATE OUTPUT ${keyed_wrapper} CONTENT "#include \"bc_gfx11_compat.h\"\n#pragma GCC visibility push(default)\n#include \"../r4d-src/r4d_keyed.hip\"\n#pragma GCC visibility pop\n")
# The routed-experts rows: libr4d's r4d_moe_iqr.hip unchanged, and r4d_moe.hip (which also defines the run-map helpers r4d_moe_iqr.hip calls) with the one
# block of native/r4d_moe.hip.rw applied by the rewrite step above.
# The paged attention unit with BC_LIBR3_NATIVE and O_R3NATIVE (shim/bc_attn_native.h, owner rad0056). Fail here, not at run time, if the composed
# patch headers lack the native implementation: a unit that silently compiled the non-native form would serve the wrong instantiation.
foreach(h bc_b16_prefill_impl.h bc_b16_decode_impl.h)
  file(STRINGS ${r4d}/${h} native_impl REGEX "BC_LIBR3_NATIVE")
  if(NOT native_impl)
    message(FATAL_ERROR "-bc: libr4d/${h} has no BC_LIBR3_NATIVE form; apply managed patch rad0056_b16i8_kv to RADIANCE_SRC")
  endif()
endforeach()
# The E4M3 conversion specialisation (shim/bc_attn_fp8_f16.h) replaces fp8x8_to_16x4w of r4d_dt16.h without editing it: fail here if the units stop including that
# header, or it stops defining the template, or the impl headers stop calling it (the specialisation would then be dead or not match).
foreach(u r4d_attn_prefill_h256_gqa6.hip r4d_attn_decode_h256_gqa6.hip)
  file(STRINGS ${r4d}/${u} dt16_inc REGEX "#include \"r4d_dt16.h\"")
  if(NOT dt16_inc)
    message(FATAL_ERROR "-bc: libr4d/${u} no longer includes r4d_dt16.h; the fp8x8_to_16x4w specialisation (shim/bc_attn_fp8_f16.h) needs rework")
  endif()
endforeach()
file(STRINGS ${r4d}/r4d_dt16.h dt16_def REGEX "^__device__ __forceinline__ void fp8x8_to_16x4w\\(uint2 [A-Za-z_0-9]+, uint32_t\\* [A-Za-z_0-9]+\\)")
if(NOT dt16_def)
  message(FATAL_ERROR "-bc: libr4d/r4d_dt16.h no longer defines template fp8x8_to_16x4w(uint2, uint32_t*); rework shim/bc_attn_fp8_f16.h")
endif()
foreach(h bc_b16_prefill_impl.h bc_b16_decode_impl.h)
  file(STRINGS ${r4d}/${h} fp8_calls REGEX "fp8x8_to_16x4w<")
  if(NOT fp8_calls)
    message(FATAL_ERROR "-bc: libr4d/${h} no longer calls fp8x8_to_16x4w<D>; the specialisation in shim/bc_attn_fp8_f16.h would be dead")
  endif()
endforeach()
set(attn_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn.hip)
file(GENERATE OUTPUT ${attn_wrapper} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_h256_gqa6.hip\"\n")
# Qwen4's gqa-8, 4-token-page attention unit (RCS29 S08d): libr4d's r4d_attn_paged_h256_gqa8_bs4.hip, no rewrite of it, through the same shim headers as the gqa-6 unit
# (BC_LIBR3_NATIVE is the same define; the unit's launches pass no native option, as in libr3, which carries no block for it).
set(attn8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn8.hip)
file(GENERATE OUTPUT ${attn8_wrapper} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_h256_gqa8_bs4.hip\"\n")
# The geometry units the gqa-6 unit's launchers dispatch to (RCS29 S08c): h128 gqa-3 (shared scratch dispatch) and gqa-4, h128 windowed gqa-2 and gqa-8, h256 gqa-2 (decode, tree, query-row kernels and their
# scratch sizes). libr4d's text through the same shim headers, no rewrite (libr3 carries no block for any of them).
set(attn_geo_wrappers "")
foreach(geo h128_gqa3 h128_gqa4 h128_gqa2w h128_gqa4w h128_gqa8w h256_gqa2)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/attn_${geo}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_${geo}.hip\"\n")
  list(APPEND attn_geo_wrappers ${w})
endforeach()
# Glimmer / MiniCPM5-2B global h128 gqa-8 unit (GLM05): libr4d's r4d_attn_paged_gqa8.hip as upstream builds it (its defaults), no rewrite, same shim headers.
set(attn_h128_gqa8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn_h128_gqa8.hip)
file(GENERATE OUTPUT ${attn_h128_gqa8_wrapper} CONTENT "#define BC_G8_NATIVE_LAUNCH 1\n#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_gqa8.hip\"\n")
# Muse Glimmer at two ranks (GLM02): local gqa 16. The global prefill and decode unit (libr4d's r4d_attn_paged_h128_gqa16.hip, its h128 leg only) and the any-window
# unit (r4d_attn_paged_window.hip, every geometry it builds), libr4d's text through the same shim headers, no rewrite.
set(attn_h128_gqa16_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn_h128_gqa16.hip)
file(GENERATE OUTPUT ${attn_h128_gqa16_wrapper} CONTENT "#define BC_G8_NATIVE_LAUNCH 1\n#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_h128_gqa16.hip\"\n#include \"${CMAKE_CURRENT_SOURCE_DIR}/attn_h128_gqa16_b16.inc\"\n")
set(attn_window_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn_window.hip)
file(GENERATE OUTPUT ${attn_window_wrapper} CONTENT "#define BC_WIN_NATIVE_LAUNCH 1\n#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_window.hip\"\n")
# 2.10's INT8 QSA pair unit: the gqa-8 unit's decode launcher calls its r4d_try_attn_qsa_pair_ghq_i8, so it is built with it (no row of ours; same shim headers).
set(qsa_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn_qsa_pair_i8.hip)
file(GENERATE OUTPUT ${qsa_wrapper} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_qsa_pair_i8.hip\"\n")
list(APPEND attn_geo_wrappers ${qsa_wrapper})
# libr4d's activation quantiser unit (RCS29 S08e part 2), no rewrite, with the owned rotated launcher (had_quant_act_fp8.hip).
set(quant_vit_wrappers ${CMAKE_CURRENT_SOURCE_DIR}/had_quant_act_fp8.hip)
# libr4d's KV-store units (RCS29 S08e part 3): r4d_model_bf16.hip (kv_store_fp8, kv_store_page16_b16i8 launchers) and r4d_qk_norm_rope_gate.hip, no rewrite of either, through the
# same shim headers as the attention units.
set(kv_store_wrappers)
foreach(u model_bf16:r4d_model_bf16 qk_norm:r4d_qk_norm_rope_gate)
  string(REPLACE ":" ";" parts ${u})
  list(GET parts 0 wname)
  list(GET parts 1 src)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${wname}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"../r4d-src/${src}.hip\"\n")
  list(APPEND kv_store_wrappers ${w})
endforeach()
# libr4d's dense GEMM, gdn and prefetch units (RCS29 S09): unchanged text through the shim headers (libr3 compiles the same text with r3_compat.h only). The chunk-scan unit stays
# although its row is gone (RUM32 D3-2): it defines r4d_gdn_dims, which the recurrent-update launchers call. The m64 unit stays for the same reason: gemm_bf16_nt_m16's
# launcher calls r4d_rad_gemm_bf16_m64.
set(dense_gdn_wrappers)
foreach(u s09_gdn_scan:r4d_gdn_chunk_scan_k128_v128_c64_bf16 s09_gdn_rec:r4d_gdn_recurrent_update_k128_v128_bf16_fp32state
          s09_vit_bf16:r4d_vit_bf16 s09_gemm_m16:r4d_gemm_bf16_nt_m16 s09_gemm_m64:r4d_gemm_bf16_nt_m64
          s09_gemm_w2a8:r4d_gemm_w2a8_nt s09_prefetch:r4d_prefetch)
  string(REPLACE ":" ";" parts ${u})
  list(GET parts 0 wname)
  list(GET parts 1 src)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${wname}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"../r4d-src/${src}.hip\"\n")
  list(APPEND dense_gdn_wrappers ${w})
endforeach()
# libr4d's fused gate / norm quantiser unit (RCS29 S10) with the store-counter rule of rewrites.txt applied by the rewrite step above.
# libr4d's gated-residual unit (the rewritten r4d-src copy, native/r4d_hc_bf16.hip.rw) a second time (RCS29 S12): through the compat header alone, no register cap and no E4M3 conversion override (hc_read.hip is the capped copy), which assembles
# to the same text as libr3's build of the unit for all 512 kernels. The macros rename its extern "C" entry points (suffix _p) so the two copies link together; kernels are in an anonymous namespace.
set(hc_pristine_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/hc_pristine.hip)
set(hc_p_names r4d_hc_rcp_check r4d_rad_hc_cast_add r4d_rad_hc_cast_route r4d_rad_hc_cast_tgate_add r4d_rad_hc_token_gate_add r4d_rad_hc_token_gate_eval r4d_rad_hc_token_gate_pid r4d_hc_read_pin_decode r4d_hc_read_pin_prefill r4d_rad_hc_enter r4d_rad_hc_project r4d_rad_hc_project_mean r4d_rad_hc_read r4d_rad_hc_read_scratch r4d_rad_hc_write r4d_rad_hc_write_read r4d_rad_mtp_enter r4d_rad_mtp_enter_scratch)
set(hc_p_content "#include \"bc_gfx11_compat.h\"\n")
foreach(n ${hc_p_names})
  string(APPEND hc_p_content "#define ${n} ${n}_p\n")
endforeach()
string(APPEND hc_p_content "#include <r4d-src/r4d_hc_bf16.hip>\n")
file(GENERATE OUTPUT ${hc_pristine_wrapper} CONTENT "${hc_p_content}")
set(fused_quant_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/fused_quant.hip)
file(GENERATE OUTPUT ${fused_quant_wrapper} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"../r4d-src/r4d_fused_quant.hip\"\n")
# libr4d's all-reduce units behind the host-mailbox collective rows (RCS29 collectives): the entry (rendezvous, inits, fini), the two-rank gather, exact and WHT6 all-reduce units, the fused rmsnorm / Hadamard / int8 quantiser and the
# wide (3/4/8-rank) exact unit, which defines r4d_ar_wide_dims, the instance sizing the entry calls (its own rows are not registered here), each unchanged (the store-counter rule of rewrites.txt applies to them) through the shim headers, with BC_LIBR3_NATIVE as libr3
# builds them (the rendezvous reads the engine's settings, bc_engine_settings.h, with it).
set(collective_unit_names r4d_ar_entry r4d_ar_gather_2rank r4d_ar_oneshot_2rank_exact r4d_ar_oneshot_2rank_wht6 r4d_ar_ln_had_quant_i8 r4d_ar_oneshot_Nrank_exact r4d_ar_gather_Nrank r4d_ar_twoshot_Nrank_exact)
set(collective_units "")
foreach(u ${collective_unit_names})
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${u}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#define BC_LIBR3_NATIVE 1\n#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"../r4d-src/${u}.hip\"\n")
  list(APPEND collective_units ${w})
endforeach()
set(moe_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/moe.hip)
# The two MoE form pins are exported for the helper (exports.map): the declarations carry default visibility into the unit's definitions.
file(GENERATE OUTPUT ${moe_wrapper} CONTENT "#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_moe_native.h\"\nextern \"C\" __attribute__((visibility(\"default\"))) void r4d_moe_gemm_pin_prefill(int);\nextern \"C\" __attribute__((visibility(\"default\"))) void r4d_moe_gemm_pin_down_tile(int);\n#include \"../r4d-src/r4d_moe.hip\"\n")
# libr4d's int8 lm_head unit (RUM45), no rewrite of it, through the same shim headers as the fp8 units.
set(moe_iqr_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/moe_iqr.hip)
file(GENERATE OUTPUT ${moe_iqr_wrapper} CONTENT "#include \"bc_gfx11_i8.h\"\n#include \"../r4d-src/r4d_moe_iqr.hip\"\n")
include(../kernel-shared/gfx1100/i8a8.cmake)
bc_i8a8_unit("")

# Build grouped rows only when the architecture declares uneven ownership.
set(grouped_arch "${RADIANCE_SRC}/arch/mistrallarge5/mistrallarge5.cpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${grouped_arch}")
set(grouped_wrappers)
if(EXISTS "${grouped_arch}")
  file(STRINGS "${grouped_arch}" grouped_owned REGEX "NCK06_WORLD")
  if(grouped_owned)
    include("${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/mxfp4/mxfp4_shape.cmake")
    mxfp4_shape("${r4d}")
    list(APPEND grouped_wrappers "${r3d}/r3d_moe_gemm_mxfp4a8.hip")
    list(APPEND grouped_wrappers "${CMAKE_CURRENT_SOURCE_DIR}/moe_mxfp4_gate.hip")
    set_source_files_properties(moe_mxfp4_gate.hip PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    foreach(unit r4d_moe_mxfp4 r4d_gdp r4d_nemochonk_elem_bf16 r4d_router_sigmoid r4d_nemotron_bf16 r4d_attn_embed_h64_bf16)
      set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/units/grouped_${unit}.hip")
      set(grouped_include "<${unit}.hip>")
      if(unit STREQUAL "r4d_gdp")
        set(grouped_include [["../r4d-src/r4d_gdp.hip"]])
      endif()
      file(GENERATE OUTPUT "${wrapper}" CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include ${grouped_include}\n")
      set_source_files_properties("${wrapper}" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
      if(unit STREQUAL "r4d_moe_mxfp4")
        set_source_files_properties("${wrapper}" PROPERTIES COMPILE_DEFINITIONS BC_NCK_DOT=1)
      endif()
      list(APPEND grouped_wrappers "${wrapper}")
    endforeach()
    set_property(SOURCE registry.cpp APPEND PROPERTY COMPILE_DEFINITIONS BC_GROUPED_QUANT_AND_GDP=1)
  endif()
endif()

rad_add_plugin(libr3d-bc kernels
  SOURCES     "${CMAKE_CURRENT_SOURCE_DIR}/registry.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/layout.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/moe_helper_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/wfmt_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/../../shim/bc_helper_config.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/shapes.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/i8a8_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/moe_iqr_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/moe_bf16_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/collectives_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/hc_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/fused_quant_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/moe_w4i8_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/moe_i8_tile_layout.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/r4d_cfg.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/attn_prefill_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/attn_gqa8_bs4_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/attn_h128_gqa8_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/attn_h128_gqa16_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/quant_vit_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/dense_gdn_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/kv_store_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/attn_decode_rows.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/fuse.cpp"
              "${r4d}/r4d_iqr_layout.cpp" "${r4d}/r4d_layout.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/../libr2d-bc/r2_w4_rows_contract.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/hc_shapes.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/hc_layout.cpp"
              "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/gfx1100/dispatch.cpp" "${r4d}/r4d_hsimd.cpp" ${r4d_simd_objects}
  HIP_SOURCES ${grouped_wrappers}
              "${CMAKE_CURRENT_SOURCE_DIR}/hc_read.hip" "${hc_pristine_wrapper}" ${collective_units} "${i8a8_wrapper}" "${moe_iqr_wrapper}" "${moe_wrapper}" "${CMAKE_CURRENT_SOURCE_DIR}/w4_gemv_row.hip" "${fused_quant_wrapper}" "${attn_wrapper}" "${attn8_wrapper}" "${attn_h128_gqa8_wrapper}" "${attn_h128_gqa16_wrapper}" "${attn_window_wrapper}" ${quant_vit_wrappers} ${kv_store_wrappers} ${dense_gdn_wrappers} ${attn_geo_wrappers} "${keyed_wrapper}"
              "${CMAKE_CURRENT_SOURCE_DIR}/attn_h128_i8_prefill.hip" "${CMAKE_CURRENT_SOURCE_DIR}/attn_h128_i8_decode.hip"
  GPU_TARGETS gfx1100
  INCLUDES    ${r3d} ${r4d} ${CMAKE_CURRENT_BINARY_DIR} ${RADIANCE_SRC}/libquant ${RADIANCE_SRC}/kernelcommon ${RADIANCE_SRC}/libhalo
              ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../shim ${CMAKE_CURRENT_SOURCE_DIR}/../serving ${RADIANCE_SRC})
include(${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/iqr/iqr.cmake)
bc_add_iqr_rows(libr3d-bc)
# HIP instantiates weak kernel-template symbols with public visibility despite
# HIP_VISIBILITY_PRESET; a version script enforces the export boundary at link.
set_target_properties(libr3d-bc PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(libr3d-bc PRIVATE ${RAD_HIP_RUNTIME})
# The paged attention unit (RCS29 S08a) also defines the decode rows, which call decode units this plugin does not build yet (S08b moves them): sections
# only a decode row reaches are collected at link, so --no-undefined still refuses an undefined symbol that a registered row reaches.
target_compile_options(libr3d-bc PRIVATE -ffunction-sections -fdata-sections)
target_link_options(libr3d-bc PRIVATE
  "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
  "LINKER:--no-undefined"
  "LINKER:--gc-sections")
set_property(TARGET libr3d-bc APPEND PROPERTY LINK_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

# The built-plugin tests (RCS29): the checks that read the BUILT libr3d-bc.so. They are a declared component test (component.toml [test] targets), so the lane's
# component-tests step runs them on every build that has libr3d-bc in it, with BC_REQUIRE_BUILT=1: a missing artifact or a mismatch fails; nothing here skips. Rows are held
# to pinned fixtures; the reference plugin for the launch-config readers and the helper exports is the engine's own libr4d.so, built from the same sources.
include(CTest)
if(BUILD_TESTING)
  get_filename_component(bc_llvm_bin "${CMAKE_HIP_COMPILER}" DIRECTORY)
  get_filename_component(bc_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  set(bc_reference_so "${RADIANCE_HOME}/kernels/libr4d.so")
  set(bc_built_tests
    test_attn_prefill_built_so test_libr3d_bc_reference_rows test_libr3d_bc_hc_read_chain
    test_attn_decode_rows_in_libr3d_bc test_attn_gqa8_bs4_in_libr3d_bc test_attn_h128_gqa8_in_libr3d_bc test_attn_h128_gqa16_in_libr3d_bc test_quant_vit_rows_in_libr3d_bc test_kv_store_rows_in_libr3d_bc test_dense_gdn_rows_in_libr3d_bc test_dense_gdn_built_hooks test_moe_bf16_rows_in_libr3d_bc test_collective_rows_in_libr3d_bc test_fused_quant_rows_in_libr3d_bc test_hc_rows_in_libr3d_bc test_hc_rows_built test_libr4d_rows_chain_names test_attn_prefill_in_libr3d_bc test_attn_fp8_f16
    test_i8a8_unit_in_libr3d_bc test_moe_iqr_in_libr3d_bc test_moe_w4i8_in_libr3d_bc test_libr3d_bc_own_rows test_kernel_shadows test_kernel_lds_waits test_helper_config_exports_in_libr3d_bc test_moe_helper_rows_in_libr3d_bc test_wfmt_rows_in_libr3d_bc test_libr3d_bc_op_schemas)
  add_custom_target(libr3d_bc_built_plugin_tests DEPENDS libr3d-bc)
  add_test(NAME libr3d_bc_built_plugin_tests
    COMMAND ${Python3_EXECUTABLE} -m tools.tests.release.run_libr3d_bc_built_plugin_tests ${bc_built_tests}
    WORKING_DIRECTORY ${bc_repo_root})
  set_tests_properties(libr3d_bc_built_plugin_tests PROPERTIES ENVIRONMENT
    "PYTHONPATH=${bc_repo_root}/tools:${bc_repo_root};BC_WORK_ROOT=${CMAKE_BINARY_DIR};BC_REQUIRE_BUILT=1;BC_LIBR3D_BC_SO=$<TARGET_FILE:libr3d-bc>;BC_LIBR3D_BC_BUILD=${CMAKE_BINARY_DIR};BC_REFERENCE_SO=${bc_reference_so};BC_LDS_SO=$<TARGET_FILE:libr3d-bc>;BC_LLVM_BIN=${bc_llvm_bin};BC_SHADOW_LIBRARY=libr3d-bc;BC_SHADOW_OURS=$<TARGET_FILE:libr3d-bc>;BC_SHADOW_UPSTREAM=libr3d,libgeneric;BC_SHADOW_HOMES=${CMAKE_BINARY_DIR}/../../radiance_home,${RADIANCE_HOME};BC_RADIANCE_SRC=${RADIANCE_SRC};BC_HOST_CXX=${CMAKE_CXX_COMPILER}")
endif()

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
# Only the cleanup hook of this host unit is public. exports.map hides every other symbol.
set_source_files_properties("${r4d}/r4d_keyed.hip" PROPERTIES COMPILE_OPTIONS "-fvisibility=default")
include(vision/units.cmake)
# The attention readers and fused KV store share the packed generator.
set(packed_dir ${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/packed)
file(GLOB packed_rules CONFIGURE_DEPENDS ${packed_dir}/*.rw ${packed_dir}/*.inc)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${packed_rules} ${packed_dir}/generate.py
    ${r3d}/r3d_attn_decode_h256.hip ${r3d}/r3d_attn_prefill_h256.hip)
include(attention/units.cmake)
include(kv/units.cmake)
include(dense/units.cmake)
include(residual/units.cmake)
include(moe/units.cmake)
if(has_grouped_rows)
  set_property(SOURCE registry.cpp APPEND PROPERTY COMPILE_DEFINITIONS BC_GROUPED_QUANT_AND_GDP=1)
endif()

rad_add_plugin(libr3d-bc kernels
  SOURCES     "${CMAKE_CURRENT_SOURCE_DIR}/registry.cpp" "${packed_rows}" ${CMAKE_CURRENT_BINARY_DIR}/packed_decode.hip ${CMAKE_CURRENT_BINARY_DIR}/packed_decode_g6.hip ${CMAKE_CURRENT_BINARY_DIR}/packed_decode_h128.hip ${CMAKE_CURRENT_BINARY_DIR}/packed_prefill_h128.hip ${CMAKE_CURRENT_BINARY_DIR}/packed_qkv.hip ${CMAKE_CURRENT_BINARY_DIR}/packed_prefill.hip "${RADIANCE_SRC}/libhalo/halo_fp8_layout.cpp" "${moe_helper_rows}" "${wfmt_rows}"
              "${r3d}/r3d_shapes.cpp" "${i8a8_rows}" "${moe_iqr_rows}" "${moe_bf16_rows}" "${hc_rows}" "${fused_quant_rows}" "${moe_w4i8_rows}" "${moe_i8_tile_layout}" "${CMAKE_CURRENT_SOURCE_DIR}/r4d_cfg.cpp" "${attn_prefill_rows}" "${attn_h128_gqa8_rows}" "${attn_h128_gqa16_rows}" "${quant_vit_rows}" "${dense_gdn_rows}" "${kv_store_rows}" "${attn_decode_rows}" "${r4d}/r4d_fuse.cpp"
              "${r4d}/r4d_iqr_layout.cpp" "${r4d}/r4d_layout.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/w4/r2_w4_rows_contract.cpp"
              "${hc_shapes}" "${hc_layout}"
              "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/gfx1100/dispatch.cpp" "${r4d}/r4d_hsimd.cpp" ${r4d_simd_objects}
  HIP_SOURCES ${grouped_wrappers}
              "${hc_read_unit}" "${hc_pristine_wrapper}" "${i8a8_wrapper}" "${moe_iqr_wrapper}" "${moe_wrapper}" "${w4_gemv_row}" "${fused_quant_unit}" "${attn_wrapper}" "${attn_h128_gqa8_wrapper}" "${attn_h128_gqa16_wrapper}" "${attn_window_wrapper}" ${quant_vit_wrappers} ${kv_store_units} ${dense_gdn_units} ${attn_geo_wrappers} "${r4d}/r4d_keyed.hip"
              "${attn_h128_i8_prefill}" "${attn_h128_i8_decode}"
  GPU_TARGETS gfx1100
  INCLUDES    ${r3d} ${r4d} ${CMAKE_CURRENT_BINARY_DIR} ${RADIANCE_SRC}/libquant ${RADIANCE_SRC}/kernelcommon ${RADIANCE_SRC}/libhalo
              ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared ${CMAKE_CURRENT_SOURCE_DIR}/../../shim ${CMAKE_CURRENT_SOURCE_DIR}/../serving ${RADIANCE_SRC})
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
    test_attn_decode_rows_in_libr3d_bc test_attn_h128_gqa8_in_libr3d_bc test_attn_h128_gqa16_in_libr3d_bc test_quant_vit_rows_in_libr3d_bc test_kv_store_rows_in_libr3d_bc test_dense_gdn_rows_in_libr3d_bc test_dense_gdn_built_hooks test_moe_bf16_rows_in_libr3d_bc test_fused_quant_rows_in_libr3d_bc test_hc_rows_in_libr3d_bc test_hc_rows_built test_libr4d_rows_chain_names test_attn_prefill_in_libr3d_bc test_attn_fp8_f16
    test_i8a8_unit_in_libr3d_bc test_moe_iqr_in_libr3d_bc test_moe_w4i8_in_libr3d_bc test_libr3d_bc_own_rows test_kernel_shadows test_kernel_lds_waits test_moe_helper_rows_in_libr3d_bc test_wfmt_rows_in_libr3d_bc test_libr3d_bc_op_schemas)
  add_custom_target(libr3d_bc_built_plugin_tests DEPENDS libr3d-bc)
  add_test(NAME libr3d_bc_built_plugin_tests
    COMMAND ${Python3_EXECUTABLE} -m tools.tests.release.run_libr3d_bc_built_plugin_tests ${bc_built_tests}
    WORKING_DIRECTORY ${bc_repo_root})
  set_tests_properties(libr3d_bc_built_plugin_tests PROPERTIES ENVIRONMENT
    "PYTHONPATH=${bc_repo_root}/tools:${bc_repo_root};BC_WORK_ROOT=${CMAKE_BINARY_DIR};BC_REQUIRE_BUILT=1;BC_LIBR3D_BC_SO=$<TARGET_FILE:libr3d-bc>;BC_LIBR3D_BC_BUILD=${CMAKE_BINARY_DIR};BC_REFERENCE_SO=${bc_reference_so};BC_LDS_SO=$<TARGET_FILE:libr3d-bc>;BC_LLVM_BIN=${bc_llvm_bin};BC_SHADOW_LIBRARY=libr3d-bc;BC_SHADOW_OURS=$<TARGET_FILE:libr3d-bc>;BC_SHADOW_UPSTREAM=libr3d,libgeneric;BC_SHADOW_HOMES=${CMAKE_BINARY_DIR}/../../radiance_home,${RADIANCE_HOME};BC_RADIANCE_SRC=${RADIANCE_SRC};BC_HOST_CXX=${CMAKE_CXX_COMPILER}")
endif()

# Use unchanged Radiance units from the selected engine source: no forked kernel source.
cmake_minimum_required(VERSION 3.21)
project(libr3d_exp LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree for native libr3d units")
if(NOT EXISTS "${RADIANCE_SRC}/libhalo/halo_fp8_layout.cpp" OR
   NOT EXISTS "${RADIANCE_SRC}/libr3d/r3d_shapes.cpp")
  message(FATAL_ERROR "libr3d-exp: -DRADIANCE_SRC must name a radiance source tree with native IQ8R units")
endif()
set(r3d "${RADIANCE_SRC}/libr3d")
set(r4d "${RADIANCE_SRC}/libr4d")
foreach(f r4d_hc_bf16.hip r4d_shapes.cpp r4d_fp8_layout.cpp r4d_hc_fp8.h r4d_hsimd.cpp r4d_hsimd_kernels.cpp)
  if(NOT EXISTS "${r4d}/${f}")
    message(FATAL_ERROR "libr3d-exp: -DRADIANCE_SRC lacks libr4d/${f}")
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
          --rules ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt
  RESULT_VARIABLE rewrite_rc OUTPUT_VARIABLE rewrite_out ERROR_VARIABLE rewrite_err)
message(STATUS "libr3d-exp: ${rewrite_out}")
if(NOT rewrite_rc EQUAL 0)
  message(FATAL_ERROR "libr3d-exp: r3_rewrite.py failed: ${rewrite_err}")
endif()
file(GLOB bc_native_rules CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/gfx1100/*.rw)
file(GLOB r4d_inputs CONFIGURE_DEPENDS ${r4d}/*.hip ${r4d}/*.h ${r4d}/*.cpp ${r4d}/*.inc)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${bc_native_rules} ${r4d_inputs}
  ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt)
set(i8a8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/i8a8.hip)
# DeepSeek-V4.1's element and sparse-attention units (RUM22): libr4d's r4d_ds41_elem.hip and r4d_ds41_sparse.hip, no rewrite of either, through the compat header alone;
# their rows are ds41_rows.cpp.
set(ds41_wrappers)
foreach(u r4d_ds41_elem r4d_ds41_sparse)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${u}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"../r4d-src/${u}.hip\"\n")
  list(APPEND ds41_wrappers ${w})
endforeach()
# The native-block GEMM units of the same table (RUM22 family 1): r4d_ds41_ggml, its multi-row decode form r4d_ds41_ggml_mr and the WMMA form r4d_ggml_wmma, again unchanged.
# The one accepted exception: ds41_ggml issues s_prefetch_data (a gfx12 instruction, gfx11 has none), so the builtin is defined away before the include, in the wrapper; nothing
# of the unit's text is edited. The layout (planes -> llama.cpp's blocks) is libr4d's r4d_ds41_ggml_layout.cpp over libquant's blocks, compiled as they are.
foreach(u r4d_ds41_ggml r4d_ds41_ggml_mr r4d_ggml_wmma)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${u}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#define __builtin_amdgcn_s_prefetch_data(p, n) ((void)(p), (void)(n))\n#include \"../r4d-src/${u}.hip\"\n")
  list(APPEND ds41_wrappers ${w})
endforeach()
set(ds41_ggml_layout "${r4d}/r4d_ds41_ggml_layout.cpp" "${RADIANCE_SRC}/libquant/lq_ggml_planes.cpp" "${RADIANCE_SRC}/libquant/lq_ggml_dequant.cpp" "${RADIANCE_SRC}/libquant/lq_ggml_tables.cpp")
include(../kernel-shared/gfx1100/i8a8.cmake)
bc_i8a8_unit("#include \"${CMAKE_CURRENT_SOURCE_DIR}/bc_i8a8_multi_wide.h\"\n")
rad_add_plugin(libr3d-exp kernels
  SOURCES registry.cpp ds41_rows.cpp ${ds41_ggml_layout} "${r4d}/r4d_layout.cpp" "${r4d}/r4d_iqr_layout.cpp"
          "${r4d}/r4d_fuse.cpp" "${r4d}/r4d_shapes.cpp" "${r4d}/r4d_fp8_layout.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/gfx1100/dispatch.cpp"
          "${r4d}/r4d_hsimd.cpp" ${r4d_simd_objects}
  HIP_SOURCES ${ds41_wrappers} "${i8a8_wrapper}"
  GPU_TARGETS gfx1100
  INCLUDES ${r3d} ${r4d} ${CMAKE_CURRENT_BINARY_DIR} ${RADIANCE_SRC}/libquant ${RADIANCE_SRC}/kernelcommon
           ${RADIANCE_SRC}/libhalo ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../shim ${RADIANCE_SRC})
set_target_properties(libr3d-exp PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON)
target_link_libraries(libr3d-exp PRIVATE ${RAD_HIP_RUNTIME})
target_compile_options(libr3d-exp PRIVATE -ffunction-sections -fdata-sections)
target_link_options(libr3d-exp PRIVATE
  "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
  "LINKER:--no-undefined"
  "LINKER:--gc-sections")
set_property(TARGET libr3d-exp APPEND PROPERTY LINK_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

include(CTest)
if(BUILD_TESTING)
  get_filename_component(repo "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  add_custom_target(libr3d_exp_rows DEPENDS libr3d-exp)
  add_test(NAME libr3d_exp_rows
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_rows.py $<TARGET_FILE:libr3d-exp>)
  set_tests_properties(libr3d_exp_rows PROPERTIES ENVIRONMENT "PYTHONPATH=${repo}/tools:${repo}")
endif()

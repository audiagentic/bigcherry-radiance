# libr4d-bc: BigCherry's overlay on upstream libr4d, listed ahead of libr4d in --kernels, for gfx1201 (RUM32; the IQR rows folded in, RUM42 step 7).
# gfx1100's rows are libr3d-bc's: a library is masked by card as a whole, so one built for both would take the other card's rows with it.
#
#   cmake -S engines/radiance/components/libr4d-bc -B <build> -G Ninja -DCMAKE_PREFIX_PATH=<installed radiance> \
#         -DRADIANCE_SRC=<radiance source tree>
cmake_minimum_required(VERSION 3.21)
project(libr4d_bc LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree (the plugin ABI headers and libr4d's headers and units are read from it)")
if(NOT EXISTS "${RADIANCE_SRC}/abi" OR NOT EXISTS "${RADIANCE_SRC}/libr4d/r4d_quant_act_fp8.hip" OR NOT EXISTS "${RADIANCE_SRC}/libr4d/r4d_iqr.h")
  message(FATAL_ERROR "libr4d-bc: -DRADIANCE_SRC must name a radiance source tree (no ${RADIANCE_SRC}/abi or libr4d)")
endif()
set(r4d ${RADIANCE_SRC}/libr4d)

# The weight layout, relayout, shape and fusion hooks are host code of upstream's libr4d (r4d_iqr_layout.cpp, r4d_shapes.cpp, r4d_fuse.cpp), compiled here unchanged: the
# stored bytes are libr4d's and libr3's own, and no hook is looked up in another plugin. The layout loops run on the CPU level picked at run time (r4d_hsimd).
include("${RADIANCE_SRC}/cmake/RadSimdLevels.cmake")
rad_simd_level_objects(r4d_hsimd "${r4d}/r4d_hsimd_kernels.cpp" r4d_simd_objects
  DEFINE R4D_HSIMD_LEVEL INCLUDES "${r4d}")
# libr4d's grouped routed-expert unit, the base of the owned W4 Gemv row (w4_gemv_row.hip), included from the pinned source with its own flags from libr4d's build
# file. It is built for gfx1201 only: the gfx1100 device pass of this plugin skips it (that card's helper library is libr3d-bc, whose unit carries the native gfx11
# rewrite), so the plugin's gfx1100 code object holds no kernel of it and the row is never launched there.
include(${CMAKE_CURRENT_SOURCE_DIR}/../../shim/r3_groups.cmake)
r3_read_unit_lines("${RADIANCE_SRC}" unit_lines)
set(moe_flags "")
foreach(line ${unit_lines})
  r3_unit_fields("${line}" unit flags)
  if(unit STREQUAL "r4d_moe")
    set(moe_flags "${flags}")
    set(moe_found ON)
  endif()
endforeach()
if(NOT moe_found)
  message(FATAL_ERROR "libr4d-bc: libr4d at this revision does not build r4d_moe")
endif()
set(moe_unit ${CMAKE_CURRENT_BINARY_DIR}/units/moe_unit.hip)
# The unit defines the form and down-tile pins the remote-MoE helper resolves; this library builds hidden, so the declarations ahead of the include give them default
# visibility (libr2d-bc and libr3d-bc do the same).
file(GENERATE OUTPUT ${moe_unit} CONTENT "#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1201__)\n#include <r4d_moe.hip>\n#endif\n")
set_source_files_properties(${moe_unit} PROPERTIES COMPILE_OPTIONS "${moe_flags}")
# libr4d's int8 GEMM unit, from a copy with this component's block rules applied (native/*.rw): the build tree only, libr4d's sources are not edited.
set(r4d_rw ${CMAKE_CURRENT_BINARY_DIR}/r4d-src)
execute_process(
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py --source ${r4d} --out ${r4d_rw}
          --rules ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt --native ${CMAKE_CURRENT_SOURCE_DIR}/native
  RESULT_VARIABLE rewrite_rc OUTPUT_VARIABLE rewrite_out ERROR_VARIABLE rewrite_err)
if(NOT rewrite_rc EQUAL 0)
  message(FATAL_ERROR "libr4d-bc: r3_rewrite.py failed: ${rewrite_err}")
endif()
file(GLOB bc_native_rules CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/native/*.rw)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${bc_native_rules} ${r4d}/r4d_gemm_i8a8.hip)
# GLM15: the fused q/k norm, rotary and packed 16/8 store at head size 128, from libgeneric's unit with the rules in kernel-shared/packed.
set(packed_dir ${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/packed)
file(GLOB packed_rules CONFIGURE_DEPENDS ${packed_dir}/*.rw ${packed_dir}/*.inc)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${packed_rules} ${packed_dir}/generate.py
    ${RADIANCE_SRC}/libgeneric/gen_qkv_norm_rope.hip ${r4d}/r4d_b16_kv.h)
execute_process(COMMAND ${Python3_EXECUTABLE} -B ${packed_dir}/generate.py ${RADIANCE_SRC} ${CMAKE_CURRENT_BINARY_DIR} qkv
    COMMAND_ERROR_IS_FATAL ANY)
set_source_files_properties(${CMAKE_CURRENT_BINARY_DIR}/packed_qkv.hip PROPERTIES INCLUDE_DIRECTORIES "${RADIANCE_SRC}/libgeneric;${RADIANCE_SRC}/kernelcommon")
set_source_files_properties(packed_global.hip PROPERTIES INCLUDE_DIRECTORIES "${r4d_rw}")
set(window_unit ${CMAKE_CURRENT_BINARY_DIR}/units/packed_window.hip)
file(GENERATE OUTPUT ${window_unit} CONTENT "#define BC_PACKED_WINDOW_ONLY 1\n#include \"../r4d-src/r4d_attn_paged_window.hip\"\nextern \"C\" int bc_rad_attn_window_h128_gqa16_b16i8(const RadArgs* a, RadStream s) { return r4d_win::launch_attn<128, 16, 3>(a, s); }\n")
rad_add_plugin(libr4d-bc kernels
  SOURCES     "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/host/registry.cpp" "${r4d}/r4d_shapes.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/extra_rows.cpp"
              ${r4d}/r4d_iqr_layout.cpp ${r4d}/r4d_layout.cpp ${r4d}/r4d_fp8_layout.cpp ${r4d}/r4d_fuse.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../libr2d-bc/r2_w4_rows_contract.cpp ${CMAKE_CURRENT_SOURCE_DIR}/r4d_cfg_gemm.cpp ${CMAKE_CURRENT_SOURCE_DIR}/../../shim/bc_helper_config.cpp ${r4d}/r4d_hsimd.cpp ${r4d_simd_objects}
  HIP_SOURCES packed_global.hip ${window_unit}
              "${CMAKE_CURRENT_SOURCE_DIR}/had_quant_act_fp8.hip" ${moe_unit} "${CMAKE_CURRENT_SOURCE_DIR}/w4_gemv_row.hip"
              ${r4d}/r4d_keyed.hip ${r4d_rw}/r4d_gemm_i8a8.hip ${CMAKE_CURRENT_BINARY_DIR}/packed_qkv.hip
  GPU_TARGETS gfx1201
  INCLUDES    ${CMAKE_CURRENT_SOURCE_DIR} ${r4d} ${RADIANCE_SRC}/libquant ${RADIANCE_SRC}/kernelcommon ${CMAKE_CURRENT_SOURCE_DIR}/../../shim)   # the gfx11 instruction stand-ins (bc_gfx11_i8.h)
target_include_directories(libr4d-bc PRIVATE ${RADIANCE_SRC}/abi)
include(${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/iqr/iqr.cmake)
bc_add_iqr_rows(libr4d-bc)
# libr4d builds its device code at C++17: the owned copies of its units do the same (contraction is off for every plugin: rad_add_plugin).
set_target_properties(libr4d-bc PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
target_compile_definitions(libr4d-bc PRIVATE BC_PLUGIN_NAME="libr4d-bc" BC_PLUGIN_ARCH="gfx1201" BC_QUANT_CONCURRENT=1)
target_link_libraries(libr4d-bc PRIVATE ${CMAKE_DL_LIBS} ${RAD_HIP_RUNTIME})
# The compiled upstream units define many symbols of their own (r4d_shape_*, r4d_fuse_*, r4d_hsimd_*, the included quantiser's r4d_* entry points): the plugin exports
# only the plugin ABI and what the IQR overlay exported before them (exports.map).
target_link_options(libr4d-bc PRIVATE
  "LINKER:--no-undefined"
  "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
set_property(TARGET libr4d-bc APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")

# The built-plugin test: the row table and hook contract of the BUILT libr4d-bc.so (a declared component test, component.toml [test] targets). The lane's component-tests
# step runs it with BC_REQUIRE_BUILT=1: a missing artifact or a mismatch fails, and so does a skipped test.
include(CTest)
if(BUILD_TESTING)
  get_filename_component(bc_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  add_custom_target(libr4d_bc_built_plugin_tests DEPENDS libr4d-bc)
  add_test(NAME libr4d_bc_built_plugin_tests
    COMMAND ${Python3_EXECUTABLE} -m tools.tests.release.run_libr4d_bc_built_plugin_tests test_libr4d_bc_built_rows test_kernel_shadows
    WORKING_DIRECTORY ${bc_repo_root})
  set_tests_properties(libr4d_bc_built_plugin_tests PROPERTIES ENVIRONMENT
    "PYTHONPATH=${bc_repo_root}/tools:${bc_repo_root};BC_WORK_ROOT=${CMAKE_BINARY_DIR};BC_REQUIRE_BUILT=1;BC_LIBR4D_BC_SO=$<TARGET_FILE:libr4d-bc>;BC_SHADOW_LIBRARY=libr4d-bc;BC_SHADOW_OURS=$<TARGET_FILE:libr4d-bc>;BC_SHADOW_UPSTREAM=libr4d,libgeneric;BC_SHADOW_HOMES=${CMAKE_BINARY_DIR}/../../radiance_home,${RADIANCE_HOME}")
endif()

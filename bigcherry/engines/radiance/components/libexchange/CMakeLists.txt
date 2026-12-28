cmake_minimum_required(VERSION 3.21)
project(libexchange LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
set(shared "${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/exchange")
set(r4d "${RADIANCE_SRC}/libr4d")
set(rw "${CMAKE_CURRENT_BINARY_DIR}/r4d-src")
# Apply the same store-counter rule used by the gfx11 overlay.
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py
  --source ${r4d} --out ${rw} --rules ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt
  COMMAND_ERROR_IS_FATAL ANY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/../../rewrite/r3_rewrite.py ${CMAKE_CURRENT_SOURCE_DIR}/rewrites.txt)
# The shared host dispatcher references both the fused IQ8R launcher and the FP8 group helper.
set(units r4d_fused_quant r4d_quant_act_fp8 r4d_ar_entry r4d_ar_gather_2rank r4d_ar_oneshot_2rank_exact r4d_ar_oneshot_2rank_wht6
          r4d_ar_ln_had_quant_i8 r4d_ar_oneshot_Nrank_exact r4d_ar_gather_Nrank r4d_ar_twoshot_Nrank_exact)
foreach(u IN LISTS units)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${u}.hip)
  if(u MATCHES "^r4d_ar_")
    set(prefix "#define BC_LIBR3_NATIVE 1\n")
  else()
    set(prefix "")
  endif()
  file(GENERATE OUTPUT ${w} CONTENT "${prefix}#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"../r4d-src/${u}.hip\"\n")
  list(APPEND gfx11_units ${w})
  list(APPEND gfx12_units ${r4d}/${u}.hip)
endforeach()
function(exchange_plugin name card)
  rad_add_plugin(${name} kernels
    SOURCES registry.cpp ${shared}/../gfx1100/dispatch.cpp ${shared}/collectives_rows.cpp ${shared}/config.cpp ${r4d}/r4d_shapes.cpp ${r4d}/r4d_fuse.cpp
    HIP_SOURCES ${ARGN}
    GPU_TARGETS ${card}
    INCLUDES ${shared} ${r4d} ${RADIANCE_SRC}/kernelcommon ${RADIANCE_SRC}/libquant
             ${RADIANCE_SRC}/libhalo ${CMAKE_CURRENT_SOURCE_DIR}/../../shim ${RADIANCE_SRC})
  target_compile_definitions(${name} PRIVATE BC_EXCHANGE_NAME="${name}" BC_EXCHANGE_CARD="${card}")
  set_target_properties(${name} PROPERTIES HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  target_compile_options(${name} PRIVATE -ffunction-sections -fdata-sections)
  target_link_options(${name} PRIVATE "LINKER:--version-script=${CMAKE_CURRENT_SOURCE_DIR}/exports.map"
                      "LINKER:--no-undefined" "LINKER:--gc-sections")
  set_property(TARGET ${name} APPEND PROPERTY LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/exports.map")
endfunction()
exchange_plugin(libexchange gfx1201 ${gfx12_units})
target_compile_definitions(libexchange PRIVATE BC_EXCHANGE_GFX12)
exchange_plugin(libexchange_gfx11 gfx1100 ${gfx11_units})

set_target_properties(libexchange_gfx11 PROPERTIES
  CXX_VISIBILITY_PRESET hidden HIP_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

include(CTest)
if(BUILD_TESTING)
  get_filename_component(repo "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)
  function(exchange_test target name upstream)
    add_custom_target(${target} DEPENDS ${name})
    add_test(NAME ${target}
      COMMAND ${Python3_EXECUTABLE} -m unittest tools.tests.release.test_collective_rows_in_libexchange
              tools.tests.release.test_kernel_shadows
      WORKING_DIRECTORY ${repo})
    set_tests_properties(${target} PROPERTIES ENVIRONMENT
      "PYTHONPATH=${repo}/tools:${repo};BC_WORK_ROOT=${CMAKE_BINARY_DIR};BC_REQUIRE_BUILT=1;BC_EXCHANGE_SO=$<TARGET_FILE:${name}>;BC_REFERENCE_SO=${RADIANCE_HOME}/kernels/libr4d.so;BC_SHADOW_LIBRARY=${name};BC_SHADOW_OURS=$<TARGET_FILE:${name}>;BC_SHADOW_UPSTREAM=${upstream};BC_SHADOW_HOMES=${CMAKE_BINARY_DIR}/../../radiance_home,${RADIANCE_HOME};BC_RADIANCE_SRC=${RADIANCE_SRC};BC_HOST_CXX=${CMAKE_CXX_COMPILER}")
  endfunction()
  exchange_test(exchange_gfx11_tests libexchange_gfx11 libr3d)
  exchange_test(exchange_gfx12_tests libexchange libr4d)
endif()

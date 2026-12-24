# libgeneric-gfx11: upstream's libgeneric, unchanged, built for the card(s) in R3_TARGETS (gfx1100) under the plugin name
# libgeneric_gfx11, so a served row no BigCherry library declares still finds its generic implementation on gfx11.
# The engine build covers only RAD_GPU_TARGETS (libr4d's cards); bc_generic.cmake builds the same sources for these.
cmake_minimum_required(VERSION 3.21)
project(libgeneric_gfx11 LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(R3_TARGETS "gfx1100" CACHE STRING "GPU targets libgeneric is compiled for")
set(RADIANCE_SRC "" CACHE PATH "radiance source tree (libgeneric is read from it)")
if(NOT EXISTS "${RADIANCE_SRC}/libgeneric/CMakeLists.txt")
  message(FATAL_ERROR "libgeneric-gfx11: -DRADIANCE_SRC must name a radiance source tree (no ${RADIANCE_SRC}/libgeneric)")
endif()
include(${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/generic/bc_generic.cmake)
bc_add_generic(libgeneric_gfx11 "${R3_TARGETS}")

# Build upstream's speculative coupling rows for this component's cards.
# Function scope prevents the component targets from leaking into other builds.
function(bc_add_spechub_gfx11)
  if(NOT RAD_HIP_FOUND)
    message(FATAL_ERROR "spechub_gfx11 requires a HIP-enabled radiance package")
  endif()
  set(RAD_GPU_TARGETS "${R3_TARGETS}")
  add_subdirectory("${RADIANCE_SRC}/plugin/spechub"
                   "${CMAKE_CURRENT_BINARY_DIR}/spechub")
  set_target_properties(spechub PROPERTIES OUTPUT_NAME spechub_gfx11)
  set_source_files_properties(
    "${RADIANCE_SRC}/plugin/spechub/exports.cpp"
    TARGET_DIRECTORY spechub
    PROPERTIES COMPILE_DEFINITIONS
      "rad_plugin_info=bc_upstream_spechub_info")
  target_sources(spechub PRIVATE
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/bc_spechub_info.cpp")
endfunction()
bc_add_spechub_gfx11()

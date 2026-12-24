# Build the pinned upstream RDNA2 library unchanged for gfx1030.
cmake_minimum_required(VERSION 3.21)
project(libr2d_native LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree whose libr2d is built")
if(NOT EXISTS "${RADIANCE_SRC}/libr2d/CMakeLists.txt")
  message(FATAL_ERROR "libr2d: -DRADIANCE_SRC must name a radiance source tree with libr2d/")
endif()

set(RAD_GPU_TARGETS gfx1030)
add_subdirectory("${RADIANCE_SRC}/libr2d" libr2d)

# upstream's shared kernels for this card, which libr2d imports through its generic marker: built for gfx1030 under their own plugin name (the engine build skips this card).
include(${CMAKE_CURRENT_SOURCE_DIR}/../kernel-shared/generic/bc_generic.cmake)
bc_add_generic(libgeneric_gfx1030 "gfx1030")

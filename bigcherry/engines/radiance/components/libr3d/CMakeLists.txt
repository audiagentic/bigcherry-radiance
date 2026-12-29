# Upstream's RDNA3 kernel library, built unchanged from the selected engine source. The stock engine build targets
# gfx1201 and so skips libr3d (its file says "a build targeting other cards skips libr3d"); this component is the same
# source built for gfx1100, as a separate library so the release carries it in its verified membership.
cmake_minimum_required(VERSION 3.21)
project(libr3d_native LANGUAGES CXX HIP)
find_package(radiance REQUIRED)
rad_plugin_defaults()

set(RADIANCE_SRC "" CACHE PATH "radiance source tree whose libr3d is built")
if(NOT EXISTS "${RADIANCE_SRC}/libr3d/CMakeLists.txt")
  message(FATAL_ERROR "libr3d: -DRADIANCE_SRC must name a radiance source tree with libr3d/")
endif()

set(RAD_GPU_TARGETS gfx1100)
add_subdirectory("${RADIANCE_SRC}/libr3d" libr3d)

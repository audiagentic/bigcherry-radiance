# Register the component after the matched native graph has declared rad_core.
# Standard project include extension: no vendor source edit or installed core SDK.
include_guard(GLOBAL)
include(CTest)
function(bc_add_matched_worker)
  set(RADIANCE_SRC "${CMAKE_SOURCE_DIR}")
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CMakeLists.txt")
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL bc_add_matched_worker)

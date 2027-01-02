# Register the component after the matched native graph has declared rad_core.
# Standard project include extension: no vendor source edit or installed core SDK.
include_guard(GLOBAL)
include(CTest)
# The unpatched radiance-native source shares this entry point.
set(bc_remote_dir "${CMAKE_CURRENT_LIST_DIR}/engine")
file(STRINGS "${CMAKE_SOURCE_DIR}/core/engine.h" bc_remote_calls
     REGEX "^#include \"place/bc_moe_remote_engine[.]h\"")
if(bc_remote_calls)
  foreach(path abi/bc_moe_remote.h core/place/bc_moe_remote.cpp core/place/bc_moe_remote_engine.h
               core/place/bc_moe_remote_place.h arch/common/bc_moe_remote_block.h tests/bc_moe_remote_fakes.h)
    if(EXISTS "${CMAKE_SOURCE_DIR}/${path}")
      message(FATAL_ERROR "Upstream owns remote MoE path ${path}")
    endif()
  endforeach()
  # The moved block includes rad_linear.h, previously a sibling.
  set(bc_remote_includes "${CMAKE_SOURCE_DIR}/arch/common")
  foreach(dir . abi core core/place arch/common)
    list(APPEND bc_remote_includes "${bc_remote_dir}/${dir}")
  endforeach()
  foreach(dir IN LISTS bc_remote_includes)
    include_directories("$<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CXX>:${dir}>>")
  endforeach()
endif()

function(bc_add_matched_worker)
  if(bc_remote_calls)
    target_sources(rad_core PRIVATE
      "${bc_remote_dir}/core/place/bc_moe_remote.cpp"
      "${bc_remote_dir}/core/place/bc_moe_remote_build.cpp")
    install(FILES "${bc_remote_dir}/abi/bc_moe_remote.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/radiance")
    install(FILES "${bc_remote_dir}/arch/common/bc_moe_remote_block.h" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/radiance/arch")
  endif()
  # The CPU scheduler suite links the same rad_core without the HIP worker.
  if(RAD_WITH_HIP STREQUAL "OFF")
    return()
  endif()
  set(RADIANCE_SRC "${CMAKE_SOURCE_DIR}")
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/CMakeLists.txt")
  # The worker, the runner library and the two harnesses compile the same .cpp as HIP. Their
  # native executor includes both runtime/ctx.h and the architecture blocks.
  if(bc_remote_calls)
    foreach(worker r3_moe_worker bc_expert_runners r3_native_iq8r_worker_test r3_native_iqr_worker_test)
      if(TARGET ${worker})
        target_include_directories(${worker} PRIVATE ${bc_remote_includes})
      endif()
    endforeach()
  endif()
endfunction()
cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL bc_add_matched_worker)

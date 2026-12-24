# Upstream's shared kernels (libgeneric) for a BigCherry kernel component's own cards. The engine build covers only the cards
# RAD_GPU_TARGETS names (libr4d's), so each component builds them for its targets as <name>.so, under its own plugin name
# (the loader refuses two plugins of one name).
function(bc_add_generic name targets)
  set(RAD_GPU_TARGETS "${targets}")
  add_subdirectory(${RADIANCE_SRC}/libgeneric ${CMAKE_CURRENT_BINARY_DIR}/libgeneric)
  set_target_properties(libgeneric PROPERTIES OUTPUT_NAME ${name})
  set_source_files_properties(${RADIANCE_SRC}/libgeneric/gen_rows.cpp TARGET_DIRECTORY libgeneric
      PROPERTIES COMPILE_DEFINITIONS "rad_plugin_info=gen_up_plugin_info")
  target_sources(libgeneric PRIVATE ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/bc_generic_info.cpp)
  target_compile_definitions(libgeneric PRIVATE BC_GENERIC_NAME="${name}")
endfunction()

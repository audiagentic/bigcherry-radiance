# The owned IQR GEMM rows: one table and one unit, shared source. Each library that serves them includes this file and compiles it for its own card.
get_filename_component(bc_iqr ${CMAKE_CURRENT_LIST_DIR} ABSOLUTE)
function(bc_add_iqr_rows target)
  target_sources(${target} PRIVATE ${bc_iqr}/iqr_rows.cpp ${bc_iqr}/bc_8a8_host.cpp
    ${bc_iqr}/bc_iqr_gemm.hip)
  target_include_directories(${target} PRIVATE ${bc_iqr})
endfunction()

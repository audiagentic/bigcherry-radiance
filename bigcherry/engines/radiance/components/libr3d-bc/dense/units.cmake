# The m16 launcher forwards to m64. Recurrent GDN gets its geometry from the row table.
set(dense_gdn_units)
foreach(u s09_gdn_rec:r4d_gdn_recurrent_update_k128_v128_bf16_fp32state
          s09_gemm_m16:r4d_gemm_bf16_nt_m16 s09_gemm_m64:r4d_gemm_bf16_nt_m64
          s09_gemm_w2a8:r4d_gemm_w2a8_nt s09_prefetch:r4d_prefetch)
  string(REPLACE ":" ";" parts ${u})
  list(GET parts 0 wname)
  list(GET parts 1 src)
  if(wname STREQUAL "s09_gemm_m16" OR wname STREQUAL "s09_prefetch")
    list(APPEND dense_gdn_units "${r4d}/${src}.hip")
    continue()
  endif()
  if(wname STREQUAL "s09_gdn_rec")
    list(APPEND dense_gdn_units "${r4d_rw}/${src}.hip")
    continue()
  endif()
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${wname}.hip)
  if(wname STREQUAL "s09_gemm_w2a8")
    set(header "#include \"bc_gfx11_i8.h\"\n")
  else()
    set(header "#include \"bc_gfx11_compat.h\"\n")
  endif()
  file(GENERATE OUTPUT ${w} CONTENT "${header}#include \"../r4d-src/${src}.hip\"\n")
  list(APPEND dense_gdn_units ${w})
endforeach()

# libr4d's fused gate / norm quantiser unit (RCS29 S10) with the store-counter rule of rewrites.txt applied by the parent rewrite step.
set(fused_quant_unit "${r4d_rw}/r4d_fused_quant.hip")

# The parent rewrite step still applies kernel-shared/gfx1100/r4d_gemm_i8a8.hip.rw.
set(i8a8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/i8a8.hip)
include("${CMAKE_CURRENT_LIST_DIR}/../../kernel-shared/gfx1100/i8a8.cmake")
bc_i8a8_unit("")

set(dense_gdn_rows "${CMAKE_CURRENT_LIST_DIR}/dense_gdn_rows.cpp")
set(fused_quant_rows "${CMAKE_CURRENT_LIST_DIR}/fused_quant_rows.cpp")
set(i8a8_rows "${CMAKE_CURRENT_LIST_DIR}/i8a8_rows.cpp")

set(dense_gdn_units "${r4d_rw}/r4d_gdn_recurrent_update_k128_v128_bf16_fp32state.hip" "${r4d}/r4d_prefetch.hip")

# libr4d's fused gate / norm quantiser unit (RCS29 S10) with the store-counter rule of rewrites.txt applied by the parent rewrite step.
set(fused_quant_unit "${r4d_rw}/r4d_fused_quant.hip")

# The parent rewrite step still applies kernel-shared/gfx1100/r4d_gemm_i8a8.hip.rw.
set(i8a8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/i8a8.hip)
include("${CMAKE_CURRENT_LIST_DIR}/../../kernel-shared/gfx1100/i8a8.cmake")
bc_i8a8_unit("")

set(dense_gdn_rows "${CMAKE_CURRENT_LIST_DIR}/dense_gdn_rows.cpp")
set(fused_quant_rows "${CMAKE_CURRENT_LIST_DIR}/fused_quant_rows.cpp")
set(i8a8_rows "${CMAKE_CURRENT_LIST_DIR}/i8a8_rows.cpp")

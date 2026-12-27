# libr4d's dense GEMM, gdn and prefetch units (RCS29 S09): unchanged text through the shim headers (libr3 compiles the same text with r3_compat.h only). The chunk-scan unit stays
# although its row is gone (RUM32 D3-2): it defines r4d_gdn_dims, which the recurrent-update launchers call. The m64 unit stays for the same reason: gemm_bf16_nt_m16's
# launcher calls r4d_rad_gemm_bf16_m64.
set(dense_gdn_wrappers)
foreach(u s09_gdn_scan:r4d_gdn_chunk_scan_k128_v128_c64_bf16 s09_gdn_rec:r4d_gdn_recurrent_update_k128_v128_bf16_fp32state
          s09_gemm_m16:r4d_gemm_bf16_nt_m16 s09_gemm_m64:r4d_gemm_bf16_nt_m64
          s09_gemm_w2a8:r4d_gemm_w2a8_nt s09_prefetch:r4d_prefetch)
  string(REPLACE ":" ";" parts ${u})
  list(GET parts 0 wname)
  list(GET parts 1 src)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/${wname}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"../r4d-src/${src}.hip\"\n")
  list(APPEND dense_gdn_wrappers ${w})
endforeach()

# libr4d's fused gate / norm quantiser unit (RCS29 S10) with the store-counter rule of rewrites.txt applied by the parent rewrite step.
set(fused_quant_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/fused_quant.hip)
file(GENERATE OUTPUT ${fused_quant_wrapper} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_i8.h\"\n#include \"bc_gfx11_fp8.h\"\n#include \"../r4d-src/r4d_fused_quant.hip\"\n")

# The parent rewrite step still applies native/r4d_gemm_i8a8.hip.rw.
set(i8a8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/i8a8.hip)
include("${CMAKE_CURRENT_LIST_DIR}/../../kernel-shared/gfx1100/i8a8.cmake")
bc_i8a8_unit("")

set(dense_gdn_rows "${CMAKE_CURRENT_LIST_DIR}/dense_gdn_rows.cpp")
set(fused_quant_rows "${CMAKE_CURRENT_LIST_DIR}/fused_quant_rows.cpp")
set(i8a8_rows "${CMAKE_CURRENT_LIST_DIR}/i8a8_rows.cpp")

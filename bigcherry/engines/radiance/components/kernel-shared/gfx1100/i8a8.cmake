# Both tables use the same K-parallel templates. Only the experimental table
# instantiates the wide multi-projection launcher.
function(bc_i8a8_unit extra)
  file(GENERATE OUTPUT ${i8a8_wrapper} CONTENT "#include \"bc_gfx11_i8.h\"\n#include \"../r4d-src/r4d_gemm_i8a8.hip\"\n${extra}")
endfunction()

# The host declaration sources are libr4d's own list (R4D_DECLARATION), so one libr4d adds is built here too; a
# hand-kept copy once missed r4d_iqr_layout.cpp and every IQR layout became a stub.
file(READ ${RADIANCE_SRC}/libr4d/CMakeLists.txt r4d_cmake)
string(REGEX MATCH "set\\(R4D_DECLARATION([^)]*)\\)" _ "${r4d_cmake}")
string(REGEX REPLACE "[ \t\r\n]+" ";" r4d_decl "${CMAKE_MATCH_1}")
list(FILTER r4d_decl INCLUDE REGEX "\\.cpp$")
if(NOT "r4d_rows.cpp" IN_LIST r4d_decl)
  message(FATAL_ERROR "${PROJECT_NAME}: could not read R4D_DECLARATION from ${RADIANCE_SRC}/libr4d/CMakeLists.txt")
endif()
set(declaration "")
foreach(f ${r4d_decl})
  list(APPEND declaration ${r4d}/${f})
endforeach()
# libr4d's host dispatch table calls one implementation per supported CPU SIMD level.
# Include those objects in both the link and the symbol scan, so layout calls cannot become stubs.
include(${RADIANCE_SRC}/cmake/RadSimdLevels.cmake)
rad_simd_level_objects(r4d_hsimd ${r4d}/r4d_hsimd_kernels.cpp r4d_simd_objects
  DEFINE R4D_HSIMD_LEVEL INCLUDES ${r4d})
list(APPEND declaration ${r4d_simd_objects})
# The native-block (llama.cpp GGUF) GEMMs: libr4d appends their layout and libquant's block definition to
# R4D_DECLARATION and defines R4D_HAVE_GGML only when libquant sits beside it, and r4d_ds41_ggml.inc declares the
# gemm_nt/moe_gemm/logits_gemm/embed_lookup ggml rows only under that definition. The first-block read above sees
# neither, so without this the kernels were built for gfx11 but their rows were compiled out. Same condition and
# same file list as libr4d, read from its own CMakeLists.txt. Opt-in: only a component that sets R3_DECLARE_GGML before including this file (libr3)
# gets it; libr2 includes this file too and keeps exactly the declaration it had.
set(r4d_have_ggml OFF)
if(R3_DECLARE_GGML AND EXISTS ${RADIANCE_SRC}/libquant/lq_ggml_planes.cpp)
  string(REGEX MATCH "if\\(EXISTS \\$\\{R4D_GGML_DIR\\}/lq_ggml_planes\\.cpp\\)[ \t\r\n]*list\\(APPEND R4D_DECLARATION([^)]*)\\)" _ "${r4d_cmake}")
  string(REGEX REPLACE "[ \t\r\n]+" ";" r4d_ggml_decl "${CMAKE_MATCH_1}")
  list(FILTER r4d_ggml_decl INCLUDE REGEX "\\.cpp$")
  if(NOT "r4d_ds41_ggml_layout.cpp" IN_LIST r4d_ggml_decl)
    message(FATAL_ERROR "${PROJECT_NAME}: could not read the R4D_HAVE_GGML declaration list from ${RADIANCE_SRC}/libr4d/CMakeLists.txt")
  endif()
  foreach(f ${r4d_ggml_decl})
    string(REPLACE "\${R4D_GGML_DIR}" "${RADIANCE_SRC}/libquant" f "${f}")
    if(IS_ABSOLUTE "${f}")
      # libr4d compiles these from inside its own source tree, so its objects are named relative to it. Here they are outside libr3's source and
      # build trees, and an object named after an absolute source path breaks under the lane's compiler launcher (bc-ccache replaces the real
      # source directory inside every argument, the object path included). Compile a copy in the build tree instead, as the r4d-src copies of
      # libr4d's own units are; the copy follows the source (CMAKE_CONFIGURE_DEPENDS), and libquant's headers are still found on the include path.
      get_filename_component(f_name "${f}" NAME)
      file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/libquant-src)
      file(COPY_FILE "${f}" ${CMAKE_CURRENT_BINARY_DIR}/libquant-src/${f_name} ONLY_IF_DIFFERENT)
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${f}")
      list(APPEND declaration ${CMAKE_CURRENT_BINARY_DIR}/libquant-src/${f_name})
    else()
      list(APPEND declaration ${r4d}/${f})
    endif()
  endforeach()
  set(r4d_have_ggml ON)
endif()

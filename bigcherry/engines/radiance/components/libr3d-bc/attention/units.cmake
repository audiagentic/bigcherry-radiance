# The paged attention unit with BC_LIBR3_NATIVE and O_R3NATIVE (shim/bc_attn_native.h, owner rad0056). Fail here, not at run time, if the composed
# patch headers lack the native implementation: a unit that silently compiled the non-native form would serve the wrong instantiation.
foreach(h bc_b16_prefill_impl.h bc_b16_decode_impl.h)
  file(STRINGS ${r4d}/${h} native_impl REGEX "BC_LIBR3_NATIVE")
  if(NOT native_impl)
    message(FATAL_ERROR "-bc: libr4d/${h} has no BC_LIBR3_NATIVE form; apply managed patch rad0056_b16i8_kv to RADIANCE_SRC")
  endif()
endforeach()
# The E4M3 conversion specialisation (shim/bc_attn_fp8_f16.h) replaces fp8x8_to_16x4w of r4d_dt16.h without editing it: fail here if the units stop including that
# header, or it stops defining the template, or the impl headers stop calling it (the specialisation would then be dead or not match).
foreach(u r4d_attn_prefill_h256_gqa6.hip r4d_attn_decode_h256_gqa6.hip)
  file(STRINGS ${r4d}/${u} dt16_inc REGEX "#include \"r4d_dt16.h\"")
  if(NOT dt16_inc)
    message(FATAL_ERROR "-bc: libr4d/${u} no longer includes r4d_dt16.h; the fp8x8_to_16x4w specialisation (shim/bc_attn_fp8_f16.h) needs rework")
  endif()
endforeach()
file(STRINGS ${r4d}/r4d_dt16.h dt16_def REGEX "^__device__ __forceinline__ void fp8x8_to_16x4w\\(uint2 [A-Za-z_0-9]+, uint32_t\\* [A-Za-z_0-9]+\\)")
if(NOT dt16_def)
  message(FATAL_ERROR "-bc: libr4d/r4d_dt16.h no longer defines template fp8x8_to_16x4w(uint2, uint32_t*); rework shim/bc_attn_fp8_f16.h")
endif()
foreach(h bc_b16_prefill_impl.h bc_b16_decode_impl.h)
  file(STRINGS ${r4d}/${h} fp8_calls REGEX "fp8x8_to_16x4w<")
  if(NOT fp8_calls)
    message(FATAL_ERROR "-bc: libr4d/${h} no longer calls fp8x8_to_16x4w<D>; the specialisation in shim/bc_attn_fp8_f16.h would be dead")
  endif()
endforeach()
set(attn_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn.hip)
file(GENERATE OUTPUT ${attn_wrapper} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_h256_gqa6.hip\"\n")
# GQA4 supplies the drafter decode. GQA8w supplies the window prefill and scratch helpers.
set(attn_geo_wrappers "")
foreach(geo h128_gqa4 h128_gqa8w)
  set(w ${CMAKE_CURRENT_BINARY_DIR}/units/attn_${geo}.hip)
  file(GENERATE OUTPUT ${w} CONTENT "#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_${geo}.hip\"\n")
  list(APPEND attn_geo_wrappers ${w})
endforeach()
# Glimmer / MiniCPM5-2B global h128 gqa-8 unit (GLM05): libr4d's r4d_attn_paged_gqa8.hip as upstream builds it (its defaults), no rewrite, same shim headers.
set(attn_h128_gqa8_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn_h128_gqa8.hip)
file(GENERATE OUTPUT ${attn_h128_gqa8_wrapper} CONTENT "#define BC_G8_NATIVE_LAUNCH 1\n#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_gqa8.hip\"\n")
# Muse Glimmer at two ranks (GLM02): local gqa 16. The global prefill and decode unit (libr4d's r4d_attn_paged_h128_gqa16.hip, its h128 leg only) and the any-window
# unit (r4d_attn_paged_window.hip, every geometry it builds), with the compatibility header and window specializations, no rewrite.
set(attn_h128_gqa16_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn_h128_gqa16.hip)
file(GENERATE OUTPUT ${attn_h128_gqa16_wrapper} CONTENT "#define BC_G8_NATIVE_LAUNCH 1\n#include \"bc_gfx11_compat.h\"\n#include \"bc_gfx11_attn.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_h128_gqa16.hip\"\n")
set(attn_window_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/attn_window.hip)
file(GENERATE OUTPUT ${attn_window_wrapper} CONTENT "#define BC_WIN_NATIVE_LAUNCH 1\n#include \"bc_gfx11_compat.h\"\n#include \"bc_attn_native.h\"\n#include \"bc_attn_fp8_f16.h\"\n#include \"../r4d-src/r4d_attn_paged_window.hip\"\n")

# Packed 16/8 readers share packed_dir with the fused QKV store.
execute_process(COMMAND ${Python3_EXECUTABLE} -B ${packed_dir}/generate.py ${r3d} ${CMAKE_CURRENT_BINARY_DIR} 6
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${Python3_EXECUTABLE} -B ${packed_dir}/generate.py ${r3d} ${CMAKE_CURRENT_BINARY_DIR} 8
    COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND ${Python3_EXECUTABLE} -B ${packed_dir}/generate.py ${r3d} ${CMAKE_CURRENT_BINARY_DIR} h128
    COMMAND_ERROR_IS_FATAL ANY)

set(attn_decode_rows "${CMAKE_CURRENT_LIST_DIR}/attn_decode_rows.cpp")
set(attn_h128_gqa16_rows "${CMAKE_CURRENT_LIST_DIR}/attn_h128_gqa16_rows.cpp")
set(attn_h128_gqa8_rows "${CMAKE_CURRENT_LIST_DIR}/attn_h128_gqa8_rows.cpp")
set(attn_prefill_rows "${CMAKE_CURRENT_LIST_DIR}/attn_prefill_rows.cpp")
set(packed_rows "${CMAKE_CURRENT_LIST_DIR}/packed_rows.cpp")
set(attn_h128_i8_prefill "${CMAKE_CURRENT_SOURCE_DIR}/attn_h128_i8_prefill.hip")
set(attn_h128_i8_decode "${CMAKE_CURRENT_SOURCE_DIR}/attn_h128_i8_decode.hip")

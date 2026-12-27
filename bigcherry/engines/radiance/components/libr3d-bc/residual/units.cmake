# libr4d's gated-residual unit (the rewritten r4d-src copy, native/r4d_hc_bf16.hip.rw) in a wrapper of its own (RCS29 S12): through the compat header alone, no
# register cap and no E4M3 conversion override, which assembles to the same text as libr3's build of the unit for all 512 kernels. The macros rename its extern "C"
# entry points (suffix _p); kernels are in an anonymous namespace.
set(hc_pristine_wrapper ${CMAKE_CURRENT_BINARY_DIR}/units/hc_pristine.hip)
set(hc_p_names r4d_hc_rcp_check r4d_rad_hc_cast_add r4d_rad_hc_cast_route r4d_rad_hc_cast_tgate_add r4d_rad_hc_token_gate_add r4d_rad_hc_token_gate_eval r4d_rad_hc_token_gate_pid r4d_hc_read_pin_decode r4d_hc_read_pin_prefill r4d_rad_hc_enter r4d_rad_hc_project r4d_rad_hc_project_mean r4d_rad_hc_read r4d_rad_hc_read_scratch r4d_rad_hc_write r4d_rad_hc_write_read r4d_rad_mtp_enter r4d_rad_mtp_enter_scratch)
set(hc_p_content "#include \"bc_gfx11_compat.h\"\n")
foreach(n ${hc_p_names})
  string(APPEND hc_p_content "#define ${n} ${n}_p\n")
endforeach()
string(APPEND hc_p_content "#include <r4d-src/r4d_hc_bf16.hip>\n")
file(GENERATE OUTPUT ${hc_pristine_wrapper} CONTENT "${hc_p_content}")

set(hc_read_unit "${r3d}/r3dh_hc_read.hip")
set(hc_rows "${CMAKE_CURRENT_LIST_DIR}/hc_rows.cpp")
set(hc_layout "${CMAKE_CURRENT_LIST_DIR}/hc_layout.cpp")
set(hc_shapes "${CMAKE_CURRENT_LIST_DIR}/hc_shapes.cpp")

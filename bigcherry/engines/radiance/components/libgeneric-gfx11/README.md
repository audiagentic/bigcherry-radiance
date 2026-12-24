# libgeneric-gfx11

## Summary

Upstream's shared kernels (libgeneric) built unchanged for gfx1100 as `libgeneric_gfx11.so`, the generic fallback listed behind
`libr3d-bc` for every row no BigCherry library declares.

## Outcome

Split out of libr3 (RCS29 S02) so the fallback survives libr3's retirement. With libr3's removal (S14) the file was renamed from
`libr3_generic.so`, with no alias; the engine finds it by its exported marker, the MoE helper by name beside `libr3d-bc.so`. libr2d reuses `../kernel-shared/generic/bc_generic.cmake` for its gfx1030 build.

## Detail

`CMakeLists.txt` includes `../kernel-shared/generic/bc_generic.cmake` (`bc_add_generic`), which adds upstream's `libgeneric` directory for `R3_TARGETS`
and renames the plugin through `bc_generic_info.cpp`.

# libr2d

## Summary

Build upstream's pinned RDNA2 library directly for gfx1030, which the stock
gfx1201 engine build skips.

## Outcome

The release includes `kernels/libr2d.so` through
its existing kernel-library membership. No shipped configuration selects it.

## Detail

`kernels/libgeneric_gfx1030.so` is upstream's shared kernels (libgeneric) built for gfx1030 through `../kernel-shared/generic/bc_generic.cmake`; libr2d imports it through its generic marker, and the helper's registry ranks it after the last library that imports it. The RDNA2 helper lists `libr2d-bc.so` ahead of `libr2d.so` (`archs.yaml`).

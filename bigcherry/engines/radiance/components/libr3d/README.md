# libr3d

## Summary

Upstream's RDNA3 (gfx1100) kernel library, built unchanged from the selected engine source, so the release carries it.
Nothing selects it by default: a library no `kernels:` list names is not loaded. A configuration lists it ahead of `libr3`
to prefer upstream's rows where it has them.

## Outcome

`kernels/libr3d.so` ships in the release bundle's verified membership (the bundle takes every `radiance_home/kernels/*.so`),
and `bc-release verify` passes on a bundle packed with it. Rows are not qualified in an engine here; the measured
comparison with libr3 is the RUM34 sweep (kbench) and its engine A/B.

## Detail

The stock engine build targets gfx1201 only, and `libr3d/CMakeLists.txt` skips itself on any build with no gfx11 target
(its own note: a build targeting other cards skips libr3d), so the stock release had no libr3d. This component adds the
`libr3d` directory of the pinned source with `RAD_GPU_TARGETS` set to gfx1100. There is no BigCherry source in it.

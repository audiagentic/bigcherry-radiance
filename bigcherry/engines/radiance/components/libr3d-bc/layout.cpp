// Compile upstream libhalo's IQ8R layout and relayout hooks unchanged: libr3d's i8a8 rows (r3d_i8_gemm_rows.h) name them
// (halo_rad_layout_i8_block, halo_rad_relayout_i8_block) and upstream builds this unit into libr3d for them.
#include <halo_fp8_layout.cpp>

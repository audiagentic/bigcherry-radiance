// libr2's W4NL64 many-row moe_gemm_q row (r2_w4_rows.hip).
#pragma once

#include "rad_abi.h"

namespace r2_w4 {

constexpr const char* kRowName = "moe_gemm_w4a8_rows_bc";

// The row over libr4d's moe_gemm_w4a8 row `base`: that row's schema, layout, relayout and scratch, one priority higher,
// constrained to what the rows kernels do. `base` must outlive it.
const RadKernelInfo* row(const RadKernelInfo* base);

}  // namespace r2_w4

// Native E2M1/E8M0 experts with group-32 E4M3 activations on gfx10.3 and gfx11.
#pragma once
#include <cstring>
#include "rad_row_macros.h"
extern "C" int r4d_rad_moe_mxfp4_relu2_fp8(const RadArgs*, RadStream);
namespace mxfp4 {
#include "mxfp4_shape.inc"
constexpr RadConstraint mx[] = {
    C_GE("M", 1), C_LE("M", 32767), C_DIV("N", 32), C_DIV("K", 128),
    C_GE("n_expert", 10), C_LE("n_expert", 512), C_EQ("top_k", 10),
    C_EQ("group", 128), C_EQ("a_group", 32), C_IN("dtype", "mxfp4a8"),
};
constexpr RadConstraint fused[] = {
    C_GE("M", 1), C_LE("M", 32767), C_DIV("N", 32), C_DIV("K", 128),
    C_GE("n_expert", 10), C_LE("n_expert", 512), C_EQ("top_k", 10),
    C_EQ("group", 128), C_EQ("a_group", 32), C_IN("a_order", "token"), C_IN("dtype", "mxfp4a8"),
};
} // namespace mxfp4

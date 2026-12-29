// Both launchers consume canonical MXFP4 planes and group-32 activations.
#pragma once

#include "../nck_limits.h"
#include "rad_abi.h"
#include <cstring>
#include <memory>
#include <new>

extern "C" int r3d_rad_moe_gemm_mxfp4a8(const RadArgs*, RadStream);
extern "C" int r4d_rad_moe_mxfp4(const RadArgs*, RadStream);

namespace grouped_quant_and_gdp {
inline int grouped_mx(const RadArgs* a, RadStream stream) {
    if (!a || !a->t || a->n_t < 9) return RAD_E_INVAL;
    // Operand 8 is the sorted BF16 result with M * top_k route rows.
    if (a->t[8].shape[0] <= nck_limits::small_routes)
        return r4d_rad_moe_mxfp4(a, stream);

    // 2.14 refuses the optional tail-write skip. Keep 2.13's zero fill on
    // this path only. The gather skips peer routes. Never edit the shared
    // geometry or drop later parameters such as experts_total and M.
    if (!rad_args_geti(a, "no_zero_tail", nullptr))
        return r3d_rad_moe_gemm_mxfp4a8(a, stream);
    // Keep the usual geometry on the stack without imposing an ABI limit.
    constexpr int local_count = 16;
    RadParam local[local_count];
    std::unique_ptr<RadParam[]> extra;
    RadParam* params = local;
    if (a->n_p > local_count) {
        extra.reset(new (std::nothrow) RadParam[a->n_p]);
        if (!extra) return RAD_E_NOMEM;
        params = extra.get();
    }
    RadArgs launch = *a;
    launch.p = params;
    launch.n_p = 0;
    for (int i = 0; i < a->n_p; ++i) {
        const auto& p = a->p[i];
        if (!p.key || std::strcmp(p.key, "no_zero_tail") != 0) params[launch.n_p++] = p;
    }
    return r3d_rad_moe_gemm_mxfp4a8(&launch, stream);
}
}  // namespace grouped_quant_and_gdp

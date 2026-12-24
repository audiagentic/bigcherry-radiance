// The owned W4NL64 Gemv form's launch, shared by the owned rows that carry it (libr2d-bc's many-row row, libr3d-bc's and libr4d-bc's Gemv rows): the card's bands,
// the Gemv kernel's launch over an admitted geometry, and the op's zero fill after it. Host code that needs the HIP runtime and the device kernels of
// kernel-shared/w4/moe_w4_gemv_rows.h.
#pragma once

#include <map>
#include <mutex>

#include <hip/hip_runtime.h>

#include "../kernel-shared/w4/moe_w4_gemv_rows.h"
#include "r2_w4_rows_contract.h"

namespace r2_w4 {

/* The Gemv bands of the card this call runs on (kernel-shared/w4/w4_gemv_bands.h, by the device's arch name); null for a card with no entry. */
inline const w4_gemv::ArchBands* device_bands() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return nullptr;
    static std::mutex m;
    static std::map<int, const w4_gemv::ArchBands*> known;
    std::lock_guard<std::mutex> lock(m);
    auto it = known.find(dev);
    if (it == known.end()) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) return nullptr;
        it = known.emplace(dev, w4_gemv::bands_for(p.gcnArchName)).first;
    }
    return it->second;
}

/* The Gemv kernel over an admitted geometry: one block a (routed row, 64 outputs). */
template <bool TOKEN>
inline void launch_gemv_form(const RadArgs* a, const Geometry& g, hipStream_t stream) {
    const RadTensor* t = a->t;
    const uint32_t part_pitch = g.parts == kGuParts ? (uint32_t)g.Nmax / kGuParts : 0u;
    static_assert(kKDiv == r3_moe_gpu::kRowsGemvGroup);
    const auto kernel = r3_moe_gpu::select_rows_gemv<TOKEN>(g.N, g.N_odd, g.K, g.K_odd);
    hipLaunchKernelGGL(kernel,
                       dim3((uint32_t)g.y_rows, ((uint32_t)g.Nmax + r3_moe_gpu::kRowsGemvTile - 1) / r3_moe_gpu::kRowsGemvTile),
                       dim3(r3_moe_gpu::kRowsGemvThreads),
                       (uint32_t)gemv_lds_bytes(g.Kmax), stream,
                       static_cast<const uint8_t*>(t[0].data), static_cast<const float*>(t[1].data),
                       static_cast<const int32_t*>(t[4].data), static_cast<const int32_t*>(t[5].data), (uint32_t)g.top_k,
                       static_cast<void* const*>(t[2].data), static_cast<void* const*>(t[3].data),
                       static_cast<void* const*>(t[6].data), static_cast<void* const*>(t[7].data),
                       (uint32_t)g.N, (uint32_t)g.N_odd, (uint32_t)g.K, (uint32_t)g.K_odd,
                       (uint32_t)g.a_pitch, (uint32_t)g.y_pitch, static_cast<uint16_t*>(t[8].data), part_pitch,
                       (uint32_t)g.n_expert);
}

/* The op's zero fill after a row kernel. */
inline int finish_zero_fill(const RadArgs* a, const Geometry& g, hipStream_t s) {
    /* The Gemv kernel zeroed its own unrouted rows; only a narrower class leaves columns for a pass of their own. */
    /* The row forms with one output width zero the unrouted rows in their own blocks (r2_w4_rows.hip). */
    if (g.N == g.N_odd) return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
    hipLaunchKernelGGL(r3_moe_gpu::r2_w4_zero_fill, dim3(((uint32_t)g.y_rows + r3_moe_gpu::kZeroRows - 1) / r3_moe_gpu::kZeroRows), dim3(256), 0, s,
                       static_cast<const int32_t*>(a->t[5].data), (uint32_t)g.n_expert, (uint32_t)g.N, (uint32_t)g.N_odd,
                       (uint32_t)g.parts, (uint32_t)g.y_pitch, (uint32_t)g.y_rows, static_cast<uint16_t*>(a->t[8].data));
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

}  // namespace r2_w4

#pragma once
#include "moe_remote_shm.h"

namespace r3::moe_shm {
constexpr uint32_t kHidden = 2560, kTopK = 10, kExperts = 512;
constexpr uint32_t kMaxRoutes = kMaxRows * kTopK;
constexpr uint32_t kActivationBf16Bytes = kMaxRows * kHidden * sizeof(uint16_t);
constexpr uint32_t kActivationQBytes = kMaxRows * kHidden;
constexpr uint32_t kActivationScaleBytes = kMaxRows * (kHidden / kActGroup) * sizeof(float);
constexpr uint32_t route_slot_bytes() { return kMaxRoutes * sizeof(Route); }
constexpr uint32_t activation_slot_bytes() { return kActivationBf16Bytes + kActivationQBytes + kActivationScaleBytes; }
constexpr uint32_t result_slot_bytes() { return kMaxRows * kHidden * sizeof(uint16_t); }
}  // namespace r3::moe_shm

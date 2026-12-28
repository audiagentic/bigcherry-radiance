#pragma once
#include "../serving/bc_engine_settings.h"

// Only the engine installs a manifest. A helper uses the snapshot defaults.
struct R3MoeSettings {
    uint32_t native, fp16, ahalf;
};

inline R3MoeSettings r3_moe_settings() {
    const auto s = bc_engine_settings_snapshot();
    return {s.moe_native, s.moe_fp16, s.moe_ahalf};
}

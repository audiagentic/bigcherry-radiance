// The worker links the engine core but never installs its managed manifest.
// Exercise the actual snapshot lookup with the worker's libraries and exported symbols.
#include "../serving/bc_engine_settings.h"
#include <cstdio>

int main() {
    BcEngineSettings raw{};
    const auto settings = bc_engine_settings_snapshot();
    if (bc_serving_engine_settings(&raw) != 0 || settings.manifest ||
        settings.moe_native != 1 || settings.moe_fp16 != 1 || settings.moe_ahalf != 1) {
        std::fputs("expected the unconfigured worker W4 defaults 1/1/1\n", stderr);
        return 1;
    }
    return 0;
}

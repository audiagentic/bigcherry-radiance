#pragma once

#include <algorithm>
#include <string>
#include <vector>

namespace bc::serving {

// Keep the inspected manifest and the configuration the engine actually runs in sync.
// Explicit providers stay in the user's order for topology validation in resolve().
inline std::vector<std::string> managed_kernels(int tp, std::vector<std::string> kernels) {
    if (tp >= 2 && std::find(kernels.begin(), kernels.end(), "libexchange_gfx11") == kernels.end() &&
        std::find(kernels.begin(), kernels.end(), "libexchange") == kernels.end())
        kernels.insert(kernels.begin(), {"libexchange_gfx11", "libexchange"});
    return kernels;
}

}  // namespace bc::serving

#pragma once

#include <cstddef>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace bc::serving::session::recorder_capture {

// Strictly validate the provider declarations and scalar values from the
// model-directed engine endpoint. The size budget is derived from the exact
// registered fields (the same width-based rule as the engine registry).
struct Prepared {
    nlohmann::json receipt;
    std::size_t maximum_bytes = 0;
};

Prepared prepare(std::string_view raw);
nlohmann::json unavailable(std::string_view reason);

} // namespace bc::serving::session::recorder_capture

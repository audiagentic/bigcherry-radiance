#pragma once
// YAML read at run time with the library Radiance uses (rapidyaml, from the pinned source's vendor directory): no
// engine run is needed to read a data file. An empty document is null. Plain scalars follow the YAML core schema (null, booleans, integers, floats);
// quoted scalars are strings; anchors and merge keys are refused so a file means what it shows.
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace bc::serving {

// Throws std::runtime_error naming `what` (a file name for the message) and the line on a parse error.
nlohmann::json parse_yaml(std::string_view text, const std::string& what);

} // namespace bc::serving

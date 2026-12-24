#pragma once
// The data files bc-serve reads at run time (card types, ...): YAML shipped with the release as <prefix>/data/NAME.yaml.
#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

namespace bc::serving {

// Where the files are: the directory given here (bc-serve passes the installed release's data/ directory); without one, the
// data/ directory of the build output the executable is in.
void set_data_dir(const std::filesystem::path& dir);

// This host's overrides: a NAME.yaml in this directory (bc-serve passes the work root) replaces the shipped file of the
// same name as a whole, for a host whose card types, calibration seeds or helper settings differ from the release's.
void set_host_data_dir(const std::filesystem::path& dir);

// The parsed file NAME (read once per process): the host's override when there is one, else the shipped file. Throws
// std::runtime_error naming the file when it is missing or invalid; says on stderr, once, when an override is used.
const nlohmann::json& data_file(const std::string& name);

// The path data_file(NAME) reads (for explain and provenance).
std::filesystem::path data_file_path(const std::string& name);

} // namespace bc::serving

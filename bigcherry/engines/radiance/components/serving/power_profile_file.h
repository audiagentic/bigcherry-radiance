#pragma once
// The work root's power-profiles.yaml (RSC22): the only source of power profiles. bc-serve reads it at run time and the
// engine's YAML parser converts it; nothing is compiled in but the two lines a new file starts with.
#include "v2/s10_resolver.h"

#include <filesystem>
#include <string>

#include <nlohmann/json.hpp>

#include "callback_boundary.h"

namespace bc::serving::session {

// The file's text. Without a path: what a new file would hold. A missing file, or one with no content but comments, is
// that text appended to what is there; with `may_write` it is written (atomically, and said on stderr).
std::string load_power_profiles(const std::filesystem::path& file, bool may_write);

// `converted` is the engine's JSON of `text`. A document without a `default` profile gets one extending `stock` (and
// `stock` when absent). With `may_write` the two lines are added under `profiles:` in the file, keeping every other
// byte, only if the engine then converts the result to exactly the old document plus them; otherwise the start warns,
// prints the lines, and `default` is a profile without settings.
nlohmann::json with_default_power_profile(
    const std::filesystem::path& file, bool may_write, const std::string& text, nlohmann::json converted,
    const callback::Guarded<nlohmann::json(const std::string& yaml)>& convert);

// "default -> efficient -> stock (apply); engine gfx1100: sclk_max_mhz=2700 ..." for the start log.
std::string describe_power_profile(const v2::S10PowerProfile& profile);

} // namespace bc::serving::session

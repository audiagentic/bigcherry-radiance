#pragma once
// `bc-serve init` (RSC24 gate B): choose the shipped config a host's detected cards can run for a model, and write an
// editable copy into the work root. Shipped configs name card types (x-bigcherry.ranks and helpers: arch and count), not
// this or any host's card numbers, so nothing host-specific is copied. No new planner: memory sizes stay derived at start.
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace bc::serving::config_init {

struct Candidate {
    std::string name;                 // the config's file stem
    std::filesystem::path path;
    nlohmann::json doc;               // the parsed YAML
    bool fits = false;
    std::string why_not;              // empty when it fits
    int cards = 0;                    // cards the config uses on this host when it fits
    long long max_model_len = 0;
    bool recommended = false;         // x-bigcherry.recommended
    std::string release_note;         // why its min-release was not checked (a build that is no release)
};

// Count of detected cards per architecture (from bc-serve --detect facts).
std::map<std::string, int> cards_by_arch(const nlohmann::json& facts);

// Every config in `dirs` whose name or model path contains `model` (empty: every config), with whether this host's cards
// fit it and why not. Sorted best first: fitting configs, most cards used, recommended, longest
// context, then name.
// With `unreadable`, a file that cannot be read is named there, with the reason, instead of ending the search.
std::vector<Candidate> candidates(const std::vector<std::filesystem::path>& dirs, const std::string& model,
                                  const std::map<std::string, int>& cards,
                                  std::vector<std::string>* unreadable = nullptr);

// A fitting config whose x-bigcherry.min-release this build (its radiance_home; empty: no installed release) is older than
// no longer fits, and moves behind those that do. A build that is no release cannot be checked: the candidate says so.
void check_releases(std::vector<Candidate>& found, const std::filesystem::path& radiance_home);

// <work root>/configs/<name>.yaml. Refuses a name that is not a plain file name, and a path that is already taken.
std::filesystem::path output_path(const std::filesystem::path& work_root, const std::string& name);

// The text written for the chosen candidate: a header naming the template and the detected cards, then the template's
// YAML unchanged.
std::string written_text(const Candidate& chosen, const std::map<std::string, int>& cards);

} // namespace bc::serving::config_init

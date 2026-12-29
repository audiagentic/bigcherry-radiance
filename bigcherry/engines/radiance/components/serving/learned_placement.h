/* Expert placement learned from real traffic (x-bigcherry.handoff.learned-placement, off by default). A serving session's
 * route histogram (per-expert route counts, nothing else) is folded into a store beside the named plans; the next start
 * ranks the helpers' experts by it instead of by the config's heat file, which only orders what has never been seen.
 * The helpers hold as much under a learned ranking as under the heat file, so the stored measurement still applies. */
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace bc::serving::learned {

/* <work_root>/learned-placement/<digest of the model's key>.counts. The key is the model file's name and its expert
 * shape, nothing about a build or a conversion, so a new engine or a reconversion of the same experts keeps the history.
 * model_key throws when the file is not a readable container. */
std::string model_key(const std::filesystem::path& container);
std::filesystem::path store_path(const std::filesystem::path& work_root, const std::string& key);

/* Adds the histogram <prefix>.rank* (the largest count over the ranks per expert: ranks hold the same experts or disjoint
 * ones) to the store and renames the files to *.learned, so no run counts twice. The store keeps at most as many routes
 * as the largest single run folded into it: older traffic decays as new arrives, and a short run moves it little.
 * Returns the routes added; 0 when there is no histogram or it does not fit the store. Throws on an I/O failure. */
uint64_t fold(const std::filesystem::path& store, const std::filesystem::path& histogram_prefix);

/* Writes <store>.hot-first from the store: experts seen are ranked by their counts, the others after them in the seed's
 * order (`seed_form` hot-first or counts). A layer the engine keeps wholly local (an expert with no unit in `container`)
 * keeps the seed's places: the planner spends picks there that the helper drops, so moving them would change how much
 * VRAM the helpers hold, which the stored measurement fixes. Returns it, or an empty path when there is nothing learned
 * that fits the seed. Throws on an I/O failure or an unreadable container. */
std::filesystem::path rank_file(const std::filesystem::path& store, const std::filesystem::path& seed,
                                const std::string& seed_form, const std::filesystem::path& container);

}  // namespace bc::serving::learned

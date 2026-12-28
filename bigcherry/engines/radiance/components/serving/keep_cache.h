#pragma once
/* RSC38: the RAM cache of a conversation kept over an engine swap, as one file a config in a folder the front passes
 * (`serve --keep-cache-dir DIR`; the engine reads and writes it with --prefix-cache-save). The session owner decides,
 * because it knows what the next start needs and what the host has free. Nothing here reads host memory or the disk's
 * free space itself: the caller gives both. */
#include "callback_boundary.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace bc::serving::keep {

struct Kept {
    std::filesystem::path path;
    uint64_t bytes = 0;
    std::filesystem::file_time_type written;
};

/* Creates the folder (0700), removes leftover .tmp files and returns the kept files (*.kv, mode 0600), oldest first and
 * `own` last. Throws std::runtime_error for a folder that is a link, not a folder, another user's or writable by others,
 * or one holding something else under `own`'s name; a symbolic or hard link and another user's file are left out
 * and left alone. */
std::vector<Kept> open_folder(const std::filesystem::path& dir, const std::filesystem::path& own);

uint64_t total(const std::vector<Kept>& kept);

/* Drops files from the front of `kept` until free() holds `demand` bytes or none is left. `drop` removes one file; it is
 * the only way a file leaves (the disk option turns it into a move). */
void make_room(std::vector<Kept>& kept, uint64_t demand, const callback::Guarded<uint64_t()>& free,
               const callback::Guarded<void(const Kept&)>& drop);

/* Whether the serving engine may save `bytes` (its RAM cache and snapshots) into its own file: "" or the reason why
 * not. `own` is the size of that file now (0 without one), `free` the host memory free now, `demand` what the start
 * needs, `folder_free` the free space of the folder's file system. The file and the cache it is loaded into exist
 * together, so `own` does not count towards the demand. */
std::string refuse_save(uint64_t bytes, uint64_t own, uint64_t free, uint64_t demand, uint64_t folder_free);

}  // namespace bc::serving::keep

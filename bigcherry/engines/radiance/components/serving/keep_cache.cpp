#include "keep_cache.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace bc::serving::keep {
namespace fs = std::filesystem;

std::vector<Kept> open_folder(const fs::path& dir, const fs::path& own) {
    const auto refuse = [&](const std::string& why) -> std::vector<Kept> {
        throw std::runtime_error("keep-cache folder " + dir.string() + ": " + why);
    };
    if (::mkdir(dir.c_str(), 0700) != 0 && errno != EEXIST) return refuse(std::strerror(errno));
    struct stat st{};
    if (::lstat(dir.c_str(), &st) != 0) return refuse(std::strerror(errno));
    if (!S_ISDIR(st.st_mode)) return refuse("it is a link or not a folder");
    if (st.st_uid != ::geteuid()) return refuse("it belongs to another user");
    if ((st.st_mode & 0777) != 0700) return refuse("its mode is not 0700");

    std::vector<Kept> kept;
    for (const auto& entry : fs::directory_iterator(dir)) {
        const fs::path& path = entry.path();
        struct stat file{};
        // A hard link would take the chmod and the drop to a file outside the folder.
        const bool ours = ::lstat(path.c_str(), &file) == 0 && S_ISREG(file.st_mode) && file.st_uid == ::geteuid() &&
                          file.st_nlink == 1;
        // The engine is handed `own` by name: anything else under that name ends the keeping.
        if (!ours && path.filename() == own.filename()) return refuse(own.filename().string() + " is not our file");
        if (!ours) continue;
        if (path.extension() == ".tmp") {
            ::unlink(path.c_str());
        } else if (path.extension() == ".kv") {
            ::chmod(path.c_str(), 0600);
            kept.push_back({path, static_cast<uint64_t>(file.st_size), entry.last_write_time()});
        }
    }
    std::sort(kept.begin(), kept.end(), [&](const Kept& a, const Kept& b) {
        const bool a_own = a.path.filename() == own.filename(), b_own = b.path.filename() == own.filename();
        if (a_own != b_own) return b_own;
        return a.written != b.written ? a.written < b.written : a.path < b.path;
    });
    return kept;
}

uint64_t total(const std::vector<Kept>& kept) {
    uint64_t sum = 0;
    for (const auto& k : kept) sum += k.bytes;
    return sum;
}

void make_room(std::vector<Kept>& kept, uint64_t demand, const callback::Guarded<uint64_t()>& free,
               const callback::Guarded<void(const Kept&)>& drop) {
    while (!kept.empty() && free.require("keep_cache.free") < demand) {
        drop.require("keep_cache.drop", kept.front());
        kept.erase(kept.begin());
    }
}

std::string refuse_save(uint64_t bytes, uint64_t own, uint64_t free, uint64_t demand, uint64_t folder_free) {
    // By subtraction: a sum of two free-space figures may not fit 64 bits.
    const uint64_t grow = bytes > own ? bytes - own : 0;
    if (folder_free < grow)
        return "the folder cannot grow by " + std::to_string(grow) + " bytes";
    if (free < demand || free - demand < grow)
        return "host memory beside this start does not hold " + std::to_string(bytes) + " bytes";
    return {};
}

}  // namespace bc::serving::keep

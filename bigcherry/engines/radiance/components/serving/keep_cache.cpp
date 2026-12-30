#include "keep_cache.h"

#include <algorithm>
#include <fcntl.h>
#include <cerrno>
#include <cstring>
#include <cstdio>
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

uint64_t mailbox_reserve(const fs::path& folder, uint64_t current) {
    const auto path = folder / ".mailbox-bytes";
    const int fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK | O_CREAT, 0600);
    struct stat st{};
    uint64_t peak = 0;
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
        st.st_nlink != 1 || (st.st_mode & 0777) != 0600 ||
        (st.st_size && (st.st_size != sizeof peak || pread(fd, &peak, sizeof peak, 0) != sizeof peak)) ||
        (current > peak && pwrite(fd, &current, sizeof current, 0) != sizeof current)) {
        if (fd >= 0) close(fd);
        std::fprintf(stderr, "keep-cache: cannot record helper mailbox size in %s, reserving 0 bytes\n",
                     folder.c_str());
        return 0;
    }
    close(fd);
    return peak > current ? peak - current : 0;
}

uint64_t total(const std::vector<Kept>& kept) {
    uint64_t sum = 0;
    for (const auto& k : kept) sum += k.bytes;
    return sum;
}

bool make_room(std::vector<Kept>& kept, uint64_t demand, const callback::Guarded<uint64_t()>& free,
               const callback::Guarded<void(const Kept&)>& drop) {
    while (!kept.empty() && free.require("keep_cache.free") < demand) {
        drop.require("keep_cache.drop", kept.front());
        kept.erase(kept.begin());
    }
    return free.require("keep_cache.free") >= demand;
}


}  // namespace bc::serving::keep

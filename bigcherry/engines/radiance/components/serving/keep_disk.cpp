#include "keep_disk.h"
#include "keep_cache.h"
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <sys/statvfs.h>
#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>

namespace bc::serving::keep {
// Call after admission and eviction. Sample room again before a disk-to-RAM copy.
Tier select(Space ram, Space disk, uint64_t available, uint64_t demand, uint64_t save) {
    if (!save || available < demand) return Tier::none;
    const uint64_t spare = available - demand;
    if (ram.enabled && refuse_save(save, ram.own, available, demand, ram.free).empty() &&
        disk.own <= std::min(spare, ram.free)) return Tier::ram;
    // The next save must fit once (a loaded file is gone by then). A file moved out of RAM keeps one file's worth free.
    // `save` is the cache's capacity, far above what a file usually holds.
    if (disk.enabled && ram.own <= disk.free / 2 && disk.fits(save)) return Tier::disk;
    return Tier::none;
}

struct stat check_dir(int fd) {
    struct stat st{};
    if (fstat(fd, &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid() ||
        (st.st_mode & 0777) != 0700) throw std::runtime_error("unsafe cache directory");
    return st;
}

void check_dirs(int ram, int disk) {
    struct stat a{}, b{};
    if (ram >= 0) a = check_dir(ram);
    if (disk >= 0) b = check_dir(disk);
    if (ram >= 0 && disk >= 0 && a.st_dev == b.st_dev && a.st_ino == b.st_ino)
        throw std::runtime_error("cache directories must be distinct");
}

void check_name(const std::string& name) {
    if (name.size() <= 3 || !name.ends_with(".kv") || name.find('/') != name.npos ||
        name.find('\0') != name.npos) throw std::runtime_error("invalid cache name");
}

bool regular(int fd, const std::string& name) {
    struct stat st{};
    if (fstatat(fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW)) {
        if (errno == ENOENT) return false;
        throw std::runtime_error("cannot inspect cache entry");
    }
    if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || st.st_nlink != 1 ||
        (st.st_mode & 07777) != 0600) throw std::runtime_error("unsafe cache entry");
    return true;
}

uint64_t available_bytes(int fd) {
    struct statvfs v{};
    if (fstatvfs(fd, &v) || !v.f_frsize) return 0;
    return v.f_bavail > UINT64_MAX / v.f_frsize ? UINT64_MAX : v.f_bavail * v.f_frsize;
}

// Under the owner's lock, with private directory descriptors opened without following links.
// A failed transfer leaves the source for the owner to drop and log.
int transfer(int from, int to, const std::string& name, Tier target) {
    check_dirs(from, to);
    check_name(name);
    const std::string tmp = name + ".tmp";
    if (!regular(from, name)) return ENOENT;
    if (regular(to, name) || regular(to, tmp)) return EEXIST;
    const int src = openat(from, name.c_str(), O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (src < 0) return errno;
    struct stat st{};
    if (fstat(src, &st)) {
        const int err = errno;
        close(src);
        return err;
    }
    const uint64_t size = st.st_size;
    if (target == Tier::disk && size > available_bytes(to) / 2) {
        close(src);
        return ENOSPC;
    }
    const int dst = openat(to, tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (dst < 0) {
        int error = errno;
        close(src);
        return error;
    }
    auto copy = [&]() -> int {
        char buf[65536];
        off_t copied = 0;
        for (;;) {
            ssize_t n = read(src, buf, sizeof buf);
            if (n < 0 && errno == EINTR) continue;
            if (n < 0) return errno;
            if (!n) break;
            for (ssize_t pos = 0; pos < n;) {
                ssize_t done = ::write(dst, buf + pos, n - pos);
                if (done < 0 && errno == EINTR) continue;
                if (done <= 0) return done ? errno : EIO;
                pos += done;
            }
            copied += n;
        }
        if (copied != st.st_size) return EIO;
        timespec times[] = {{0, UTIME_OMIT}, st.st_mtim};
        if (futimens(dst, times)) return errno;
        return 0;
    };
    int error = copy();
    if (close(dst) && !error) error = errno;
    close(src);
    // Recheck after allocation for block rounding and concurrent writers.
    // PrefixCache::load rejects partial files and bad checksums. No durability promise.
    if (!error && target == Tier::disk && available_bytes(to) < size) error = ENOSPC;
    if (!error && renameat2(to, tmp.c_str(), to, name.c_str(), RENAME_NOREPLACE)) error = errno;
    if (error) {
        if (unlinkat(to, tmp.c_str(), 0)) throw std::runtime_error("cannot clean cache temporary");
        return error;
    }
    if (unlinkat(from, name.c_str(), 0)) {
        error = errno;
        if (unlinkat(to, name.c_str(), 0)) throw std::runtime_error("cannot roll back cache transfer");
    }
    return error;
}

// The owner logs a nonzero errno as a dropped conversation. Missing directories use -1.
// Directory security and cleanup failures are fatal, since an old file could be reused.
int relocate(int ram, int disk, const std::string& name, Tier target) {
    check_name(name);
    check_dirs(ram, disk);
    const bool in_ram = ram >= 0 && regular(ram, name);
    const bool on_disk = disk >= 0 && regular(disk, name);
    if (!in_ram && !on_disk) return 0;
    const int destination = target == Tier::ram ? ram : target == Tier::disk ? disk : -1;
    const int source = in_ram ? ram : disk;
    int error = 0;
    if (in_ram && on_disk) {
        error = EEXIST;
    } else if (target != Tier::none) {
        if (destination < 0) throw std::runtime_error("missing cache destination");
        if (source == destination) return 0;
        struct stat st{};
        if (fstatat(source, name.c_str(), &st, AT_SYMLINK_NOFOLLOW))
            throw std::runtime_error("cannot size cache entry");
        const auto start = std::chrono::steady_clock::now();
        error = transfer(source, destination, name, target);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        const char* result = !error ? "moved" : error == ENOSPC && target == Tier::disk
            ? "insufficient disk room including one-file reserve" : std::strerror(error);
        std::fprintf(stderr, "kept cache %s %s bytes=%llu seconds=%.6f result=%s\n",
                     name.c_str(), in_ram ? "ram->disk" : "disk->ram",
                     static_cast<unsigned long long>(st.st_size), elapsed.count(), result);
        if (!error) return 0;
    }
    if ((in_ram && unlinkat(ram, name.c_str(), 0)) || (on_disk && unlinkat(disk, name.c_str(), 0)))
        throw std::runtime_error("cannot discard stale cache");
    return error;
}

namespace fs = std::filesystem;
namespace {
struct Folder {
    int fd = -1;
    explicit Folder(const fs::path& path) {
        if (path.empty()) return;
        fd = open(path.c_str(), O_DIRECTORY | O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open cache folder " + path.string());
    }
    Folder(const Folder&) = delete;
    Folder& operator=(const Folder&) = delete;
    ~Folder() { if (fd >= 0) close(fd); }

    Space space(const std::string& name) const {
        if (fd < 0) return {};
        struct stat st{};
        if (regular(fd, name) && fstatat(fd, name.c_str(), &st, AT_SYMLINK_NOFOLLOW))
            throw std::runtime_error("cannot size cache entry");
        return {true, available_bytes(fd), static_cast<uint64_t>(st.st_size)};
    }
};

void move_or_drop(int ram, int disk, const std::string& name, Tier tier) {
    if (const int err = relocate(ram, disk, name, tier))
        std::fprintf(stderr, "bc-serve: discarded kept cache %s: %s\n", name.c_str(), std::strerror(err));
}
}

void prepare(const fs::path& ram, const fs::path& disk, bool use_ram, bool use_disk) {
    // Validate both folders before removing stale entries. Never create an unused tier.
    if (use_disk) fs::create_directories(disk.parent_path());
    auto ensure = [](const fs::path& dir, bool enabled) -> fs::path {
        if (!enabled && !fs::exists(fs::symlink_status(dir))) return {};
        if (enabled && mkdir(dir.c_str(), 0700) && errno != EEXIST)
            throw std::runtime_error("cannot create cache folder " + dir.string());
        return dir;
    };
    Folder r(ensure(ram, false)), d(ensure(disk, use_disk));
    check_dirs(r.fd, d.fd);
    std::vector<Kept> files;
    if (r.fd >= 0) files = open_folder(ram, {});
    if (d.fd >= 0) {
        for (const auto& file : open_folder(disk, {})) {
            const auto name = file.path.filename().string();
            if (!use_disk || (r.fd >= 0 && regular(r.fd, name)))
                move_or_drop(r.fd, d.fd, name, Tier::none);
        }
    }
    if (!use_ram)
        for (const auto& file : files)
            move_or_drop(r.fd, d.fd, file.path.filename().string(), use_disk ? Tier::disk : Tier::none);
}

void spill(const fs::path& file, const fs::path& disk_dir) {
    Folder r(file.parent_path()), d(disk_dir);
    move_or_drop(r.fd, d.fd, file.filename().string(), Tier::disk);
}

fs::path place(const fs::path& ram, const fs::path& disk, uint64_t free, uint64_t demand, uint64_t bytes) {
    Folder r(ram.parent_path()), d(disk.parent_path());
    check_dirs(r.fd, d.fd);
    const auto name = (ram.empty() ? disk : ram).filename().string();
    if (r.fd >= 0 && d.fd >= 0 && regular(r.fd, name) && regular(d.fd, name))
        move_or_drop(r.fd, d.fd, name, Tier::none);
    const auto tier = select(r.space(name), d.space(name), free, demand, bytes);
    move_or_drop(r.fd, d.fd, name, tier);
    return tier == Tier::ram ? ram : tier == Tier::disk ? disk : fs::path{};
}
}  // namespace bc::serving::keep

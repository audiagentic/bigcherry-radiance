#pragma once

#include "keep_cache.h"

namespace bc::serving::keep {
enum class Tier { none, ram, disk };
struct Space {
    bool enabled;
    uint64_t free, own;
    bool fits(uint64_t save) const {
        return enabled && (save <= free || save - free <= own);
    }
};


Tier select(Space ram, Space disk, uint64_t available, uint64_t demand, uint64_t save);
int transfer(int from, int to, const std::string& name, Tier target);
int relocate(int ram, int disk, const std::string& name, Tier target);

// Empty paths disable a tier. The front calls prepare under its lock before launching any owner.
void prepare(const std::filesystem::path& ram, const std::filesystem::path& disk, bool use_ram, bool use_disk);
void spill(const std::filesystem::path& file, const std::filesystem::path& disk_dir);
std::filesystem::path place(const std::filesystem::path& ram, const std::filesystem::path& disk,
                            uint64_t free, uint64_t demand, uint64_t bytes);
}  // namespace bc::serving::keep

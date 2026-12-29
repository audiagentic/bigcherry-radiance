#pragma once

#include "keep_cache.h"

namespace bc::serving::keep {
enum class Tier { none, ram, disk };
int transfer(int from, int to, const std::string& name, Tier target);
int relocate(int ram, int disk, const std::string& name, Tier target);

// Empty paths disable a tier. The front calls prepare under its lock before launching any owner.
void prepare(const std::filesystem::path& ram, const std::filesystem::path& disk, bool use_ram, bool use_disk);
void spill(const std::filesystem::path& file, const std::filesystem::path& disk_dir);
std::filesystem::path load_path(const std::filesystem::path& ram, const std::filesystem::path& disk);
}  // namespace bc::serving::keep

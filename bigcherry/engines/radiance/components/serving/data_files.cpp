#include "data_files.h"

#include "yaml_reader.h"

#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>

namespace bc::serving {
namespace {
std::mutex lock;
std::filesystem::path explicit_dir, host_dir;
std::map<std::string, nlohmann::json> cache;

std::filesystem::path find_dir() {
    if (!explicit_dir.empty())
        return explicit_dir;
    // A build output carries its own copies, so it reads nothing from the source tree it was made from (a cached build
    // is shared between worktrees): radiance_home/data beside radiance_home/bin, data/ beside a build-tree test.
    std::error_code error;
    const auto self = std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) {
        const auto here = self.parent_path();
        for (const auto& dir : {here.parent_path() / "data", here / "data"})
            if (std::filesystem::is_directory(dir, error))
                return dir;
    }
    throw std::runtime_error("data files: no data directory beside " + self.string());
}

std::filesystem::path path_of(const std::string& name) {
    if (!host_dir.empty()) {
        std::error_code error;
        const auto own = host_dir / name;
        if (std::filesystem::is_regular_file(own, error))
            return own;
    }
    return find_dir() / name;
}
} // namespace

void set_host_data_dir(const std::filesystem::path& dir) {
    std::lock_guard guard(lock);
    host_dir = dir;
    cache.clear();
}

std::filesystem::path data_file_path(const std::string& name) {
    std::lock_guard guard(lock);
    return path_of(name);
}

void set_data_dir(const std::filesystem::path& dir) {
    std::lock_guard guard(lock);
    explicit_dir = dir;
    cache.clear();
}

const nlohmann::json& data_file(const std::string& name) {
    std::lock_guard guard(lock);
    if (const auto found = cache.find(name); found != cache.end())
        return found->second;
    const auto path = path_of(name);
    if (!host_dir.empty() && path.parent_path() == host_dir)
        std::cerr << "bc-serve: " << name << " from this host's " << path.string() << " (replaces the release's)\n";
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("data files: cannot read " + path.string());
    std::ostringstream text;
    text << in.rdbuf();
    return cache.emplace(name, parse_yaml(text.str(), path.string())).first->second;
}

} // namespace bc::serving

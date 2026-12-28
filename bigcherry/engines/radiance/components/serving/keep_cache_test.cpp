#include "keep_cache.h"

#include <cassert>
#include <cstdint>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

using namespace bc::serving::keep;
namespace fs = std::filesystem;

int main() {
    const fs::path root = fs::temp_directory_path() / ("bc-keep-" + std::to_string(::getpid()));
    fs::remove_all(root);
    fs::create_directories(root);
    const fs::path dir = root / "kept";

    // A new folder is private and empty.
    assert(open_folder(dir, dir / "own.kv").empty());
    struct stat st{};
    assert(::stat(dir.c_str(), &st) == 0 && (st.st_mode & 0777) == 0700);

    const auto put = [&](const char* name, size_t bytes, int age_minutes) {
        const fs::path p = dir / name;
        std::ofstream(p) << std::string(bytes, 'x');
        fs::last_write_time(p, fs::file_time_type::clock::now() - std::chrono::minutes(age_minutes));
        return p;
    };
    put("own.kv", 8, 30);       // the oldest, and still the last to go
    put("older.kv", 5, 20);
    put("newer.kv", 3, 10);
    put("half.tmp", 4, 1);
    put("notes.txt", 1, 1);
    fs::create_symlink(root / "elsewhere", dir / "linked.kv");

    auto kept = open_folder(dir, dir / "own.kv");
    assert(kept.size() == 3 && total(kept) == 16);
    assert(kept[0].path.filename() == "older.kv" && kept[1].path.filename() == "newer.kv");
    assert(kept[2].path.filename() == "own.kv");
    assert(!fs::exists(dir / "half.tmp") && fs::exists(dir / "notes.txt") && fs::is_symlink(dir / "linked.kv"));

    // Files are kept memory: dropping one frees its size. It stops as soon as the start fits.
    uint64_t base = 10;
    std::vector<std::string> dropped;
    const auto run = [&](std::vector<Kept> files, uint64_t demand) {
        dropped.clear();
        uint64_t freed = 0;
        make_room(files, demand, [&] { return base + freed; }, [&](const Kept& k) {
            freed += k.bytes;
            dropped.push_back(k.path.filename().string());
        });
        return files.size();
    };
    assert(run(kept, 10) == 3 && dropped.empty());
    assert(run(kept, 15) == 2 && dropped == std::vector<std::string>{"older.kv"});
    assert(run(kept, 18) == 1 && dropped == (std::vector<std::string>{"older.kv", "newer.kv"}));
    assert(run(kept, 100) == 0 && dropped.back() == "own.kv");

    // Need 20, free 23, own file 8: loaded and saved. With less free the file cannot be both file and cache.
    assert(refuse_save(8, 8, 23, 20, 3).empty());
    assert(!refuse_save(8, 8, 19, 20, 3).empty());
    assert(!refuse_save(8, 0, 27, 20, 100).empty());   // 7 bytes beside the start do not hold 8
    assert(refuse_save(7, 0, 27, 20, 7).empty());
    assert(refuse_save(8, 0, 100, 20, 7).find("folder") != std::string::npos);

    assert(!refuse_save(8, 0, UINT64_MAX, 20, 100).size() && !refuse_save(8, 8, UINT64_MAX, 20, UINT64_MAX).size());

    // A hard link is left alone, mode included; anything else under the own name ends the keeping.
    std::ofstream(root / "outside") << "x";
    ::chmod((root / "outside").c_str(), 0644);
    fs::create_hard_link(root / "outside", dir / "twice.kv");
    assert(open_folder(dir, dir / "own.kv").size() == 3);
    assert(::stat((root / "outside").c_str(), &st) == 0 && (st.st_mode & 0777) == 0644);
    assert(fs::exists(dir / "twice.kv"));

    const auto refused = [&](const fs::path& folder) {
        try {
            open_folder(folder, folder / "own.kv");
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    fs::create_directory_symlink(dir, root / "link");
    assert(refused(root / "link"));
    assert(::chmod(dir.c_str(), 0722) == 0);
    put("stays.tmp", 1, 1);
    assert(refused(dir) && fs::exists(dir / "stays.tmp"));
    ::chmod(dir.c_str(), 0700);
    std::ofstream(root / "plain") << "x";
    assert(refused(root / "plain"));

    fs::remove(dir / "own.kv");
    fs::create_symlink(root / "outside", dir / "own.kv");
    assert(refused(dir));

    fs::remove_all(root);
    std::cout << "keep_cache_test: ok\n";
    return 0;
}

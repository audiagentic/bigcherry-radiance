#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <sys/statvfs.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>

// Only the fixture is linked with --wrap. The mover always uses the OS calls directly.
namespace fixture {
enum class Write { system, full, partial };
inline Write mode = Write::system;
inline int remaining = 0;
inline uint64_t room[2];
inline void capacity(uint64_t before, uint64_t after) {
    room[0] = after;
    room[1] = before;
    remaining = 2;
}
}
extern "C" ssize_t __real_write(int, const void*, size_t);
extern "C" ssize_t __wrap_write(int fd, const void* data, size_t n) {
    using namespace fixture;
    if (mode == Write::full) { errno = ENOSPC; return -1; }
    if (mode == Write::partial) n = std::min<size_t>(n, 53);
    return __real_write(fd, data, n);
}
extern "C" int __real_fstatvfs(int, struct statvfs*);
extern "C" int __wrap_fstatvfs(int fd, struct statvfs* stats) {
    using namespace fixture;
    if (!remaining) return __real_fstatvfs(fd, stats);
    *stats = {};
    stats->f_frsize = 1;
    stats->f_bavail = room[--remaining];
    return 0;
}

#include "keep_disk.h"
#include <cassert>
#include <filesystem>
#include <iostream>
#include <fstream>
namespace fs = std::filesystem;
using namespace bc::serving::keep;
template<class F> void refuse(F f) {
    try { f(); } catch (const std::runtime_error&) { return; }
    assert(false);
}
int main() {
    Space off{}, disk{true, 16, 0}, ram{true, 3, 8};
    assert(select(ram, disk, 23, 20, 8)==Tier::ram);
    assert(select(ram, disk, 19, 20, 8)==Tier::none);
    assert(select(off, disk, 20, 20, 8)==Tier::disk);
    assert(select({true, 7, 0}, disk, 40, 20, 8)==Tier::disk);
    assert(select({true, 7, 0}, off, 40, 20, 8)==Tier::none);
    assert(select(ram, disk, 20, 20, 9)==Tier::disk);    // no host room to grow in RAM; fits the disk once
    assert(select({true, 8, 0}, {true, 8, 8}, 28, 20, 8)==Tier::ram);
    assert(select({true, 8, 0}, {true, 8, 8}, 27, 20, 8)==Tier::disk);
    assert(select({true, 8, 0}, {true, 8, 9}, 40, 20, 8)==Tier::disk);
    assert(select({true, UINT64_MAX-1, 2}, off, UINT64_MAX, 1, UINT64_MAX)==Tier::ram);
    assert(select({true, 0, 10}, {true, 8, 0}, 30, 20, 0)==Tier::none);

    assert(select(off,{true,8,0},20,20,8)==Tier::disk);     // fits once
    assert(select(off,{true,7,0},20,20,8)==Tier::none);
    assert(select(off,{true,7,1},20,20,8)==Tier::disk);     // the loaded file is gone before the next save
    assert(select(off,{true,UINT64_MAX,0},20,20,UINT64_MAX)==Tier::disk);
    assert(select(off,{true,UINT64_MAX,UINT64_MAX},20,20,UINT64_MAX)==Tier::disk);
    umask(0077);
    char path[] = "./test.XXXXXX";
    assert(mkdtemp(path));
    fs::path root(path), a=root/"a", b=root/"b";
    fs::create_directory(a);
    fs::create_directory(b);
    int l=open(a.c_str(), O_RDONLY|O_DIRECTORY|O_NOFOLLOW);
    int r=open(b.c_str(), O_RDONLY|O_DIRECTORY|O_NOFOLLOW);
    assert(l>=0 && r>=0);
    std::string data(170003, 'c');
    data[300]='\0';
    std::ofstream(a/"abc.kv",std::ios::binary)<<data;
    const auto stamp = fs::last_write_time(a/"abc.kv");
    fixture::mode = fixture::Write::partial;
    assert(!transfer(l,r,"abc.kv",Tier::disk));
    fixture::mode = fixture::Write::system;
    assert(fs::is_empty(a) && fs::last_write_time(b/"abc.kv")==stamp);
    assert(!transfer(r,l,"abc.kv",Tier::ram));
    auto unchanged = [&] {
        std::ifstream in(a/"abc.kv",std::ios::binary);
        std::string bytes(std::istreambuf_iterator<char>{in},{});
        assert(bytes==data && fs::is_empty(b) && fs::is_regular_file(a/"abc.kv"));
    };
    unchanged();
    refuse([&]{relocate(l,l,"abc.kv",Tier::none);});
    unchanged();
    fixture::mode = fixture::Write::full;
    assert(transfer(l,r,"abc.kv",Tier::disk)==ENOSPC);
    fixture::mode = fixture::Write::system;
    unchanged();
    fixture::capacity(340005,0);
    assert(transfer(l,r,"abc.kv",Tier::disk)==ENOSPC);
    unchanged();
    fixture::capacity(340006,170002);
    assert(transfer(l,r,"abc.kv",Tier::disk)==ENOSPC);
    unchanged();
    fixture::capacity(340006,170003);
    assert(!relocate(l,r,"abc.kv",Tier::disk));
    assert(!relocate(l,r,"abc.kv",Tier::ram));
    unchanged();
    refuse([&]{transfer(l,r,"../abc.kv",Tier::disk);});
    fs::create_symlink("absent",b/"abc.kv.tmp");
    refuse([&]{transfer(l,r,"abc.kv",Tier::disk);});
    fs::remove(b/"abc.kv.tmp");
    fs::create_hard_link(a/"abc.kv",b/"hard");
    refuse([&]{transfer(l,r,"abc.kv",Tier::disk);});
    fs::remove(b/"hard");
    std::ofstream(b/"abc.kv")<<"old";
    assert(transfer(l,r,"abc.kv",Tier::disk)==EEXIST);
    assert(fs::file_size(b/"abc.kv")==3);
    fs::remove(b/"abc.kv");
    assert(!fchmod(r,0755));
    refuse([&]{transfer(l,r,"abc.kv",Tier::disk);});
    unchanged();
    assert(!fchmod(r,0700));
    fixture::mode = fixture::Write::full;
    assert(relocate(l,r,"abc.kv",Tier::disk)==ENOSPC);
    fixture::mode = fixture::Write::system;
    assert(fs::is_empty(a) && fs::is_empty(b));
    std::ofstream(a/"abc.kv")<<"current";
    std::ofstream(b/"abc.kv")<<"stale";
    assert(relocate(l,r,"abc.kv",Tier::ram)==EEXIST);
    assert(fs::is_empty(a) && fs::is_empty(b));
    std::ofstream(a/"abc.kv")<<data;
    assert(!relocate(l,r,"abc.kv",Tier::disk));
    assert(!relocate(l,r,"abc.kv",Tier::disk));
    assert(!relocate(l,r,"abc.kv",Tier::ram));
    unchanged();
    assert(!relocate(l,-1,"abc.kv",Tier::none));
    assert(fs::is_empty(a));
    const auto ram_file = a/"test.kv", disk_file = b/"test.kv";
    std::ofstream(ram_file) << "saved";
    spill(ram_file,b);
    assert(fs::is_empty(a) && fs::file_size(disk_file)==5);
    assert(place(ram_file,disk_file,13,10,5)==disk_file);
    assert(place(ram_file,disk_file,15,10,5)==ram_file);
    assert(fs::is_empty(b) && fs::file_size(ram_file)==5);
    prepare(a,b,false,true);
    assert(fs::is_empty(a) && fs::file_size(disk_file)==5);
    assert(place({},disk_file,10,10,5)==disk_file);
    std::ofstream(ram_file) << "ambiguous";
    prepare(a,b,true,true);
    assert(fs::is_empty(a) && fs::is_empty(b));
    std::ofstream(disk_file) << "old";
    prepare(a,b,true,false);
    assert(fs::is_empty(b));
    std::ofstream(ram_file) << "old";
    prepare(a,b,false,false);
    assert(fs::is_empty(a));
    prepare(root/"none",root/"unused",false,false);
    assert(!fs::exists(root/"none") && !fs::exists(root/"unused"));
    refuse([&]{prepare(a,a,true,true);});
    close(l);
    close(r);
    fs::remove_all(root);
    std::cout<<"PASS placement, transfer, rollback and unsafe inputs\n";
}

// Card-free tests for the measuring helpers' card-memory records (helper_memory.h).
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "helper_memory.h"
#include <cassert>

int main() {
    namespace hm = bc::serving::helper_memory;
    namespace fs = std::filesystem;
    const fs::path root = fs::current_path() / "bc-helper-memory-fixture";
    fs::remove_all(root);
    const fs::path file = root / "cache" / "helper-memory.json";
    const std::string name = hm::key("layout", 1, "gfx1030", "4");
    constexpr uint64_t mib = 1ull << 20;

    // Nothing recorded, an unreadable file and no file at all leave the derived budget alone.
    assert(!hm::recorded_room(file, name));
    assert(!hm::recorded_room({}, name));
    hm::store({}, name, mib);
    fs::create_directories(file.parent_path());
    std::ofstream(file) << "not json";
    assert(!hm::recorded_room(file, name));
    assert(hm::capped_mib(100, hm::recorded_room(file, name)) == 100);

    // A record only ever lowers a budget, and a later report replaces it in either direction.
    hm::store(file, name, 80 * mib + 5);
    hm::store(file, hm::key("layout", 0, "gfx1201", "4"), 500 * mib);
    assert(hm::capped_mib(100, hm::recorded_room(file, name)) == 80);
    assert(hm::capped_mib(60, hm::recorded_room(file, name)) == 60);
    hm::store(file, name, 200 * mib);
    assert(hm::capped_mib(100, hm::recorded_room(file, name)) == 100);

    // The room measured with one lane list is not used for another.
    assert(!hm::recorded_room(file, hm::key("layout", 1, "gfx1030", "4,32")));
    const uint32_t rows[] = {4, 32};
    assert(hm::lane_list(rows, 1) == "4" && hm::lane_list(rows, 2) == "4,32");

    const fs::path log = root / "helper.log";
    std::ofstream(log) << "starting\nr3_moe_worker: card memory: helper 1 has 123 bytes free for the expert arena\n"
                          "r3_moe_worker: card memory: helper 0 has 45 bytes free for the expert arena\nready\n";
    assert(hm::reported(log, 1) == 123u && hm::reported(log, 0) == 45u && !hm::reported(log, 2));   // one log for all in the engine
    std::ofstream(log, std::ios::trunc) << "starting\n";
    assert(!hm::reported(log, 0));
    fs::remove_all(root);
}

// Card-free tests for the native session owner's measuring-helper VRAM barrier.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "helper_vram.h"
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using namespace std::chrono_literals;
namespace hv = bc::serving::session::vram;
int main() {
    const fs::path root = fs::current_path() / "bc-helper-vram-fixture";
    fs::create_directories(root);
    const std::string bdf = "0000:03:00.0";
    const fs::path usage = root / "sys/bus/pci/devices" / bdf / "mem_info_vram_used";
    fs::create_directories(usage.parent_path());
    auto write = [&](uint64_t bytes) { std::ofstream(usage, std::ios::trunc) << bytes << "\n"; };
    const uint64_t mib = uint64_t{1024} * 1024;
    write(128 * mib);
    const auto baseline = hv::snapshot({bdf}, root, {});
    assert(baseline.at(bdf).baseline_bytes == 128 * mib);
    assert(baseline.at(bdf).tolerance_bytes == 0);
    hv::await_release(baseline, root, 10ms, {});
    write(256 * mib);
    int polls = 0;
    hv::Hardware later;
    later.wait = [&](std::chrono::milliseconds) {
        if (++polls == 2)
            write(128 * mib);
        return true;
    };
    hv::await_release(baseline, root, 100ms, later);
    assert(polls == 2);
    write(256 * mib);
    bool timed_out = false;
    try {
        hv::await_release(baseline, root, 2ms, {});
    } catch (const hv::Refused& e) {
        const std::string why = e.what();
        timed_out = why.find("BC_CFG_ADMISSION_REFUSED") != std::string::npos &&
                    why.find(bdf) != std::string::npos && why.find("268435456") != std::string::npos &&
                    why.find("134217728") != std::string::npos;
    }
    assert(timed_out);
    fs::remove(usage);
    bool unreadable_baseline = false;
    try {
        (void)hv::snapshot({bdf}, root, {});
    } catch (const hv::Refused& e) {
        unreadable_baseline = std::string(e.what()).find(bdf) != std::string::npos;
    }
    assert(unreadable_baseline);
    write(128 * mib);
    const auto prior = hv::snapshot({bdf}, root, {});
    fs::remove(usage);
    bool unreadable_after = false;
    try {
        hv::await_release(prior, root, 10ms, {});
    } catch (const hv::Refused& e) {
        unreadable_after = std::string(e.what()).find(bdf) != std::string::npos;
    }
    assert(unreadable_after);
    // At the deadline ownership decides: bytes the driver keeps with no process holding them release the card.
    {
        const fs::path node = root / "sys/class/kfd/kfd/topology/nodes/1";
        const fs::path proc = root / "sys/class/kfd/kfd/proc";
        fs::create_directories(node);
        fs::create_directories(proc);
        std::ofstream(node / "gpu_id") << "4242\n";
        std::ofstream(node / "properties")
            << "location_id " << ((std::stoul(bdf.substr(5, 2), nullptr, 16) << 8) |
                                  (std::stoul(bdf.substr(8, 2), nullptr, 16) << 3) | std::stoul(bdf.substr(11), nullptr, 16))
            << "\ndomain " << std::stoul(bdf.substr(0, 4), nullptr, 16) << "\n";
        const auto hold = [&](int pid, uint64_t bytes) {
            fs::create_directories(proc / std::to_string(pid));
            std::ofstream(proc / std::to_string(pid) / "vram_4242", std::ios::trunc) << bytes << "\n";
        };
        hold(11, 4 * mib); // another process, there before the start
        write(128 * mib);
        const auto owned = hv::snapshot({bdf}, root, {});
        assert(owned.at(bdf).held_bytes == 4 * mib);
        write(128 * mib + 32768);
        const auto kept = hv::await_release(owned, root, 20ms, {});
        assert(kept.size() == 1 && kept.at(bdf) == 32768);
        const auto refused = [&](const hv::Baseline& from, const std::string& expect) {
            try {
                (void)hv::await_release(from, root, 20ms, {});
            } catch (const hv::Refused& e) {
                return std::string(e.what()).find(expect) != std::string::npos;
            }
            return false;
        };
        hold(12, 32768); // a process holds them: still refused, naming it
        assert(refused(owned, "pid=12:32768"));
        fs::remove_all(proc / "12");
        uint64_t falling = 256 * mib;
        hv::Hardware draining; // a counter still falling at the deadline is not released
        draining.read_used = [&](const fs::path&) { return falling -= 4096; };
        try {
            (void)hv::await_release(owned, root, 20ms, draining);
            assert(false);
        } catch (const hv::Refused&) {
        }
        fs::remove_all(proc); // no accounting: the level alone decides
        assert(refused(owned, "ceiling="));
        fs::remove_all(root / "sys/class/kfd");
    }
    // Noise is observed, not a hand-picked MiB allowance.
    int samples = 0;
    hv::Hardware noisy;
    noisy.read_used = [&](const fs::path&) { return (128 + (samples++ % 2)) * mib; };
    const auto observed = hv::snapshot({bdf}, root, noisy);
    assert(observed.at(bdf).tolerance_bytes == mib);
    bool invalid_bdf = false;
    try {
        (void)hv::snapshot({"../proc"}, root, {});
    } catch (const hv::Refused&) {
        invalid_bdf = true;
    }
    assert(invalid_bdf);
    fs::remove_all(root);
}

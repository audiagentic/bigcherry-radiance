#include "helper_vram.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <thread>
#include <utility>
namespace bc::serving::session::vram {
namespace {
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
bool valid_bdf(const std::string& bdf) {
    if (bdf.size() != 12 || bdf[4] != ':' || bdf[7] != ':' || bdf[10] != '.' || bdf[11] < '0' || bdf[11] > '7')
        return false;
    for (size_t i : {0U, 1U, 2U, 3U, 5U, 6U, 8U, 9U}) {
        const char c = bdf[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')))
            return false;
    }
    return true;
}
fs::path used_path(const fs::path& root, const std::string& bdf) {
    if (!valid_bdf(bdf))
        throw Refused("BC_CFG_ADMISSION_REFUSED (RAD_E_NOMEM): invalid measuring helper PCI BDF " + bdf);
    return root / "sys/bus/pci/devices" / bdf / "mem_info_vram_used";
}
uint64_t read_used(const fs::path& path, const Hardware& hardware) {
    if (hardware.read_used)
        return hardware.read_used.require("helper_vram.hardware.read", path);
    std::ifstream in(path);
    std::string token, extra;
    if (!(in >> token) || (in >> extra))
        throw std::runtime_error("missing or malformed unsigned byte counter");
    uint64_t value = 0;
    const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value);
    if (parsed.ec != std::errc() || parsed.ptr != token.data() + token.size())
        throw std::runtime_error("invalid unsigned byte counter");
    return value;
}
uint64_t sample(const fs::path& root, const std::string& bdf, const Hardware& hardware,
                const std::string& who = "measuring helper") {
    const fs::path path = used_path(root, bdf);
    try {
        return read_used(path, hardware);
    } catch (const std::exception& e) {
        throw Refused("BC_CFG_ADMISSION_REFUSED (RAD_E_NOMEM): " + who + " " + bdf +
                      ": cannot read VRAM usage from " + path.string() + ": " + e.what());
    }
}
// KFD's id of the card at `bdf`, from its topology node.
std::optional<std::string> kfd_gpu_id(const fs::path& root, const std::string& bdf) {
    const auto hex = [&](size_t at, size_t len) { return std::stoull(bdf.substr(at, len), nullptr, 16); };
    const uint64_t domain = hex(0, 4), location = (hex(5, 2) << 8) | (hex(8, 2) << 3) | hex(11, 1);
    std::error_code ec;
    for (fs::directory_iterator it(root / "sys/class/kfd/kfd/topology/nodes", ec), end; !ec && it != end; it.increment(ec)) {
        std::ifstream props(it->path() / "properties");
        std::string key, id;
        uint64_t value = 0, at = 0, dom = 0;
        bool located = false;
        while (props >> key >> value) {
            if (key == "location_id") { at = value; located = true; }
            if (key == "domain") dom = value;
        }
        if (located && at == location && dom == domain && (std::ifstream(it->path() / "gpu_id") >> id) && id != "0")
            return id;
    }
    return std::nullopt;
}
struct Holders {
    uint64_t bytes = 0;
    std::string pids; // " pid=N:BYTES" for each process holding VRAM on the card
};
// What the KFD processes hold on the card. Empty when that cannot be established (no accounting tree, or an entry of
// a live process that does not read): unknown is never "nobody holds it".
std::optional<Holders> kfd_holders(const fs::path& root, const std::string& bdf) {
    const auto id = kfd_gpu_id(root, bdf);
    if (!id)
        return std::nullopt;
    Holders result;
    std::error_code ec;
    fs::directory_iterator it(root / "sys/class/kfd/kfd/proc", ec);
    for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
        const fs::path file = it->path() / ("vram_" + *id);
        std::ifstream in(file);
        uint64_t bytes = 0;
        if (!(in >> bytes)) {
            std::error_code gone;
            if (fs::exists(file, gone) || gone)
                return std::nullopt;
            continue; // the process exited, or it never opened this card
        }
        result.bytes += bytes;
        if (bytes)
            result.pids += " pid=" + it->path().filename().string() + ":" + std::to_string(bytes);
    }
    if (ec)
        return std::nullopt;
    return result;
}
} // namespace
Baseline snapshot(const std::vector<std::string>& bdfs, const fs::path& root, const Hardware& hardware) {
    Baseline result;
    for (const auto& bdf : bdfs) {
        // Three pre-start observations bound the actual idle counter noise for this BDF.
        uint64_t low = sample(root, bdf, hardware);
        uint64_t high = low;
        for (int i = 0; i < 2; ++i) {
            const auto used = sample(root, bdf, hardware);
            low = std::min(low, used);
            high = std::max(high, used);
        }
        const auto holders = kfd_holders(root, bdf);
        const std::optional<uint64_t> held = holders ? std::optional<uint64_t>(holders->bytes) : std::nullopt;
        if (!result.emplace(bdf, Observation{high, high - low, held}).second)
            throw Refused("BC_CFG_ADMISSION_REFUSED (RAD_E_NOMEM): duplicate helper PCI BDF " + bdf);
    }
    return result;
}
Unowned await_release(const Baseline& baseline, const fs::path& root, std::chrono::milliseconds stop_timeout,
                      const Hardware& hardware, const std::string& who) {
    const auto deadline = Clock::now() + stop_timeout;
    std::map<std::string, uint64_t> previous; // the counters of the poll before this one
    while (true) {
        std::ostringstream outstanding;
        std::map<std::string, uint64_t> counters;
        std::map<std::string, uint64_t> above; // by BDF, the bytes over the ceiling
        for (const auto& [bdf, observed] : baseline) {
            const auto used = sample(root, bdf, hardware, who);
            const uint64_t ceiling =
                observed.baseline_bytes > std::numeric_limits<uint64_t>::max() - observed.tolerance_bytes
                    ? std::numeric_limits<uint64_t>::max()
                    : observed.baseline_bytes + observed.tolerance_bytes;
            counters[bdf] = used;
            if (used > ceiling) {
                above[bdf] = used - ceiling;
                outstanding << " BDF " << bdf << " used=" << used << " baseline=" << observed.baseline_bytes
                            << " observed_noise=" << observed.tolerance_bytes << " ceiling=" << ceiling
                            << " bytes;";
            }
        }
        if (outstanding.str().empty())
            return {};
        const auto now = Clock::now();
        if (now >= deadline) {
            // The counter is the whole card's; the driver can keep bytes no process owns. Released when every card
            // still above its ceiling has stopped moving and its processes hold no more than before the start.
            bool unowned = true;
            std::string holding;
            for (const auto& [bdf, bytes] : above) {
                const auto holders = kfd_holders(root, bdf);
                const auto& held = baseline.at(bdf).held_bytes;
                const auto last = previous.find(bdf);
                if (!holders || !held || holders->bytes > *held || last == previous.end() || last->second != counters[bdf]) {
                    unowned = false;
                    if (holders)
                        holding += " BDF " + bdf + " held by:" + (holders->pids.empty() ? " no process" : holders->pids) + ";";
                }
            }
            if (unowned) {
                for (const auto& [bdf, bytes] : above)
                    std::cerr << who << " VRAM released: BDF " << bdf << " stays " << bytes
                              << " bytes above its ceiling, held by no process\n";
                return above;
            }
            throw Refused("BC_CFG_ADMISSION_REFUSED (RAD_E_NOMEM): " + who + " VRAM not "
                          "released after verified child exit (timeout " +
                          std::to_string(stop_timeout.count()) + " ms):" + outstanding.str() + holding);
        }
        previous = std::move(counters);
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        const auto delay = std::min(100ms, remaining);
        if (hardware.wait) {
            if (!hardware.wait.require("helper_vram.hardware.wait", delay))
                throw Refused("BC_CFG_ADMISSION_REFUSED (RAD_E_NOMEM): stop requested while "
                              "waiting for " + who + " VRAM:" +
                              outstanding.str());
        } else {
            std::this_thread::sleep_for(delay);
        }
    }
}
} // namespace bc::serving::session::vram

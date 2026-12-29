#include "learned_placement.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include <vector>

#include "experts.h"
#include "sha256.h"

namespace bc::serving::learned {
namespace fs = std::filesystem;
namespace {

struct Store {
    double largest_run = 0.0;
    std::vector<double> counts;
};
constexpr char kMagic[8] = {'B', 'C', 'L', 'P', 'L', 'C', '0', '1'};

std::vector<uint32_t> read_u32(const fs::path& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return {};
    const auto size = static_cast<std::streamoff>(in.tellg());
    if (size <= 0 || size % 4) return {};
    std::vector<uint32_t> out(static_cast<size_t>(size) / 4);
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(out.data()), size)) return {};
    return out;
}

Store read_store(const fs::path& path) {
    Store s;
    std::ifstream in(path, std::ios::binary);
    char magic[8];
    uint64_t n = 0;
    if (!in || !in.read(magic, 8) || std::memcmp(magic, kMagic, 8) != 0 || !in.read(reinterpret_cast<char*>(&n), 8) ||
        !in.read(reinterpret_cast<char*>(&s.largest_run), 8) || n == 0 || n > (1u << 24))
        return {};
    s.counts.resize(n);
    if (!in.read(reinterpret_cast<char*>(s.counts.data()), std::streamsize(n * sizeof(double)))) return {};
    return s;
}

void replace(const fs::path& path, const std::string& bytes) {
    fs::create_directories(path.parent_path());
    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(bytes.data(), std::streamsize(bytes.size()));
        out.flush();
        if (!out) throw std::runtime_error("learned placement: cannot write " + tmp.string());
    }
    fs::rename(tmp, path);
}

}  // namespace

std::string model_key(const fs::path& container) {
    bc::experts::Container c;
    if (!c.open(container.c_str())) throw std::runtime_error("learned placement: cannot read " + container.string());
    return container.stem().string() + "\n" + std::to_string(c.layers) + "x" + std::to_string(c.experts);
}

fs::path store_path(const fs::path& work_root, const std::string& key) {
    return work_root / "learned-placement" / (sha256_hex(key) + ".counts");
}

uint64_t fold(const fs::path& store, const fs::path& histogram_prefix) {
    if (histogram_prefix.empty()) return 0;
    std::vector<uint32_t> run;
    std::vector<fs::path> used;
    for (unsigned rank = 0;; ++rank) {
        const fs::path file = histogram_prefix.string() + ".rank" + std::to_string(rank);
        std::error_code error;
        if (!fs::is_regular_file(file, error)) break;
        const auto counts = read_u32(file);
        if (counts.empty() || (!run.empty() && counts.size() != run.size())) return 0;
        if (run.empty()) run.assign(counts.size(), 0);
        for (size_t i = 0; i < counts.size(); ++i) run[i] = std::max(run[i], counts[i]);
        used.push_back(file);
    }
    const uint64_t routes = std::accumulate(run.begin(), run.end(), uint64_t(0));
    if (routes) {
        Store s = read_store(store);
        if (s.counts.size() != run.size()) s = {0.0, std::vector<double>(run.size(), 0.0)};
        s.largest_run = std::max(s.largest_run, double(routes));
        for (size_t i = 0; i < run.size(); ++i) s.counts[i] += run[i];
        const double total = std::accumulate(s.counts.begin(), s.counts.end(), 0.0);
        if (total > s.largest_run)
            for (double& c : s.counts) c *= s.largest_run / total;
        const uint64_t n = s.counts.size();
        std::string bytes(kMagic, 8);
        bytes.append(reinterpret_cast<const char*>(&n), 8);
        bytes.append(reinterpret_cast<const char*>(&s.largest_run), 8);
        bytes.append(reinterpret_cast<const char*>(s.counts.data()), n * sizeof(double));
        replace(store, bytes);
    }
    for (const fs::path& file : used) fs::rename(file, file.string() + ".learned");
    return routes;
}

fs::path rank_file(const fs::path& store, const fs::path& seed, const std::string& seed_form,
                   const fs::path& container) {
    const Store s = read_store(store);
    const auto first = read_u32(seed);
    if (s.counts.empty() || first.size() != s.counts.size() || (seed_form != "hot-first" && seed_form != "counts"))
        return {};
    const size_t n = first.size();
    std::vector<uint32_t> order(n), position(n);
    std::iota(order.begin(), order.end(), 0u);
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return seed_form == "hot-first" ? first[a] < first[b] : first[a] > first[b];
    });
    for (size_t i = 0; i < n; ++i) position[order[i]] = uint32_t(i);
    /* The hot-first form is largest count minus count, which the planner reads back as counts for its cost model.
     * Scaled only if a count would not fit the key. */
    const double largest = *std::max_element(s.counts.begin(), s.counts.end());
    const double scale = largest > double(1u << 30) ? double(1u << 30) / largest : 1.0;
    const uint32_t top = uint32_t(std::llround(largest * scale));
    if (!top) return {};
    std::vector<uint32_t> key(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t count = uint32_t(std::llround(s.counts[i] * scale));
        key[i] = count ? top - count : top + position[i];
    }
    bc::experts::Container c;
    if (!c.open(container.c_str())) throw std::runtime_error("learned placement: cannot read " + container.string());
    /* What the planner ranks, outside the layers the engine keeps: only those places are reordered. */
    std::vector<uint8_t> movable(n, 0);
    for (uint32_t l = 0; l < c.layers; ++l) {
        uint32_t held = 0;
        for (uint32_t e = 0; e < c.experts; ++e) held += c.weight(l, e, 0) || c.weight(l, e, 1) ? 1u : 0u;
        if (held < c.experts) continue;
        for (uint32_t e = 0; e < c.experts; ++e) {
            const size_t at = size_t(l) * c.experts + e;
            if (at < n && c.weight(l, e, 0)) movable[at] = 1;
        }
    }
    std::vector<uint32_t> learned_order;
    for (size_t i = 0; i < n; ++i)
        if (movable[i]) learned_order.push_back(uint32_t(i));
    std::stable_sort(learned_order.begin(), learned_order.end(), [&](uint32_t a, uint32_t b) { return key[a] < key[b]; });
    std::vector<uint32_t> sorted_keys = key;
    std::sort(sorted_keys.begin(), sorted_keys.end());
    /* Each place in the final order takes the next key up, strictly, so equal counts cannot trade places. */
    uint32_t previous = 0;
    size_t next = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t expert = movable[order[i]] ? learned_order[next++] : order[i];
        previous = i ? std::max(sorted_keys[i], previous + 1) : sorted_keys[i];
        key[expert] = previous;
    }
    fs::path out = store;
    out.replace_extension(".hot-first");
    replace(out, std::string(reinterpret_cast<const char*>(key.data()), n * 4));
    return out;
}

}  // namespace bc::serving::learned

#pragma once
#include <algorithm>
#include <cstddef>
#include <functional>
#include <cstdint>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bc::kv_cache {

inline uint64_t save_room(uint64_t free, uint64_t reclaimed, uint64_t reserve) {
    const auto available = free + std::min(UINT64_MAX - free, reclaimed);
    return available - std::min(available, reserve);
}

// Rows arrive in saved_before order. Each chain ends at its first unavailable
// block. Costs include record metadata. The caller reserves the fixed header.
template<class Key>
struct SaveRow {
    std::vector<Key> chain;
    uint64_t metadata;
};

template<class Key>
struct SaveSelection {
    uint64_t remaining;
    std::vector<Key> entries, snapshots;
    std::vector<size_t> lengths;
};

template<class Key, class Hash = std::hash<Key>>
SaveSelection<Key> select_save(const std::vector<SaveRow<Key>>& rows,
                               const std::unordered_set<Key, Hash>& cuts,
                               uint64_t bytes, uint64_t entry_bytes,
                               uint64_t snapshot_bytes, size_t slots) {
    SaveSelection<Key> out{bytes, {}, {}, {}};
    std::unordered_set<Key, Hash> entries, snapshots;
    for (const auto& row : rows) {
        out.lengths.push_back(0);
        if (row.metadata > out.remaining) continue;
        uint64_t left = out.remaining - row.metadata;
        size_t added = 0;
        // A shared snapshot can cost less than an earlier unshared cut.
        // Scan forward once, recording the longest affordable complete prefix.
        for (size_t i = 0; i < row.chain.size(); ++i) {
            const auto& key = row.chain[i];
            if (left < sizeof(Key)) break;
            left -= sizeof(Key);
            if (!entries.count(key)) {
                if (left < entry_bytes || added == slots) break;
                ++added;
                left -= entry_bytes;
            }
            if (snapshot_bytes && !cuts.count(key)) continue;
            const uint64_t cost = snapshots.count(key) ? 0 : snapshot_bytes;
            if (cost > left) continue;
            out.lengths.back() = i+1;
            out.remaining = left - cost;
        }
        const size_t n = out.lengths.back();
        if (!n) continue;
        for (size_t i = 0; i < n; ++i) {
            if (entries.insert(row.chain[i]).second) {
                out.entries.push_back(row.chain[i]);
                --slots;
            }
        }
        if (snapshot_bytes && snapshots.insert(row.chain[n-1]).second)
            out.snapshots.push_back(row.chain[n-1]);
    }
    // Earlier cuts help branches only after each conversation had its turn.
    if (snapshot_bytes) {
        for (size_t r = 0; r < rows.size(); ++r) {
            for (size_t i = out.lengths[r]; i && out.remaining >= snapshot_bytes; --i) {
                const auto& key = rows[r].chain[i-1];
                if (cuts.count(key) && snapshots.insert(key).second) {
                    out.snapshots.push_back(key);
                    out.remaining -= snapshot_bytes;
                }
            }
        }
    }
    return out;
}
}

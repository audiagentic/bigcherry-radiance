#pragma once

#include "mem/prefix.h"
#include "save_selection.h"
#include <algorithm>
#include <limits>
#include <unordered_map>

namespace bc::kv_cache {

// Build a non-owning view for write_save. Keep the original pins alive until
// the writer returns. The caller supplies rows in save priority order.
inline bool bounded_view(const rad::PrefixCache::SaveSnapshot& source, uint64_t budget,
                         rad::PrefixCache::SaveSnapshot& view, size_t slots, bool include_device) {
    using Snapshot = rad::PrefixCache::SaveSnapshot;
    using Key = rad::BlockHash;
    using Hash = rad::BlockHashHash;
    if (&source == &view) return false;
    view = {};
    if (source.id.size() > UINT32_MAX || source.slot_bytes <= 0 ||
        source.ck_bytes < 0 || source.block_size <= 0 || source.block_size > INT32_MAX) return false;
    // Wire sizes in PrefixCache::write_save, excluding array elements.
    const uint64_t header = sizeof(uint32_t) + source.id.size() + 4*sizeof(uint64_t);
    if (budget < header) return false;
    const uint64_t entry = sizeof(Key) + 2*sizeof(uint64_t) + sizeof(uint8_t) +
                           sizeof(int32_t)*source.block_size + source.slot_bytes;
    const uint64_t snapshot = source.ck_bytes ? sizeof(Key)+3*sizeof(uint64_t)+source.ck_bytes : 0;
    std::unordered_map<Key, const Snapshot::Ent*, Hash> entries;
    std::unordered_set<Key, Hash> cuts;
    for (const auto& e : source.ents)
        if ((e.data || include_device) && e.tokens.size() == size_t(source.block_size)) entries.emplace(e.key,&e);
    for (const auto& c : source.cks)
        if (c.data && c.pos > 0) cuts.insert(c.prefix);
    std::vector<SaveRow<Key>> rows;
    for (const auto& row : source.rows) {
        rows.push_back({{}, 5*sizeof(uint64_t) + sizeof(uint32_t) + row.label.size()});
        if (row.label.size() > UINT32_MAX) continue;
        for (const auto& h : row.chain) {
            if (!entries.count(h)) break;
            rows.back().chain.push_back(h);
        }
    }
    auto plan = select_save(rows, cuts, budget - header, entry, snapshot, slots);
    if (plan.entries.empty()) return false;
    view.id = source.id;
    view.slot_bytes = source.slot_bytes;
    view.block_size = source.block_size;
    view.ck_bytes = source.ck_bytes;
    std::unordered_map<Key, size_t, Hash> index;
    for (const auto& h : plan.entries) {
        index.emplace(h,view.ents.size());
        view.ents.push_back(*entries.at(h));
        view.ents.back().n_children = 0;
    }
    // A child shared between several rows contributes just one edge.
    std::unordered_set<Key, Hash> linked;
    for (size_t i=0; i<rows.size(); ++i) {
        const size_t n = plan.lengths[i];
        if (!n) continue;
        auto& saved = view.rows.emplace_back(source.rows[i]);
        saved.chain.resize(n);
        if (n < source.rows[i].chain.size())
            saved.n_tokens = std::min(saved.n_tokens, int64_t(n)*source.block_size);
        for (size_t j=1; j<n; ++j) {
            if (!linked.insert(saved.chain[j]).second) continue;
            auto& count = view.ents[index.at(saved.chain[j-1])].n_children;
            if (count < UINT8_MAX) ++count;
        }
    }
    std::unordered_set<Key,Hash> wanted(plan.snapshots.begin(),plan.snapshots.end());
    for (const auto& c : source.cks)
        if (c.data && c.pos > 0 && wanted.erase(c.prefix)) view.cks.push_back(c);
    return true;
}

// The scheduler is held. As at shutdown, land outstanding copies first, then
// spend the available host slots on the most recent conversations.
template<class Flush>
void park_exclusive(rad::PrefixCache& cache, rad::HostArena* checkpoints, size_t slots,
                    bool& saving, Flush flush) {
    struct Reset {
        bool& flag;
        ~Reset() { flag = false; }
    } reset{saving};
    saving = true;
    while (flush()) {}
    rad::PrefixCache::SaveSnapshot source, view;
    if (cache.prepare_save("park", checkpoints, &source, nullptr, true) != RAD_OK ||
        !bounded_view(source, UINT64_MAX, view, slots, true) || view.ents.empty()) return;
    cache.begin_save_copies(view);
    while (flush()) {}
}
}

namespace rad { struct Config; }
namespace bc::kv_cache {
void copy_progress(const std::string& path, size_t count);
struct ShutdownResult {
    const std::string& progress;
    bool reported = false;
    ~ShutdownResult();
};
struct SaveFile {
    using Snapshot = rad::PrefixCache::SaveSnapshot;
    Snapshot view;
    std::string path;
    SaveFile(const rad::Config& config, const Snapshot& source, size_t slots, bool shutdown);
    void keep_landed() {
        Snapshot selected = std::move(view);
        bounded_view(selected, budget, view, selected.ents.size(), false);
        limit = "copy-failure";
    }
    int write(rad::PrefixCache::FileStats* stats);
    void report(int rc, int64_t bytes, uint64_t start, uint64_t copied) const;
private:
    std::string other, progress;
    const char* limit = "folder";
    uint64_t held = 0, budget = 0;
    bool reclaim = false, nothing_resumable = false;
};
}

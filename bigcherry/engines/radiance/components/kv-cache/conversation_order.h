#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <tuple>

namespace bc::kv_cache {

/* The tier owns the chains and calls this under its existing lock. Index one possible
 * cut per row, never one record per KV block. A cut is offered only when the entire
 * suffix is disposable (private, idle, no pending copy) and the retained prefix can
 * resume. For a snapshot model that means a live checkpoint or dropping the row.
 * Ineligible returned rows still participate in deciding which row to protect. */
class ConversationOrder {
public:
    // Sample both counters in publication order under the same lock. A return
    // requires reuse beyond the shared stem. Republish and migration do not count.
    struct Row {
        uint64_t id;
        uint64_t used_ns;
        uint64_t admitted_at_use;  // cumulative RAM admissions sampled at last use
        bool returned;
        bool operator==(const Row&) const = default;
    };
    struct Cut {
        uint64_t id;
        uint64_t keep_blocks;
    };

    /* Work in blocks. A snapshot model passes its sorted live boundaries,
     * including an empty span when none survived. A missing span means no
     * snapshot requirement. Never cut through a busy suffix. When the next
     * checkpoint is inside the shared stem, retire this row alone. The other
     * owners keep the stem and its checkpoints. */
    static std::optional<uint64_t> tail(uint64_t blocks, uint64_t shared, uint64_t pinned_through,
                                        std::optional<std::span<const uint64_t>> snapshots) {
        if (blocks <= shared || blocks <= pinned_through) return std::nullopt;
        uint64_t keep = blocks - 1;
        if (snapshots) {
            const auto end = std::lower_bound(snapshots->begin(), snapshots->end(), blocks);
            keep = end == snapshots->begin() ? 0 : *std::prev(end);
        }
        if (keep <= shared) keep = 0;
        if (keep < pinned_through) return std::nullopt;
        return keep;
    }

    // Replacing a tail or moving it between tiers is not a new use.
    void update(Row row, std::optional<uint64_t> keep_blocks) {
        const auto current = rows_.find(row.id);
        if (current != rows_.end()) {
            auto& r = current->second;
            if (r.row == row && r.keep_blocks.has_value() == keep_blocks.has_value()) {
                r.keep_blocks = keep_blocks;
                return;
            }
            erase(row.id);
        }
        rows_.emplace(row.id, Record{row, keep_blocks});
        if (row.returned) returned_.insert(row);
        if (keep_blocks) candidates(row).insert(row);
    }

    void erase(uint64_t id) {
        const auto it = rows_.find(id);
        if (it == rows_.end()) return;
        const auto& record = it->second;
        if (record.row.returned) returned_.erase(record.row);
        if (record.keep_blocks) candidates(record.row).erase(record.row);
        rows_.erase(it);
    }

    /* The caller offers the arriving conversation its start before its end.
     * Never evict that start to admit more of its own tail. If no cut is safe,
     * keep the protected row and shorten the arrival at its last usable boundary.
     * A window refill has no arriving row and can be deferred. */
    std::optional<Cut> victim(uint64_t admitted, uint64_t capacity,
                              std::optional<uint64_t> arriving = std::nullopt) const {
        const auto live = [&](const Row& r) {
            return r.returned && admitted >= r.admitted_at_use && admitted - r.admitted_at_use < capacity;
        };
        const auto oldest = [&](const Index& index) -> const Row* {
            for (const Row& r : index) {
                if (arriving == r.id) continue;
                if (live(r) && r.id == returned_.rbegin()->id) continue;
                return &r;
            }
            return nullptr;
        };
        const Row* pick = oldest(once_);
        const Row* other = oldest(reused_);
        // Admissions are monotone in last-use order. Lapsed rows form a prefix
        // of reused_, so only the two heads compete, even on a capacity turnover.
        if (other && (!pick || (!live(*other) && Earlier{}(*other, *pick)))) pick = other;
        if (!pick) return std::nullopt;
        return Cut{pick->id, *rows_.at(pick->id).keep_blocks};
    }

private:
    struct Earlier {
        bool operator()(const Row& a, const Row& b) const {
            return std::tie(a.used_ns, a.admitted_at_use, a.id) < std::tie(b.used_ns, b.admitted_at_use, b.id);
        }
    };
    using Index = std::set<Row, Earlier>;
    struct Record {
        Row row;
        std::optional<uint64_t> keep_blocks;
    };
    Index& candidates(const Row& row) { return row.returned ? reused_ : once_; }

    std::map<uint64_t, Record> rows_;
    Index once_, reused_, returned_;
};

}  // namespace bc::kv_cache

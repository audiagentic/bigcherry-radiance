#pragma once
// Helper-side service-time totals, kept for every sampled request whether or not the live placement policy is on.
//
// Inputs are the samples the lanes already take (HIP events around a sampled request, read after its lane has
// synced), so recording adds no device query, no synchronisation and no allocation: each lane thread is the only
// writer of its own slots, and the totals are read after the lanes have joined (Lanes::report). Small lanes serve a fixed row count per lane class and
// are sampled on one request in 64; their routed rows are not recorded (a small lane pre-queues several requests, so
// its row counts may already describe a later one), so only the mean service time is kept for each class.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace r3::service {

struct SmallTotals {
    uint64_t n = 0;
    double us = 0;
};

class Stats {
public:
    Stats(uint32_t lanes, uint32_t lanes_per_class, uint32_t small_classes)
        : per_class_(lanes_per_class), small_classes_(small_classes), small_(lanes) {}

    // One sampled small-lane request: elapsed us.
    void record_small(uint32_t lane, double us) {
        if (lane >= small_.size() || !std::isfinite(us) || us <= 0) return;
        ++small_[lane].n;
        small_[lane].us += us;
    }

    bool is_small(uint32_t lane) const { return per_class_ && lane / per_class_ < small_classes_; }

    SmallTotals small_class(uint32_t cls) const {
        SmallTotals t;
        for (uint32_t l = 0; l < small_.size(); ++l)
            if (per_class_ && l / per_class_ == cls) { t.n += small_[l].n; t.us += small_[l].us; }
        return t;
    }

    // One line for each small class that has samples. `class_rows[c]` is the row limit
    // of small class c. The line is stable text for a parser: key=value pairs.
    void report(std::FILE* out, const uint32_t* class_rows) const {
        for (uint32_t c = 0; c < small_classes_; ++c) {
            const SmallTotals t = small_class(c);
            if (t.n)
                std::fprintf(out, "r3_moe_worker: service small class=%u rows_le=%u samples=%llu mean_us=%.2f\n", c,
                             class_rows ? class_rows[c] : 0u, (unsigned long long)t.n, t.us / (double)t.n);
        }
    }

private:
    uint32_t per_class_, small_classes_;
    std::vector<SmallTotals> small_;
};

}  // namespace r3::service

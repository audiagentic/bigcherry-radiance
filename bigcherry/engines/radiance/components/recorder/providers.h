#pragma once

#include "recorder.h"
#include "mem/kvtier.h"
#include "sched/metrics.h"

#include <functional>

namespace bc::recorder {

// Runtime provides rank-0 tier stats and a published scheduler copy.
// Callback sources make each provider testable without GPU hardware.
class HostTierProvider final : public Provider {
public:
#ifdef BC_TIER_ATTRIBUTION
    HostTierProvider(std::function<rad::IdleTiers::Stats()> stats,
                     std::function<bool()> host_on,
                     std::function<int64_t()> store_full,
                     std::function<std::vector<uint64_t>()> restore_landed_bins);
#else
    HostTierProvider(std::function<rad::IdleTiers::Stats()> stats,
                     std::function<bool()> host_on);
#endif
    ProviderDecl declaration() const override;
    Outcome snapshot(SnapshotWriter& writer) override;
private:
    std::function<rad::IdleTiers::Stats()> stats_;
    std::function<bool()> host_on_;
#ifdef BC_TIER_ATTRIBUTION
    std::function<int64_t()> store_full_;
    std::function<std::vector<uint64_t>()> restore_landed_bins_;
#endif
};

class SchedulerStepsProvider final : public Provider {
public:
    explicit SchedulerStepsProvider(std::function<rad::SchedMetrics()> published);
    ProviderDecl declaration() const override;
    Outcome snapshot(SnapshotWriter& writer) override;
private:
    std::function<rad::SchedMetrics()> published_;
};

} // namespace bc::recorder

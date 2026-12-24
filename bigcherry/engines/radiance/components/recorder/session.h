#pragma once
#include "providers.h"
#include <memory>

namespace bc::recorder {
// One serving lifetime. Borrowed observations and providers outlive every server pull.
class Session final {
public:
    template<class Ranks, class Scheduler>
    Session(const std::string& model, Ranks& ranks, Scheduler& sched)
        : Session(model,
            [&ranks] { return ranks.empty() ? rad::IdleTiers::Stats{} : ranks[0]->tiers.stats(); },
            [&ranks] { return !ranks.empty() && ranks[0]->tiers.host_on(); },
            [&sched] { return sched.observed_metrics(); }
#ifdef BC_TIER_ATTRIBUTION
            , [&sched] { return sched.observed_metrics().prefix_ckpt_lru; },
            [&sched] { return sched.restore_landed_bins(); }
#endif
        ) {}
    Registry* registry() { return ready_ ? registry_.get() : nullptr; }
private:
    Session(const std::string& model,
            std::function<rad::IdleTiers::Stats()> stats,
            std::function<bool()> host_on,
            std::function<rad::SchedMetrics()> published
#ifdef BC_TIER_ATTRIBUTION
            , std::function<int64_t()> store_full,
            std::function<std::vector<uint64_t>()> restore_landed_bins
#endif
    );
    HostTierProvider tier_;
    SchedulerStepsProvider steps_;
    std::unique_ptr<Registry> registry_;
    bool ready_ = false;
};
} // namespace bc::recorder

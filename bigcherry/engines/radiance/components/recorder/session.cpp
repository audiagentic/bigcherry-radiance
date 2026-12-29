#include "session.h"
#include "rad_core.h"
#include <atomic>

namespace bc::recorder {
Session::Session(const std::string& model,
                 std::function<rad::IdleTiers::Stats()> stats,
                 std::function<bool()> host_on,
                 std::function<rad::SchedMetrics()> published
#ifdef BC_TIER_ATTRIBUTION
                 , std::function<int64_t()> store_full,
                 std::function<std::vector<uint64_t>()> restore_landed_bins
#endif
) : tier_(std::move(stats), std::move(host_on)
#ifdef BC_TIER_ATTRIBUTION
          , std::move(store_full), std::move(restore_landed_bins)
#endif
    ), steps_(std::move(published)) {
    static std::atomic<uint64_t> generation{0};
    const uint64_t instance = generation.fetch_add(1, std::memory_order_relaxed) + 1;
    if (!instance) return;
    std::string recorder_model = "m_";
    for (char ch : model) {
        const bool safe = (ch >= 'a' && ch <= 'z') ||
                          (ch >= 'A' && ch <= 'Z') ||
                          (ch >= '0' && ch <= '9') ||
                          ch == '_' || ch == '.' || ch == '-';
        recorder_model.push_back(safe ? ch : '_');
    }
    if (recorder_model.size() == 2) recorder_model += std::to_string(instance);
    registry_ = std::make_unique<Registry>(instance, instance, std::move(recorder_model));
    try {
        registry_->register_provider(tier_);
        registry_->register_provider(steps_);
        registry_->freeze();
    } catch (const std::exception& e) {
        RAD_ERR("recorder startup failed: %s", e.what());
        return;
    }
    RAD_INFO("recorder: worst-case snapshot size %zu bytes", registry_->worst_case_serialized_size());
    ready_ = true;
}
} // namespace bc::recorder

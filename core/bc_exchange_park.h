#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace rad {

// The rendezvous is shared, the scratch caches are per library. Keep this
// list local to one engine. Host mailboxes work across libraries. A direct
// peer link cannot resolve another library's scratch during restore, so
// propagate that failure unchanged.
class ExchangePark {
    using Park = long long (*)(long long);
    using Bytes = long long (*)(long long, int);
    using Restore = int (*)(long long);
    struct Provider {
        void* handle;
        Park park;
        Bytes bytes;
        Restore restore;
    };
    std::vector<Provider> providers_;

public:
    void add(void* handle, Park park, Bytes bytes, Restore restore) {
        for (const auto& p : providers_)
            if (p.handle == handle) return;
        providers_.push_back({handle, park, bytes, restore});
    }

    void bind(std::function<long long(long long)>& park,
              std::function<long long(long long, int)>& bytes,
              std::function<int(long long)>& restore) && {
        if (providers_.empty()) {
            park = nullptr;
            bytes = nullptr;
            restore = nullptr;
            return;
        }
        if (providers_.size() == 1) {
            park = providers_[0].park;
            bytes = providers_[0].bytes;
            restore = providers_[0].restore;
            return;
        }
        const auto providers = std::make_shared<const std::vector<Provider>>(std::move(providers_));
        park = [providers](long long group) {
            long long total = 0;
            for (const auto& p : *providers) total += p.park(group);
            return total;
        };
        bytes = [providers](long long group, int device) {
            long long total = 0;
            for (const auto& p : *providers) total += p.bytes(group, device);
            return total;
        };
        restore = [providers](long long group) {
            for (std::size_t i = 0; i < providers->size(); ++i) {
                const int rc = (*providers)[i].restore(group);
                if (rc != 0) {
                    // The failing provider rolls itself back. Restore the
                    // full parked byte count before the engine retries.
                    while (i) (*providers)[--i].park(group);
                    return rc;
                }
            }
            return 0;
        };
    }
};

}  // namespace rad

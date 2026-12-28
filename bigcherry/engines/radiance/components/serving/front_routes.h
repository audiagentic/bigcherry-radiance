#pragma once

#include "front_queue.h"

#include <map>
#include <optional>
#include <utility>

namespace bc::serving::front {

struct Route {
    std::string config;
    std::string model;
    int port;
};

struct Decision {
    int status;
    std::optional<Route> route;
    std::vector<std::string> names;
};

// Build once from the available configs. No fallback to a random layout when
// several configurations use the same engine model key.
class Routes {
    Access access_;
    std::map<std::string, Route> configs_;
    std::map<std::string, std::vector<std::string>> aliases_;
    std::map<std::string, std::string> defaults_;
public:
    Routes(Access access, const std::vector<Route>& routes, std::map<std::string, std::string> defaults)
        : access_(std::move(access)), defaults_(std::move(defaults)) {
        for (const auto& r : routes) {
            if (r.config.empty() || r.model.empty() || r.port < 1 || r.port > 65535 ||
                !configs_.emplace(r.config, r).second)
                throw std::invalid_argument("invalid or duplicate front configuration: " + r.config);
        }
        for (const auto& [name, r] : configs_) aliases_[r.model].push_back(name);
        for (const auto& [key, name] : defaults_) {
            if (!configs_.contains(name) || configs_.at(name).model != key ||
                (configs_.contains(key) && key != name))
                throw std::invalid_argument("invalid default for model " + key);
        }
    }

    int port(const std::string& config) const { return configs_.at(config).port; }

    // A missing model argument means GET /v1/models. Only a successful lookup
    // contains a route that may enter the swap queue or change a running child.
    Decision resolve(const std::vector<std::string>& credentials,
                     const std::optional<std::string>& model) const {
        if (!access_.allows(credentials)) return {401, {}, {}};
        if (!model) {
            Decision result{200, {}, {}};
            for (const auto& [name, _] : configs_) result.names.push_back(name);
            return result;
        }
        if (auto it = configs_.find(*model); it != configs_.end()) return {200, it->second, {}};
        auto alias = aliases_.find(*model);
        if (alias == aliases_.end()) return {404, {}, {}};
        if (auto it = defaults_.find(*model); it != defaults_.end())
            return {200, configs_.at(it->second), {}};
        if (alias->second.size() != 1) return {404, {}, alias->second};
        return {200, configs_.at(alias->second.front()), {}};
    }
};
} // namespace bc::serving::front

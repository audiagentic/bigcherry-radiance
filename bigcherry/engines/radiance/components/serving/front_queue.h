#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <deque>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace bc::serving::front {

// The listener calls this before dispatching any endpoint, including /v1/models.
// Pass all Authorization fields so a duplicate cannot override an earlier key.
class Access {
    std::string key_;
public:
    Access(bool loopback, std::string key) : key_(std::move(key)) {
        if (!loopback && key_.empty()) throw std::invalid_argument("a network listener requires an API key");
        if (key_.find_first_of(" \t\r\n") != std::string::npos)
            throw std::invalid_argument("invalid API key");
    }
    bool allows(const std::vector<std::string>& fields) const {
        if (key_.empty()) return true;
        if (fields.size() != 1) return false;
        std::string_view value(fields.front());
        if (!value.starts_with("Bearer ")) return false;
        value.remove_prefix(7);
        if (value.size() != key_.size()) return false;
        unsigned diff = 0;
        for (size_t i = 0; i < key_.size(); ++i) diff |= unsigned(value[i] ^ key_[i]);
        return diff == 0;
    }
};

using Clock = std::chrono::steady_clock;
using Time = Clock::time_point;
using Id = uint64_t;
enum class State { idle, loading, loaded, draining, stopping };
enum class Action { start, stop, relay, unavailable, cancel };
struct Event {
    Action action;
    Id id;
    std::string config;
    std::string reason;
};

// Serialize calls under the front's mutex. Execute the returned actions outside
// it. A stop is complete only when the managed owner has exited.
class Queue {
    struct Request { Id id; std::string config; Time deadline; };
    std::deque<Request> waiting_;
    std::set<Id> active_;
    std::string current_;
    State state_ = State::idle;
    Clock::duration idle_stop_;
    Time idle_since_{};
    bool closing_ = false;

    void reject(std::vector<Event>& out, Time now, const std::string& failure = {}) {
        std::erase_if(waiting_, [&](const Request& r) {
            const bool failed = !failure.empty() && r.config == current_;
            if (!closing_ && !failed && r.deadline > now) return false;
            out.push_back({Action::unavailable, r.id, r.config,
                           closing_ ? "front stopping" : failed ? failure : "swap wait expired"});
            return true;
        });
    }
public:
    explicit Queue(Clock::duration idle_stop = {}) : idle_stop_(idle_stop) {}
    State state() const { return state_; }
    const std::string& current() const { return current_; }
    Time deadline() const {
        Time next = Time::max();
        for (const auto& r : waiting_) next = std::min(next, r.deadline);
        if (state_ == State::loaded && active_.empty() && idle_stop_ > Clock::duration{})
            next = std::min(next, idle_since_ + idle_stop_);
        return next;
    }

    std::vector<Event> dispatch(Time now) {
        std::vector<Event> out;
        reject(out, now);
        if (state_ == State::idle && !waiting_.empty()) {
            current_ = waiting_.front().config;
            state_ = State::loading;
            out.push_back({Action::start, 0, current_, {}});
        }
        if (state_ == State::loaded || state_ == State::draining) {
            // Only admit the contiguous prefix. A later request for the
            // current model must never overtake a queued swap.
            while (!waiting_.empty() && waiting_.front().config == current_) {
                auto id = waiting_.front().id;
                waiting_.pop_front();
                active_.insert(id);
                out.push_back({Action::relay, id, current_, {}});
            }
            state_ = waiting_.empty() ? State::loaded : State::draining;
            const bool expired = idle_stop_ > Clock::duration{} && now - idle_since_ >= idle_stop_;
            if (active_.empty() && (state_ == State::draining || expired || closing_)) {
                state_ = State::stopping;
                out.push_back({Action::stop, 0, current_, {}});
            }
        } else if (state_ == State::loading && closing_) {
            state_ = State::stopping;
            out.push_back({Action::stop, 0, current_, {}});
        }
        return out;
    }

    std::vector<Event> request(Id id, std::string config, Time now, Time until) {
        waiting_.push_back({id, std::move(config), until});
        return dispatch(now);
    }
    std::vector<Event> ready(Time now) {
        if (state_ != State::loading) return {};
        state_ = State::loaded;
        idle_since_ = now;
        return dispatch(now);
    }
    std::vector<Event> done(Id id, Time now) {
        std::erase_if(waiting_, [id](const Request& r) { return r.id == id; });
        if (active_.erase(id) && active_.empty()) idle_since_ = now;
        return dispatch(now);
    }
    std::vector<Event> exited(Time now, std::string reason) {
        std::vector<Event> out;
        if (state_ != State::stopping || !reason.empty()) {
            if (reason.empty()) reason = "managed session exited unexpectedly";
            reject(out, now, reason);
            for (Id id : active_) out.push_back({Action::cancel, id, current_, reason});
        }
        active_.clear();
        current_.clear();
        state_ = State::idle;
        auto next = dispatch(now);
        out.insert(out.end(), next.begin(), next.end());
        return out;
    }
    std::vector<Event> shutdown(Time now) {
        closing_ = true;
        auto out = dispatch(now);
        for (Id id : active_) out.push_back({Action::cancel, id, current_, "front stopping"});
        return out;
    }
};

} // namespace bc::serving::front

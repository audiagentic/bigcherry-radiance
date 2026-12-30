#pragma once

#include "bc_prefill_governor.h"
#include "cache_rig.h"
#include "replay_trace.h"

#include <map>
#include <optional>

namespace bc::kv_cache::test {

struct ReplayOptions {
    std::string method;
    int64_t vram_entries = 0, host_entries = -1, snapshot_slots = -1, copy_limit = -1;
    bool check_each_release = false;
    std::optional<std::string> prefill_governor;
};

struct ReplayResult {
    int64_t resumed = 0, recorded = 0, prefilled = 0, waits = 0, delayed = 0;
    int64_t whole = 0, returns = 0, unfinished = 0;
    std::map<int64_t, int64_t> differences;
    std::map<int64_t, int64_t> first_step_differences;
    size_t missing_first_steps = 0;
    Result cache;
};

inline std::string trace_method(const TraceHeader& h) {
    const auto name = h.method.empty() || h.method == "default" ? kDefaultCacheMethod : std::string_view(h.method);
    if (name == "overlap" && h.window != "auto") return h.window;
    return std::string(name);
}

inline rad::PrefillGovernor replay_governor(const TraceHeader& header, const ReplayOptions& options) {
    rad::PrefillGovernor governor;
    const auto& spec = options.prefill_governor ? *options.prefill_governor : header.prefill_governor;
    std::string error;
    if (!rad::PrefillGovernor::parse(spec, &governor, &error))
        throw std::runtime_error("prefill governor: " + error);
    return governor;
}

class CacheReplay {
public:
    CacheReplay(const ReplayTrace& trace, const ReplayOptions& options)
        : trace_(trace), h_(trace.header), governor_(replay_governor(h_, options)),
          method_(options.method.empty() ? trace_method(h_) : options.method),
          gpu_(capacity(options.vram_entries ? options.vram_entries : h_.vram_entries, "VRAM entries")),
          host_(capacity(options.host_entries < 0 ? host_entries(h_) : options.host_entries, "host entries")),
          rig_(method_.c_str(), gpu_, host_, 0, 0, h_.step_tokens,
               options.copy_limit >= 0 ? options.copy_limit : (h_.copy_limit >= 0 ? h_.copy_limit : kMaxCopy),
               {}, 1, 1, false, 0, true, rig_capacity(h_, options)), ever_(trace.parents.size(), false), check_each_release_(options.check_each_release) {
        if (!rig_.ok() || std::abs(rig_.pool_blocks() - gpu_) > gpu_ / 100 ||
            std::abs(rig_.host_entries() - host_) > host_ / 100)
            throw std::runtime_error("replay cache did not configure the requested pool sizes within 1%");
        for (const auto& e : trace_.events) {
            if (e.kind == 'F') ends_.emplace(e.request, &e);
            if (e.kind == 'T') first_.try_emplace(e.request, e.step);
        }
    }

    ReplayResult run() {
        int64_t step = trace_.events.empty() ? 0 : trace_.events.front().step;
        for (const auto& e : trace_.events) {
            for (; step < e.step; ++step) advance(step);
            apply(e);
        }
        for (const auto& [id, request] : live_) {
            rig_.release((uint64_t)id);
            ++result_.unfinished;
        }
        if (!trace_.events.empty()) rig_.tick(false, 0);
        rig_.check();
        result_.cache = rig_.result();
        result_.waits = result_.cache.waits;
        result_.missing_first_steps = first_.size() - result_.first_step_differences.size();
        return std::move(result_);
    }

private:
    struct Live {
        std::vector<int32_t> prompt;
        std::vector<int32_t> tokens;
        int64_t tail;
        int64_t first_step = 0, finish_step;
        int64_t computed = 0, reused = 0, published = 0;
        int64_t recorded_limit = 0;
        std::vector<int64_t> snapshots;
        bool admitted = false, pending = false, first_token = false, delayed = false, preempted = false;
    };

    static int capacity(int64_t n, const char* name) {
        if (n < 0 || n > std::numeric_limits<int>::max()) throw std::runtime_error(std::string("invalid ") + name);
        return (int)n;
    }

    static int64_t host_entries(const TraceHeader& h) {
        if (h.host_mib > (std::numeric_limits<int64_t>::max() >> 20))
            throw std::runtime_error("host size overflows bytes");
        return (h.host_mib << 20) / h.entry_bytes;
    }

    static RigCapacity rig_capacity(const TraceHeader& h, const ReplayOptions& options) {
        if (h.block_tokens > std::numeric_limits<int>::max() || h.max_seqs > std::numeric_limits<int>::max())
            throw std::runtime_error("cache geometry exceeds engine limits");
        const auto quantum = std::max<int64_t>(1, h.quantum);
        const auto exact_grid = h.resume == "exact" ? h.step_tokens / quantum * quantum : 0;
        return {h.block_tokens, h.max_seqs, h.interval,
                options.snapshot_slots < 0 ? h.snapshot_slots : options.snapshot_slots,
                exact_grid, h.state != "paged", true, h.checkpoint_policy, h.entry_bytes, h.copy_beside};
    }

    void arrive(const TraceEvent& e) {
        auto finish = ends_.find(e.request);
        Live r{};
        r.prompt = trace_.prompt_tokens(e.tail, e.tokens, e.request);
        r.tail = e.tail;
        r.finish_step = finish == ends_.end() ? e.step : finish->second->step;
        if (finish == ends_.end()) {
            r.tokens = r.prompt;
        } else {
            r.tokens = trace_.prompt_tokens(finish->second->tail, finish->second->tokens, e.request);
            r.prompt.assign(r.tokens.begin(), r.tokens.begin() + e.tokens);
        }
        live_.emplace(e.request, std::move(r));
    }

    void note_delay(Live& r) {
        if (r.delayed) return;
        r.delayed = true;
        ++result_.delayed;
    }

    void admit(int64_t id, Live& r) {
        auto hit = rig_.admit((uint64_t)id, r.prompt);
        r.pending = !hit.has_value();
        if (r.pending) {
            note_delay(r);
            return;
        }
        r.admitted = true;
        r.preempted = false;
        r.computed = r.reused = r.published = hit->resumed;
        result_.resumed += hit->resumed;
        result_.differences[id] += hit->resumed;
    }

    void publish(int64_t id, Live& r) {
        const auto whole = r.computed - r.computed % h_.block_tokens;
        if (whole <= r.published) return;
        if (!rig_.publish((uint64_t)id, r.tokens, r.computed, r.published))
            throw std::runtime_error("cache refused a published prefix");
        r.published = whole;
    }

    void grow(int64_t id, Live& r, int64_t advance_by) {
        if (advance_by <= 0) return;
        if (!rig_.grow((uint64_t)id, r.computed + advance_by)) {
            note_delay(r);
            return;
        }
        const auto prefill = std::min(advance_by, std::max<int64_t>(0, (int64_t)r.prompt.size() - r.computed));
        if (prefill > 0) {
            result_.prefilled += prefill;
            if (h_.state != "paged" && h_.interval > 0 && r.reused < r.recorded_limit) {
                const auto end = std::min(r.computed + prefill, r.recorded_limit);
                for (auto pos = r.computed - r.computed % h_.interval + h_.interval; pos <= end; pos += h_.interval)
                    rig_.snapshot((uint64_t)id, r.tokens, pos);
            }
        }
        r.computed += advance_by;
        if (!r.snapshots.empty()) {
            std::erase_if(r.snapshots, [&](int64_t pos) {
                if (pos > r.computed) return false;
                if (pos > r.reused) rig_.snapshot((uint64_t)id, r.tokens, pos, (uint64_t)pos > r.prompt.size());
                return true;
            });
        }
        if (prefill > 0 && h_.early_publish) publish(id, r);
    }

    void note_first_step(int64_t id, Live& r, int64_t step) {
        r.first_token = true;
        r.first_step = step;
        const auto recorded = first_.find(id);
        if (recorded != first_.end()) result_.first_step_differences.try_emplace(id, step - recorded->second);
    }

    void advance(int64_t step) {
        int64_t left = h_.step_tokens;
        int64_t remaining = 0;
        bool decode_only = true;
        bool includes_decode = false;
        const auto place = [&](int64_t id, Live& r) {
            if (r.pending) admit(id, r);
            if (!r.admitted) return;
            const auto prompt = (int64_t)r.prompt.size();
            if (!r.first_token || r.computed < prompt) {
                decode_only = false;
                const auto previous = r.computed;
                grow(id, r, std::min(left, prompt - r.computed));
                left -= r.computed - previous;
                remaining += prompt - r.computed;
                if (!r.first_token && r.computed >= prompt) note_first_step(id, r, step + 1);
                return;
            }
            includes_decode = true;
            const auto reply = (int64_t)r.tokens.size() - prompt;
            const auto duration = std::max<int64_t>(1, r.finish_step - r.first_step);
            const auto elapsed = std::min(duration, step - r.first_step + 1);
            const auto target = prompt + (int64_t)((__int128)reply * elapsed / duration);
            grow(id, r, target - r.computed);
        };
        // L already fixes when the admission gate passed. Apply the engine's
        // order to work that is eligible now, using this method's actual hit.
        if (governor_.remaining && live_.size() > 1) {
            std::vector<std::pair<int64_t, int64_t>> order;
            order.reserve(live_.size());
            for (const auto& [id, r] : live_) {
                const auto left = std::max<int64_t>(0, (int64_t)r.prompt.size() - r.computed);
                order.emplace_back(governor_.key(left, left <= 1 || r.preempted), id);
            }
            std::sort(order.begin(), order.end());
            for (const auto& entry : order) place(entry.second, live_.at(entry.second));
        } else {
            for (auto& [id, r] : live_) place(id, r);
        }
        rig_.tick(decode_only, includes_decode ? 0 : remaining);
        if (!h_.early_publish) {
            for (auto& [id, r] : live_)
                if (r.admitted && r.first_token && r.first_step == step + 1) publish(id, r);
        }
    }

    void finish(int64_t id, Live& r, const TraceEvent& event) {
        if (r.admitted && r.first_token && r.first_step == event.step &&
            r.computed >= (int64_t)r.prompt.size())
            grow(id, r, event.tokens - r.computed);
        const bool stopped = event.status == (int64_t)ReqState::Cancelled || event.status == (int64_t)ReqState::Failed;
        if (!stopped && ((r.admitted && r.computed < event.tokens) || r.pending ||
                         (r.first_token && !r.admitted)))
            ++result_.unfinished;
        if (r.admitted) {
            publish(id, r);
            rig_.release((uint64_t)id);
        }
        int64_t history = r.tail;
        while (history && !ever_[(size_t)history]) history = trace_.parents[(size_t)history];
        if (history) {
            ++result_.returns;
            const auto history_tokens = trace_.depth[(size_t)history] * h_.block_tokens;
            if (r.reused >= history_tokens) ++result_.whole;
        }
        for (int64_t tail = event.tail; tail && !ever_[(size_t)tail]; tail = trace_.parents[(size_t)tail])
            ever_[(size_t)tail] = true;
    }

    void apply(const TraceEvent& event) {
        const auto id = event.request;
        if (event.kind == 'A') {
            arrive(event);
            return;
        }
        auto& r = live_.at(id);
        if (event.kind == 'L') {
            result_.recorded += event.resume;
            result_.differences[id] -= event.resume;
            r.recorded_limit = event.resume;
            r.snapshots.clear();
            if (r.admitted) publish(id, r);
            rig_.release((uint64_t)id);
            r.preempted = r.admitted || r.pending;
            r.admitted = false;
            admit(id, r);
        } else if (event.kind == 'S') {
            if (h_.state != "paged" && (r.admitted || r.pending) && event.tokens > r.reused) {
                if (r.admitted && event.tokens <= r.computed)
                    rig_.snapshot((uint64_t)id, r.tokens, event.tokens, (uint64_t)event.tokens > r.prompt.size());
                else
                    r.snapshots.push_back(event.tokens);
            }
        } else if (event.kind == 'F') {
            finish(id, r, event);
            live_.erase(id);
            if (check_each_release_) rig_.check();
        }
    }

    const ReplayTrace& trace_;
    const TraceHeader& h_;
    rad::PrefillGovernor governor_;
    std::string method_;
    int gpu_, host_;
    Carousel rig_;
    std::map<int64_t, Live> live_;
    std::unordered_map<int64_t, const TraceEvent*> ends_;
    std::unordered_map<int64_t, int64_t> first_;
    std::vector<bool> ever_;
    bool check_each_release_;
    ReplayResult result_;
};

}  // namespace bc::kv_cache::test

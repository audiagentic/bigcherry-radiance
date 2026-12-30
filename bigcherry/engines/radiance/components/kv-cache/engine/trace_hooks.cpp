/* trace_hooks.cpp -- the scheduler's side of the KV traffic recorder (RSC67, ../trace_record.h). The managed patch
 * calls these from the arrival, admission, snapshot, first-token and release points; each is behind `if (trace_)`,
 * the only cost with no --kv-trace. All run under the scheduler's lock except trace_open. */
#include "sched/scheduler.h"
#include "mem/kvtier.h"
#include "sched/mem_iface.h"
#include "rad_internal.h"
#include "cache_method.h"
#include "trace_record.h"

#include <algorithm>
#include <numeric>

namespace rad {

void Scheduler::trace_open(const IdleTiers& tiers, int64_t copy_limit, int64_t copy_beside,
                           const char* checkpoint_policy) {
    trace_.reset();
    if (cfg_.kv_trace.empty() || !cfg_.prefix_cache || !pc_) return;
    bc::kv_trace::Recorder::Options o;
    o.dir = cfg_.kv_trace;
    o.max_bytes = cfg_.kv_trace_max_mib << 20;
    /* The block the prefix cache chains: the least common multiple of its groups'. */
    int64_t block = 0, entries = 0, bytes = 0;
    for (int32_t g : pc_->cached_groups()) {
        const int64_t bs = kvgeom_.g[(size_t)g].block_size;
        if (bs > 0) block = block > 0 ? std::lcm(block, bs) : bs;
    }
    if (block <= 0) return;
    for (int32_t g : pc_->cached_groups()) {
        const int64_t total = kv_->total_blocks(g);
        const int64_t n = total * kvgeom_.g[(size_t)g].block_size / block;
        entries = entries > 0 ? std::min(entries, n) : n;
        bytes += kv_->pool_bytes(g);
    }
    o.block_tokens = (int32_t)block;
    /* Room for every sequence's ids twice over: an arrival and a release each. */
    o.queue_bytes = 2 * cfg_.max_seqs * std::max<int64_t>(ctx_limit_, cfg_.max_tok) * (int64_t)sizeof(int32_t);
    const auto kv = [](const char* k, int64_t v) { return std::string(k) + "=" + std::to_string((long long)v); };
    bc::kv_cache::Window window;
    window.parse(cfg_.overlap_size);
    const auto method = window.method(cfg_.kv_cache_method.empty() ? bc::kv_cache::kDefaultCacheMethod :
                                                                      std::string_view(cfg_.kv_cache_method));
    // The host slot holds all ranks' shards. The per-rank pool byte count
    // is a fallback only when there is no host tier.
    const auto entry_bytes = tiers.entry_bytes() > 0 ? tiers.entry_bytes() : (entries > 0 ? bytes / entries : 0);
    o.header = {
        kv("block_tokens", block) + " " + kv("entry_bytes", entry_bytes) + " " +
            kv("vram_entries", entries) + " " + kv("host_mib", tiers.host_on() ? cfg_.prefix_cache_mib : 0),
        kv("max_seqs", cfg_.max_seqs) + " " + kv("step_tokens", cfg_.max_tok) + " " +
            kv("early_publish", cfg_.prefix_cache_early_publish ? 1 : 0),
        "method=" + std::string(method) +
            " window=" + (cfg_.overlap_size.empty() ? std::string("auto") : cfg_.overlap_size),
        std::string("state=") + (geo_.window_ckpt ? "window" : has_linear_state_ ? "linear" : "paged") + " " +
            kv("interval", geo_.checkpoint_interval) + " " + kv("quantum", geo_.quantum) +
            " resume=" + (geo_.exact ? "exact" : "nearest") + " " + kv("snapshot_slots", cfg_.checkpoint_slots),
        std::string("checkpoint_policy=") + (checkpoint_policy ? checkpoint_policy : "default") + " " +
            kv("copy_limit", copy_limit) + " " + kv("copy_beside", copy_beside),
        "prefill_governor=" + gov_.describe(),
    };
    std::string error;
    trace_ = bc::kv_trace::Recorder::open(o, &error);
    if (trace_) RAD_INFO("kv trace: recording request shapes to %s", trace_->path().c_str());
    else RAD_WARN("kv trace: not recording: %s", error.c_str());
}

int64_t Scheduler::trace_step() const {
    return (int64_t)(m_.steps_prefill + m_.steps_mixed + m_.steps_decode + m_.steps_ahead);
}

void Scheduler::trace_arrival(const Request& r) {
    if (!trace_->recording()) return;
    std::vector<MMContentKey> keys;
    media_keys(r, &keys);
    trace_->arrival(trace_step(), r.id, r.prompt, keys);
}

void Scheduler::trace_admission(const Request& r) {
    trace_->admission(trace_step(), r.id, r.n_cached, r.n_computed);
}

void Scheduler::trace_snapshot(const Request& r, int64_t position) {
    trace_->snapshot(trace_step(), r.id, position);
}

void Scheduler::trace_first_token(const Request& r) { trace_->first_token(trace_step(), r.id); }

void Scheduler::trace_release(const Request& r) {
    /* The reply's tokens that reached the KV. */
    const int64_t past = std::max<int64_t>(0, (int64_t)r.n_computed - (int64_t)r.prompt.size());
    const size_t n = std::min(r.output.size(), (size_t)past);
    trace_->release(trace_step(), r.id, r.output.data(), n, (int)r.state);
}

}  // namespace rad

#pragma once

// Owned-expert selection (heat, budget, balance) and publication. Included only by r3_moe_worker.cpp, at the position the code had in the single file (RCS03, pure move).

#include "worker_bootstrap.h"

namespace {
using bc::experts::Owned;
using r3::epoch::publish_owned;
using r3::epoch::drop_bootstrap_owner;

/* The owned-expert selection is bc::experts::select_owned (components/serving/experts.h), the code bc-serve plans with,
 * fed this helper's settings. On a card the backend contract's expert size must first agree with the size the device layout
 * really takes (equal, or for IQR no larger: r3::moe_backend::layout_fits), or no budget arithmetic can be trusted. */
bool select_owned(const Container& f, r3_moe_gpu::Runner* gpu, const uint64_t* budgets, uint32_t helper,
                  uint32_t helpers, Owned* out) {
    const std::function<bool()> layout_check = [&]() {
        if (!gpu) return true;
        uint32_t layer = 0, expert = 0;
        if (!f.first_expert(layer, expert)) {
            std::fprintf(stderr, "r3_moe_worker: missing or incomplete first expert pair\n");
            return false;
        }
        const int64_t want = laid_out_bytes(f, gpu, layer, expert), got = gpu->expert_bytes(layer, expert);
        if (!r3::moe_backend::layout_fits(gpu->weight_format(), want, got)) {
            std::fprintf(stderr, "r3_moe_worker: expert size disagrees with the device layout (contract %lld, layout %lld)\n",
                         (long long)want, (long long)got);
            return false;
        }
        return true;
    };
    /* This helper's ownership settings, from its manifest section; the selection itself is the shared one. */
    const auto& s = r3_serving::settings();
    bc::experts::OwnerPolicy policy;
    policy.heat = s.handoff.heat;
    policy.heat_form = s.handoff.heat_form;
    policy.placement = s.handoff.placement;
    policy.formats = s.formats;
    for (size_t i = 0; i < s.shares.size(); ++i) policy.shares += (i ? "," : "") + std::to_string(s.shares[i]);
    policy.engine_units = s.handoff.engine_units;
    policy.balance = s.balance;
    policy.balance_speeds = s.balance_speeds;
    return bc::experts::select_owned(f, policy, gpu ? gpu->arch() : std::string("host"), gpu != nullptr,
                                     layout_check, budgets, helper, helpers, out);
}

bool parse_u32(const char* s, uint32_t lo, uint32_t hi, uint32_t* out) {
    if (!s || !*s || !out) return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long v = std::strtoul(s, &end, 10);
    if (errno || !end || *end || v < lo || v > hi) return false;
    *out = (uint32_t)v;
    return true;
}
} // namespace

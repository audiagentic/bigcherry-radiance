#include "sched/scheduler.h"
#include "cache_method.h"
#include <algorithm>

namespace rad {

bool Scheduler::any_decoding_locked() const {
    for (const int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && s.running && !s.exporting && !s.prefill_left()) return true;
    }
    return false;
}

NextStep Scheduler::next_step_held() const {
    if (next_open_) return NextStep::Decode;          /* a step issued ahead carries decode rows only */
    /* With nothing running the next step is a prompt or nothing. */
    if (running_.empty()) return waiting_.empty() ? NextStep::Idle : NextStep::Prefill;
    /* step() holds every running prefill and admits nothing while decode-only steps are owed. */
    if (cfg_.prefill_interleave != 0 && interleave_left_ > 0 && any_decoding_locked()) return NextStep::Decode;
    for (const int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (s.req && s.prefill_left()) return NextStep::Prefill;
    }
    /* Only decoders run. A waiting request with a place free may join, or may not fit. */
    if (!waiting_.empty() && !free_cards_.empty() && (int64_t)running_.size() < max_in_flight())
        return NextStep::Unknown;
    return NextStep::Decode;
}

// Called only for next_step_held() == Prefill, under the same scheduler lock.
int64_t Scheduler::prefill_copy_limit_held(int64_t beside, int64_t capacity, int64_t entry_tokens) const {
    if (any_decoding_locked()) return beside;
    int64_t remaining = 0;
    for (const int32_t slot : running_) {
        const SchedReq& s = *reqs_[(size_t)slot];
        if (!s.req || !s.running || s.exporting) continue;
        const int64_t n = (int64_t)s.req->prompt.size() - s.req->n_computed;
        if (n > 0) remaining += std::min(n, INT64_MAX - remaining);
    }
    return bc::kv_cache::prefill_copy_limit(beside, capacity, entry_tokens, cfg_.max_tok, remaining);
}

}  // namespace rad

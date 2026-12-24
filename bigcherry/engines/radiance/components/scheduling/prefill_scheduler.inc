/* Included inside namespace rad by scheduler.cpp; Scheduler owns all state. */
/* BC_VTP42_GOV_KEY: decoders, preempted requests (which re-enter at the front) and prompts aged
 * while still waiting to start are pinned, so arrival decides among them as in the engine's own
 * order. A running prefill never ages: it keeps a share each step, and pinning it would put
 * every old long prompt back ahead of new short work. */
int64_t Scheduler::gov_key(const SchedReq& s) const {
    if (!s.req) return 0;
    const int64_t left = s.seq_len() - s.req->n_computed;
    return gov_.key(left, left <= 1 || s.req->state == ReqState::Preempted || (!s.running && gov_aged(s)));
}

/* BC_VTP42_GOV_LOAD: prompt left across running prefills, and with_plan this step's admissions
 * that are not yet in running_ (a prompt finishing in its admission step holds nothing). */
PrefillLoad Scheduler::prefill_load(bool with_plan) const {
    PrefillLoad l;
    const int64_t lt = gov_.long_threshold(geo_.shared_tok);
    auto add = [&](const SchedReq& s) {
        if (!s.req) return;
        const Request& r = *s.req;
        const int64_t left = s.seq_len() - r.n_computed;
        if (r.n_computed >= (int64_t)r.prompt.size() && left <= 1) return;
        l.tokens += left;
        if (left > lt) ++l.long_seqs;
    };
    for (int32_t slot : running_)
        if (reqs_[(size_t)slot]->running) add(*reqs_[(size_t)slot]);
    if (with_plan)
        for (const StepEntry& e : plan_.e)
            if (e.is_prefill && !e.produces_token &&
                std::find(running_.begin(), running_.end(), e.slot) == running_.end())
                add(*reqs_[(size_t)e.slot]);
    return l;
}

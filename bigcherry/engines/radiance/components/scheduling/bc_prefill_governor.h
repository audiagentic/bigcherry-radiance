#pragma once
/* BigCherry VTP42: the prefill governor, one swappable policy for which waiting prompts may start
 * prefilling and in what order prefill work is walked. --prefill-governor takes a spec,
 * `kind=K;key=value;...`; an empty spec is `arrival`, the engine's own behaviour.
 *
 *   arrival  priority, then arrival; no admission limit.
 *   cap      at most max_seqs long prefills run at once.
 *   budget   the prompt tokens left across running prefills stay within factor x the largest
 *            request (ctx limit), and admitting must not outgrow free KV (the whole-recompute
 *            test). A lone prompt always runs. A prompt waiting past age_ms reserves: no other
 *            long prompt is admitted until it fits.
 *
 * A prompt is long while more than long_tokens of it is left (0: one shared step); a short one
 * is never held back by any kind or reservation, and holds no cap slot.
 *
 * Common keys: order=arrival|remaining (after priority, least prompt left first; prefills behind
 * the first keep one share between them, not one each) and age_ms (under remaining, a prompt
 * still waiting to start after age_ms goes back to arrival order; a running prefill never ages). */
#include <cstdint>
#include <cstdlib>
#include <string>

namespace rad {

struct PrefillLoad {
    int64_t long_seqs = 0;   /* running prefills with more than the long threshold left */
    int64_t tokens = 0;      /* prompt tokens left across running prefills */
};

struct PrefillGovernor {
    enum Kind : int { kArrival = 0, kCap = 1, kBudget = 2 };
    enum class Gate { Admit, Wait, Block };   /* Wait: try the next one; Block: reserve */

    int     kind = kArrival;
    bool    remaining = false;
    int64_t max_seqs = 0, long_tokens = 0, age_ms = 0;
    double  factor = 1.5;

    /* false and *err set on an unknown kind, key or value. */
    static bool parse(const std::string& spec, PrefillGovernor* g, std::string* err) {
        *g = PrefillGovernor{};
        size_t at = 0;
        while (at < spec.size()) {
            size_t end = spec.find(';', at);
            if (end == std::string::npos) end = spec.size();
            const std::string kv = spec.substr(at, end - at);
            at = end + 1;
            if (kv.empty()) continue;
            const size_t eq = kv.find('=');
            const std::string k = kv.substr(0, eq), v = eq == std::string::npos ? "" : kv.substr(eq + 1);
            char* tail = nullptr;
            const long long n = std::strtoll(v.c_str(), &tail, 10);
            const bool num = !v.empty() && *tail == '\0' && n >= 0;
            if (k == "kind") {
                if (v == "arrival") g->kind = kArrival;
                else if (v == "cap") g->kind = kCap;
                else if (v == "budget") g->kind = kBudget;
                else return *err = "kind takes arrival, cap or budget, not '" + v + "'", false;
            } else if (k == "order") {
                if (v != "arrival" && v != "remaining")
                    return *err = "order takes arrival or remaining, not '" + v + "'", false;
                g->remaining = v == "remaining";
            } else if (k == "factor") {
                g->factor = std::strtod(v.c_str(), &tail);
                if (v.empty() || *tail != '\0' || !(g->factor >= 1.0))
                    return *err = "factor takes a number of at least 1, not '" + v + "'", false;
            } else if (k == "max_seqs" || k == "long_tokens" || k == "age_ms") {
                if (!num) return *err = k + " takes a nonnegative integer, not '" + v + "'", false;
                (k == "max_seqs" ? g->max_seqs : k == "long_tokens" ? g->long_tokens : g->age_ms) = n;
            } else {
                return *err = "unknown key '" + k + "'", false;
            }
        }
        return true;
    }

    std::string describe() const {
        static const char* kinds[] = { "arrival", "cap", "budget" };
        std::string s = std::string("kind=") + kinds[kind] + ";order=" + (remaining ? "remaining" : "arrival");
        if (kind == kCap) s += ";max_seqs=" + std::to_string(max_seqs);
        if (kind == kBudget) s += ";factor=" + std::to_string(factor);
        return s + ";long_tokens=" + std::to_string(long_tokens) + ";age_ms=" + std::to_string(age_ms);
    }

    /* The walk/queue key after priority (lower first; ties by arrival). Pinned requests (decoding,
     * preempted, aged) key 0 so arrival decides among them, as in the engine's own order. */
    int64_t key(int64_t left, bool pinned) const { return remaining && !pinned ? left : 0; }

    /* What counts toward a cap slot. */
    int64_t long_threshold(int64_t shared_tok) const { return long_tokens > 0 ? long_tokens : shared_tok; }

    /* Whether a prompt with `rest` tokens left may start now; `reserved`: an earlier prompt holds a
     * reservation this step. kv_fits and aged are asked only by budget. */
    Gate gate(int64_t rest, const PrefillLoad& l, int64_t shared_tok, int64_t max_request,
              bool reserved, bool aged, bool kv_fits) const {
        if (rest > 0 && rest <= long_threshold(shared_tok)) return Gate::Admit;
        if (reserved) return Gate::Wait;
        if (kind == kCap) return max_seqs <= 0 || l.long_seqs < max_seqs ? Gate::Admit : Gate::Wait;
        if (kind == kBudget) {
            if (l.tokens == 0 || (l.tokens + rest <= (int64_t)(factor * (double)max_request) && kv_fits))
                return Gate::Admit;
            return aged ? Gate::Block : Gate::Wait;
        }
        return Gate::Admit;
    }

    /* No admission can pass: an overdue recompute must not evict decoders for nothing. */
    bool full(const PrefillLoad& l, int64_t max_request) const {
        if (kind == kCap) return max_seqs > 0 && l.long_seqs >= max_seqs;
        if (kind == kBudget) return l.tokens >= (int64_t)(factor * (double)max_request);
        return false;
    }
};

}  // namespace rad

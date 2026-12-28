/* cache_method.h -- what a host KV tier cache method decides (docs/design/radiance-kv-cache-methods.md).
 *
 * The engine's tier is the mechanism: it owns every record, host slot, transfer and index and enforces what is safe. A
 * method sees read-only views through cursors the mechanism owns, and answers with decisions the mechanism checks. It
 * gets no pointer to the arena, the transfer engine, the KV manager or a stream.
 *
 * Calls. The engine makes every plan_writeback and plan_reclaim call on a method instance with the scheduler's lock
 * held, so calls are serial and never nested, and a method may keep state with no lock of its own. They do not all
 * come from one thread: a request cancelled on a server thread publishes its prefix and trims the cache, which asks
 * for a reclaim plan there, so a method keeps no thread-local state. The tier's mutex is not the guarantee: a
 * write-back plan holds it too, a reclaim plan does not (its cursor takes and lets go of it, as applying the
 * decisions does). A method calls nothing in the engine but the request's cursors, keeps no cursor or id past the
 * call, and does not take a decision as done: the mechanism may refuse it, so what happened is what later requests
 * show. name() is also read from the server's threads without that lock: it returns a constant and touches no state
 * a plan changes. */
#pragma once

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace bc::kv_cache {

// One copy can still be pending at the next poll. Cover two prompt steps,
// rounding up to a staging batch so the clean front can recover as well.
// Never copy beyond the admitted prompt for this extra work.
inline int64_t prefill_copy_limit(int64_t beside, int64_t capacity, int64_t entry_tokens,
                                  int64_t step_tokens, int64_t remaining) {
    if (beside <= 0 || beside >= capacity || entry_tokens <= 0 || step_tokens <= 0 || remaining <= 0)
        return beside;
    const auto entries = [entry_tokens](__int128 n) { return 1 + (n - 1) / entry_tokens; };
    const auto batches = 1 + (entries(2 * (__int128)step_tokens) - 1) / beside;
    auto target = batches * beside;
    if (target > entries(remaining)) target = entries(remaining);
    if (target > capacity) target = capacity;
    return target > beside ? (int64_t)target : beside;
}

/* An entry's worth: when it was last used, its block's index in its conversation, and (where the cache says it,
 * admits) how many requests have come back to it lately. */
struct EntryValue {
    uint64_t used_ns = 0;
    int64_t depth = 0;
    uint32_t reuse = 0;
};

/* Older is worth less; of two used at the same moment (a chain has one clock) the deeper one is. */
inline bool worth_less(const EntryValue& a, const EntryValue& b) {
    return a.used_ns != b.used_ns ? a.used_ns < b.used_ns : a.depth > b.depth;
}

/* One candidate. `id` is the mechanism's handle, good for this request only: a decision names it, and the mechanism
 * refuses one for an id the request's cursor did not yield. */
struct Candidate {
    uint32_t id = 0;
    EntryValue value;
    /* Its host copy has landed: giving up its VRAM copy loses nothing. */
    bool clean = false;
};

/* A lazy walk over one of the mechanism's ordered indexes. It yields only eligible entries; whatever the walk has to
 * record about the ones it passes over is the mechanism's. */
class Candidates {
public:
    virtual bool next(Candidate* out) = 0;

protected:
    ~Candidates() = default;
};

/* ------------------------------------------------------------------ write-back */

/* A method that is not exclusive is asked one of two questions, the other's limit 0: what to copy now, or what to
 * drop from a full host. An exclusive one is asked one: what to copy from the front of the VRAM eviction list, or,
 * with no slot free, which host-only entry gives up its place for that (victim_limit 1, null host_only where none
 * may go). */
struct WritebackRequest {
    int64_t batch_limit = 0;      /* copies to decide on */
    int64_t host_free_slots = 0;
    int64_t victim_limit = 0;     /* host entries to drop for the copies refused for room */
    /* Entries waiting for a copy, in publication order, each once and no more than batch_limit of them. One yielded
     * and not decided on waits its turn again, as does every one if the method throws. */
    Candidates* waiting = nullptr;
    /* Host-only entries that may be removed, least valuable first. */
    Candidates* host_only = nullptr;
    /* The copies the last plan refused for room, most valuable first (victim_limit). */
    const std::vector<EntryValue>* wanting_room = nullptr;
    /* Exclusive methods. `waiting` is then the entries without a copy, from the front of the eviction list on, and
     * `host_only` the lowest ranked eligible host-only leaf. */
    int64_t clean_front = 0;      /* consecutive entries with a copy from the front */
    int64_t reserve_entries = 0;  /* what the scheduler keeps free for admissions */
    int64_t host_capacity = 0;
    int64_t host_only_entries = 0;
};

struct WritebackPlan {
    std::vector<uint32_t> copy;     /* waiting ids, at most host_free_slots */
    std::vector<uint32_t> retry;    /* waiting ids: no slot now; keep waiting and make room, if the host is full */
    std::vector<uint32_t> hold;     /* waiting ids: no slot and no room worth making; no copy until used again */
    /* host_only ids to drop, at most victim_limit (never more than the refusals): the k-th accepted must be worth
     * strictly less than (*wanting_room)[k]. */
    std::vector<uint32_t> victims;
    void clear() { copy.clear(); retry.clear(); hold.clear(); victims.clear(); }
};

/* ------------------------------------------------------------------ reclaim */

enum class ReclaimReason { Allocation, Restore, Loan };

/* ReclaimRequest::entries_needed with no count: the loan takes every candidate its may_evict allows. */
inline constexpr int64_t kEveryEligibleEntry = std::numeric_limits<int64_t>::max();

struct ReclaimRequest {
    ReclaimReason reason = ReclaimReason::Allocation;
    /* The mechanism's: whether this request may lose an entry's only copy. */
    bool may_evict = false;
    int64_t entries_needed = 0;
    /* Entries resident in VRAM that nothing running holds, in the order they leave it. */
    Candidates* resident = nullptr;
};

enum class ReclaimAction { Demote, /* clean: the host copy stays, the VRAM copy goes */
                           Evict   /* gone for good */ };
struct ReclaimDecision {
    uint32_t id = 0;
    ReclaimAction action = ReclaimAction::Demote;
};
struct ReclaimPlan {
    std::vector<ReclaimDecision> take;  /* applied in this order */
    void clear() { take.clear(); }
};

// A decimal ratio kept exact until rounding up to a whole host entry.
struct Window {
    enum Unit { Reserve, Percent, MiB, All } unit = Reserve;
    int64_t numerator = 1, denominator = 1;
    bool parse(std::string_view value);
    int64_t entries(int64_t reserve, int64_t capacity, int64_t paged, int64_t bytes) const;
    std::string_view method(std::string_view configured) const {
        return unit == All ? "copy-all" : configured;
    }
};

class CacheMethod {
public:
    virtual ~CacheMethod() = default;
    virtual std::string_view name() const = 0;
    virtual void plan_writeback(const WritebackRequest& request, WritebackPlan& plan) = 0;
    virtual void plan_reclaim(const ReclaimRequest& request, ReclaimPlan& plan) = 0;

    /* The host holds an entry once (IdleTiers::exclusive): copies follow the VRAM eviction order, a resident entry
     * in use again gives up its copy, a restore keeps none, and the host-only entries are ordered by when they left
     * VRAM. Constant. */
    virtual bool exclusive() const { return false; }
    /* At a graceful stop the saved file holds host copies only, and VRAM is lost: whether `a` takes a host place
     * before `b`. Newest first and a conversation from its start; a method that ranks differently says so here. */
    virtual bool saved_before(const EntryValue& a, const EntryValue& b) const { return worth_less(b, a); }
    /* The mechanism must supply a safe conversation tail for both admission and
     * window refill. With no eligible tail, preserve the protected conversation. */
    virtual bool ranks_conversations() const { return false; }
    /* Exclusive methods: the entries of host capacity the method keeps for copies of resident entries, given the
     * scheduler's reserve. The rest is the permanent part. */
    virtual int64_t overlap_target(int64_t reserve_entries) const { (void)reserve_entries; return 0; }
    /* Exclusive methods, the permanent part full: whether the entry leaving VRAM takes the place of the host-only
     * leaf ranked lowest. A parent with children always keeps its place. */
    virtual bool admits(const EntryValue& incoming, const EntryValue& incumbent) const {
        (void)incoming;
        (void)incumbent;
        return true;
    }
};

/* The compiled methods. An empty name is the default one. */
inline constexpr std::string_view kDefaultCacheMethod = "copy-all";
const std::vector<std::string_view>& cache_method_names();
bool is_cache_method(std::string_view name);
/* Null for a name that is not registered. */
std::unique_ptr<CacheMethod> make_cache_method(std::string_view name);
/* "copy-all, ...", for the message that refuses an unknown name. */
std::string cache_method_list();

std::unique_ptr<CacheMethod> make_copy_all();
std::unique_ptr<CacheMethod> make_overlap(Window window = {}, int64_t capacity = INT64_MAX, int64_t paged = 0, int64_t bytes = 1);
// Not registered for serving until the tier implements ranked cuts.
std::unique_ptr<CacheMethod> make_conversation();

}  // namespace bc::kv_cache

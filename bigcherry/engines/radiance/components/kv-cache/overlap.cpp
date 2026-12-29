/* overlap: VRAM and host each hold an entry once, except for an overlap at the end of VRAM that is next to leave.
 *
 * The overlap is the entries at the front of the VRAM eviction list that already have their host copy, so they leave
 * VRAM at once. It is kept at no less than the scheduler's reserve, the room admissions are promised. Copies are taken
 * from the front onwards whenever the host has a free slot; with none, and the front short, the host-only entries give
 * up room until the rest of the host is its capacity less the overlap.
 *
 * That rest is the permanent part. While it has room an entry leaving VRAM stays. When it is full the entry replaces
 * the lowest ranked removable end. Equal reuse favours the conversation used most recently. A
 * conversation leaves its end first, so one that does not fit gives up its end and keeps its start. */
#include "cache_method.h"

#include <algorithm>
#include <string>

namespace bc::kv_cache {
bool Window::parse(std::string_view value) {
    *this = {};
    std::string s(value);
    for (char& c : s) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    std::string_view v(s);
    auto trim = [&] {
        while (!v.empty() && v.front() == ' ') v.remove_prefix(1);
        while (!v.empty() && v.back() == ' ') v.remove_suffix(1);
    };
    trim();
    if (v == "auto" || v == "reserve") return true;
    if (v == "responsive") { numerator = 2; return true; }
    if (v == "all") { unit = All; return true; }
    numerator = 0;
    auto digits = [&](bool fractional) {
        const auto start = v.size();
        while (!v.empty() && v.front() >= '0' && v.front() <= '9') {
            int d = v.front() - '0';
            if (numerator > (INT64_MAX - d) / 10) return false;
            numerator = numerator * 10 + d;
            if (fractional) {
                if (denominator > INT64_MAX / 10) return false;
                denominator *= 10;
            }
            v.remove_prefix(1);
        }
        return start != v.size();
    };
    if (!digits(false)) return false;
    const bool decimal = !v.empty() && v.front() == '.';
    if (decimal) {
        v.remove_prefix(1);
        if (!digits(true)) return false;
    }
    if (!numerator) return false;
    trim();
    if (v == "mib" || (!decimal && v.empty())) { unit = MiB; return true; }
    if (v.empty()) return false;
    const char op = v.front();
    v.remove_prefix(1);
    trim();
    if (op == '%') { unit = Percent; return v == "kv"; }
    return op == 'x' && v == "reserve";
}

int64_t Window::entries(int64_t reserve, int64_t capacity, int64_t paged, int64_t bytes) const {
    if (capacity <= 0 || unit == All) return 0;
    __int128 n = numerator, d = denominator;
    if (unit == Reserve) n *= reserve;
    if (unit == Percent) { n *= std::max<int64_t>(0, paged); d *= 100; }
    if (unit == MiB) { n *= 1048576; d *= std::max<int64_t>(1, bytes); }
    return std::min<__int128>(capacity, std::max<__int128>(reserve, (n + d - 1) / d));
}

namespace {

class Overlap : public CacheMethod {
    Window window_;
    int64_t capacity_, paged_, bytes_;
public:
    Overlap(Window window = {}, int64_t capacity = INT64_MAX, int64_t paged = 0, int64_t bytes = 1)
        : window_(window), capacity_(capacity), paged_(paged), bytes_(bytes) {}
    std::string_view name() const override { return "overlap"; }
    bool exclusive() const override { return true; }
    int64_t overlap_target(int64_t reserve_entries) const override { return window_.entries(reserve_entries, capacity_, paged_, bytes_); }

    void plan_writeback(const WritebackRequest& q, WritebackPlan& plan) override {
        Candidate c;
        if (q.host_free_slots > 0) {
            for (int64_t n = std::min(q.batch_limit, q.host_free_slots); n > 0 && q.waiting->next(&c); --n)
                plan.copy.push_back(c.id);
            return;
        }
        const int64_t target = std::min(q.host_capacity, overlap_target(q.reserve_entries));
        if (q.victim_limit > 0 && q.host_only && q.clean_front < target &&
            q.host_only_entries > q.host_capacity - target && q.host_only->next(&c))
            plan.victims.push_back(c.id);
    }

    /* Clean entries leave in order. At the first without a copy a request that may not lose anything stops: the
     * engine lands copies for it (the bounded flush) and asks again. One that may, takes it. */
    void plan_reclaim(const ReclaimRequest& q, ReclaimPlan& plan) override {
        Candidate c;
        for (int64_t taken = 0; taken < q.entries_needed && q.resident->next(&c); ++taken) {
            if (c.clean) plan.take.push_back({c.id, ReclaimAction::Demote});
            else if (q.may_evict) plan.take.push_back({c.id, ReclaimAction::Evict});
            else break;
        }
    }

    bool admits(const EntryValue& incoming, const EntryValue& incumbent) const override {
        if (incoming.reuse != incumbent.reuse) return incoming.reuse > incumbent.reuse;
        return worth_less(incumbent, incoming);
    }
};


/* Same window and reclaim mechanics. The tier already excluded the arriving
 * row and the most recent live return from its offer. A one-off arriving at a
 * full tier may therefore displace an older return. */
class Conversation final : public Overlap {
public:
    std::string_view name() const override { return "conversation"; }
    bool ranks_conversations() const override { return true; }
    bool admits(const EntryValue&, const EntryValue&) const override { return true; }
};
}  // namespace

std::unique_ptr<CacheMethod> make_overlap(Window window, int64_t capacity, int64_t paged, int64_t bytes) {
    return std::make_unique<Overlap>(window, capacity, paged, bytes);
}

std::unique_ptr<CacheMethod> make_conversation() { return std::make_unique<Conversation>(); }

}  // namespace bc::kv_cache

#include "conversation_order.h"
#include "cache_method.h"

#include <cstdio>
#include <cstdlib>
#include <random>

using Order = bc::kv_cache::ConversationOrder;
using Id = uint64_t;
using Maybe = std::optional<Id>;

static void check(bool ok, int line) {
    if (!ok) {
        std::fprintf(stderr, "conversation_order_test failed at line %d\n", line);
        std::abort();
    }
}
#define CHECK(x) check((x), __LINE__)

static void boundaries() {
    const Id positions[] = {16, 32, 64};
    const std::span<const Id> checkpoints{positions};
    CHECK(Order::tail(64, 8, 0, checkpoints) == 32);
    CHECK(Order::tail(64, 8, 33, checkpoints) == std::nullopt);
    CHECK(Order::tail(64, 8, 32, checkpoints) == 32);
    CHECK(Order::tail(64, 32, 0, checkpoints) == 0);
    CHECK(Order::tail(64, 64, 0, checkpoints) == std::nullopt);
    CHECK(Order::tail(64, 0, 0, std::span<const Id>{}) == 0);
    CHECK(Order::tail(64, 0, 0, std::nullopt) == 63);
    CHECK(Order::tail(0, 0, 0, std::nullopt) == std::nullopt);
}

static void examples() {
    Order order;
    CHECK(!order.victim(0, 100));
    order.update({1, 10, 5, true}, 32);
    order.update({2, 11, 6, true}, 64);
    CHECK(order.victim(6, 100)->id == 1); // make room even with only returns
    CHECK(!order.victim(6, 100, 1));       // neither the arrival nor the newest return
    order.update({2, 11, 6, true}, std::nullopt); // busy, still the newest return
    CHECK(order.victim(6, 100)->id == 1);
    order.update({3, 12, 7, false}, 0); // no earlier checkpoint, drop the entire row
    CHECK(order.victim(104, 100)->id == 3);
    CHECK(order.victim(104, 100)->keep_blocks == 0);
    CHECK(order.victim(105, 100)->id == 1); // exactly one turnover
    order.update({1, 13, 105, true}, 32);
    CHECK(!order.victim(105, 100, 3));
    order.erase(3);
    order.update({2, 11, 6, true}, 64);
    CHECK(order.victim(105, 100)->keep_blocks == 64);
    order.update({2, 11, 6, true}, 32);
    CHECK(order.victim(105, 100)->keep_blocks == 32);
    order.erase(2);
    CHECK(!order.victim(105, 100));
    CHECK(order.victim(205, 100)->id == 1);
    order.erase(1);
    CHECK(!order.victim(205, 100));
}

// Closed host history, with a separate 16-block rolling window. Publish
// departures in units of complete checkpoints. The leading 16 blocks belong
// to both branches and count just once. A missing checkpoint cannot be used.
static void history() {
    Order order;
    const Id positions[] = {16, 32, 48, 64};
    const std::span<const Id> checkpoints{positions};
    constexpr Id capacity = 112;
    Id admitted = 0;
    std::map<Id, Id> depths;
    std::map<Id, Order::Row> rows;
    auto offer = [&](Id id) {
        order.update(rows.at(id), Order::tail(depths.at(id), 16, 0, checkpoints));
    };
    auto usage = [&] {
        Id count = 16;
        for (const auto& [id, depth] : depths) count += depth - 16;
        return count;
    };
    auto arrive = [&](Id id, Id depth, bool returned) {
        while (usage() + depth - 16 > capacity - 16) {
            auto cut = order.victim(admitted, capacity, id);
            CHECK(cut && cut->keep_blocks < depths.at(cut->id));
            if (cut->keep_blocks) {
                depths.at(cut->id) = cut->keep_blocks;
                offer(cut->id);
            } else {
                order.erase(cut->id);
                rows.erase(cut->id);
                depths.erase(cut->id);
            }
        }
        rows[id] = {id, id, admitted, returned};
        depths[id] = depth;
        admitted += depth - 16;
        offer(id);
    };
    arrive(1, 48, true);
    arrive(2, 64, true);
    arrive(3, 48, false); // the older returned row gives way
    CHECK(!depths.contains(1) && depths.at(2) == 64 && depths.at(3) == 48);
    arrive(4, 32, false); // shorten the one-off to the prior snapshot
    CHECK(depths.at(2) == 64 && depths.at(3) == 32 && depths.at(4) == 32);
    arrive(5, 32, false);
    CHECK(!depths.contains(3) && depths.at(2) == 64);
    arrive(6, 64, false); // one turnover has elapsed, so row 2 can give way
    CHECK(depths.at(4) == 32 && depths.at(5) == 32 && depths.at(6) == 64);
    CHECK(!depths.contains(2) && usage() == capacity - 16);
}

// Compare the index with a full scan after each publication, touch, expiry,
// eligibility change and erase. Use equal timestamps and reuse row IDs.
struct State {
    Order::Row row;
    Maybe keep;
};
static void random_trace() {
    std::mt19937 rng(44);
    std::map<Id, State> rows;
    Order order;
    Id used = 0, admitted = 0;
    for (int step = 0; step < 30000; ++step) {
        Id id = rng() % 128;
        admitted += rng() % 4;
        used += rng() % 3;
        if (rng() % 6 == 0) {
            order.erase(id);
            rows.erase(id);
        } else {
            auto& s = rows[id];
            if (!s.row.used_ns || rng() % 2) s.row = {id, used, admitted, (rng() % 2) != 0};
            s.keep = rng() % 3 ? Maybe{(rng() % 8) * 16} : std::nullopt;
            order.update(s.row, s.keep);
        }
        const Id cap = rng() % 512;
        const Maybe arrival = rng() % 2 ? Maybe{rng() % 128} : std::nullopt;
        auto live = [&](const State& s) { return s.row.returned && admitted - s.row.admitted_at_use < cap; };
        auto age = [](const State& s) { return std::tuple{s.row.used_ns, s.row.admitted_at_use, s.row.id}; };
        const State *protected_row = nullptr, *expected = nullptr;
        for (const auto& [key, s] : rows)
            if (live(s) && (!protected_row || age(*protected_row) < age(s))) protected_row = &s;
        for (const auto& [key, s] : rows) {
            if (!s.keep || key == arrival || &s == protected_row) continue;
            if (!expected || std::tuple{live(s), age(s)} < std::tuple{live(*expected), age(*expected)}) expected = &s;
        }
        const auto cut = order.victim(admitted, cap, arrival);
        CHECK(bool(cut) == bool(expected));
        if (cut) CHECK(cut->id == expected->row.id && cut->keep_blocks == expected->keep);
    }
}

int main() {
    using namespace bc::kv_cache;
    auto method = make_conversation();
    CHECK(make_cache_method("")->name() == "overlap");
    CHECK(make_cache_method("copy-all")->name() == "copy-all");
    CHECK(!is_cache_method(method->name()));
    CHECK(method->exclusive() && method->ranks_conversations());
    CHECK(method->overlap_target(71) == 71);
    CHECK(method->admits({}, EntryValue{1, 2, 9}));
    CHECK(!make_overlap()->admits({}, EntryValue{1, 2, 9}));
    CHECK(!make_overlap()->ranks_conversations());
    CHECK(!make_copy_all()->ranks_conversations());
    boundaries();
    examples();
    history();
    random_trace();
}

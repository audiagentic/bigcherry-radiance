// Card-free retry and accounting contract. Each fake has its own instance cache.
#include "bc_exchange_park.h"
#include <cassert>

namespace {
constexpr long long group = 1LL << 35;
constexpr int no_memory = -6, device_error = -15;

template<int Device>
struct Fake {
    static constexpr long long size = (1LL << 32) + Device;
    static inline bool parked = false;
    static inline int error = 0, parks = 0, restores = 0;
    static long long park(long long g) {
        assert(g == group);
        ++parks;
        return std::exchange(parked, true) ? 0 : size;
    }
    static long long bytes(long long g, int dev) {
        assert(g == group);
        return parked && (dev == Device || dev < 0) ? size : 0;
    }
    static int restore(long long g) {
        assert(g == group);
        ++restores;
        if (!error) parked = false;
        return error;
    }
    static void add(rad::ExchangePark& list) {
        list.add(&parked, park, bytes, restore);
    }
};

using A = Fake<0>;
using B = Fake<2>;
struct Engine {
    std::function<long long(long long)> park;
    std::function<long long(long long, int)> bytes;
    std::function<int(long long)> restore;
    void bind(rad::ExchangePark list) {
        std::move(list).bind(park, bytes, restore);
    }
};
}  // namespace

int main() {
    Engine mixed, single;
    rad::ExchangePark providers;
    A::add(providers);
    single.bind(providers);
    A::add(providers);
    B::add(providers);
    mixed.bind(providers);

    assert(single.park(group) == A::size);
    assert(!B::parked && single.bytes(group, -1) == A::size);
    assert(single.restore(group) == 0);
    single.bind({});
    assert(!single.park && !single.bytes && !single.restore);

    constexpr auto total = A::size + B::size;
    assert(mixed.park(group) == total);
    assert(A::parks == 2 && B::parks == 1);
    assert(mixed.bytes(group, 0) == A::size && mixed.bytes(group, 2) == B::size);
    assert(mixed.bytes(group, 1) == 0 && mixed.bytes(group, -1) == total);

    B::error = no_memory;
    assert(mixed.restore(group) == no_memory);
    assert(A::parks == 3 && B::parks == 1 && mixed.bytes(group, -1) == total);
    B::error = 0;
    assert(mixed.restore(group) == 0 && mixed.bytes(group, -1) == 0);
    assert(A::restores == 3 && B::restores == 2);

    assert(mixed.park(group) == total);
    B::error = device_error;
    for (int attempt = 0; attempt < 2; ++attempt) {
        assert(mixed.restore(group) == device_error);
        assert(mixed.bytes(group, -1) == total);
    }
    A::error = no_memory;
    assert(mixed.restore(group) == no_memory && B::restores == 4);
    assert(mixed.bytes(group, -1) == total);
}

#undef NDEBUG
#include "save_selection.h"
#include <cassert>

int main() {
    using namespace bc::kv_cache;
    assert(save_room(100, 0, 25) == 75);
    assert(save_room(20, 0, 25) == 0);
    assert(save_room(20, 40, 25) == 35);
    using Keys = std::vector<uint32_t>;
    const std::vector<SaveRow<uint32_t>> rows{{{1,2,3},5},{{1,2,4},5},{{5},5}};
    const std::unordered_set<uint32_t> cuts{2,3,4,5};
    auto pick = [&](uint64_t b, size_t slots=5, uint64_t snap=20) {
        return select_save(rows,cuts,b,6,snap,slots);
    };
    assert(pick(34).entries.empty());
    assert(pick(35).entries == Keys({5}));
    assert(pick(45).entries == Keys({1,2}));
    assert(pick(54).snapshots == Keys({2}));
    assert(pick(55).snapshots == Keys({3}));
    assert(pick(55).remaining == 0);
    auto shared = pick(98);
    assert(shared.entries == Keys({1,2,3,4}));
    assert(shared.snapshots == Keys({3,4}));
    assert(shared.remaining == 0);
    assert(pick(58,2).snapshots == Keys({2}));
    assert(pick(58,2).lengths == std::vector<size_t>({2,2,0}));
    assert(pick(133).snapshots == Keys({3,4,5}));
    assert(pick(153).snapshots == Keys({3,4,5,2}));
    assert(pick(16,5,0).entries == Keys({1}));
    assert(pick(UINT64_MAX,0).entries.empty());
    assert(select_save(rows,cuts,UINT64_MAX,UINT64_MAX,20,5).entries.empty());
}

/* learned_placement.h: what a session's histogram leaves in the store, and the ranking the next start reads. */
#ifdef NDEBUG
#error "this test is built with its asserts"
#endif
#include "learned_placement.h"

#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

#include "experts.h"
#include "test_rad_fixture.h"

namespace fs = std::filesystem;
namespace learned = bc::serving::learned;

constexpr uint32_t kLayers = 4, kExperts = 16, kEntries = 128 * kExperts;

static void write_counts(const fs::path& file, const std::vector<uint32_t>& v) {
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * 4));
}
static std::vector<uint32_t> read_counts(const fs::path& file) {
    std::vector<uint32_t> v(kEntries);
    std::ifstream in(file, std::ios::binary);
    assert(in.read(reinterpret_cast<char*>(v.data()), kEntries * 4));
    return v;
}
static std::vector<uint32_t> run_of(std::initializer_list<std::pair<uint32_t, uint32_t>> routed) {
    std::vector<uint32_t> v(kEntries, 0);
    for (auto [at, count] : routed) v[at] = count;
    return v;
}

int main() {
    char pattern[] = "learned-XXXXXX";
    const char* base = std::getenv("TMPDIR");
    std::string where = std::string(base ? base : "/tmp") + "/" + pattern;
    assert(mkdtemp(where.data()));
    const fs::path root = where;
    const fs::path store = learned::store_path(root, "model-a"), heat = root / "heat.live", seed = root / "seed.hot-first";
    std::vector<uint32_t> first(kEntries);   // the seed: hot-first keys, expert 0 of layer 0 first
    for (uint32_t i = 0; i < kEntries; ++i) first[i] = i;
    write_counts(seed, first);

    const fs::path model = root / "m.rad";
    bc::test::write_rad(model, kLayers, kExperts, 512, 512, {});

    // nothing learned yet: no ranking, and no histogram folds nothing
    assert(learned::rank_file(store, seed, "hot-first", model).empty() && learned::fold(store, heat) == 0);

    // two ranks of one run: the larger count per expert, then the files are consumed
    write_counts(heat.string() + ".rank0", run_of({{5, 100}, {20, 40}}));
    write_counts(heat.string() + ".rank1", run_of({{5, 100}, {33, 60}}));
    assert(learned::fold(store, heat) == 200);
    assert(!fs::exists(heat.string() + ".rank0") && fs::exists(heat.string() + ".rank0.learned"));
    assert(learned::fold(store, heat) == 0);

    fs::path ranked = learned::rank_file(store, seed, "hot-first", model);
    auto key = read_counts(ranked);
    assert(key[5] < key[33] && key[33] < key[20]);          // by count
    assert(key[20] < key[0] && key[0] < key[1] && key[1] < key[2]);   // then the never seen, in the seed's order

    // a later run of the same size on other experts outweighs what decayed; a tiny run moves little
    write_counts(heat.string() + ".rank0", run_of({{40, 200}}));
    assert(learned::fold(store, heat) == 200);
    key = read_counts(learned::rank_file(store, seed, "hot-first", model));
    assert(key[40] < key[5] && key[5] < key[33]);
    write_counts(heat.string() + ".rank0", run_of({{7, 3}}));
    assert(learned::fold(store, heat) == 3);
    key = read_counts(learned::rank_file(store, seed, "hot-first", model));
    assert(key[40] < key[5] && key[5] < key[7] && key[7] < key[0]);

    // a histogram of another shape leaves the store alone; a seed of another shape yields no ranking
    write_counts(heat.string() + ".rank0", std::vector<uint32_t>(128 * 8, 1));
    learned::fold(store, heat);
    write_counts(root / "other.hot-first", std::vector<uint32_t>(128 * 4, 1));
    assert(learned::rank_file(store, root / "other.hot-first", "hot-first", model).empty());

    // round trip: the planner, given the ranking, hands the helpers the learned experts first
    const fs::path round = learned::store_path(root, "model-b");
    bc::experts::Container c;
    assert(c.open(model.c_str()));
    // the store's key: the file's name and expert shape, so the same experts written again keep their history
    const std::string named = learned::model_key(model);
    bc::test::write_rad(model, kLayers, kExperts, 512, 1024, {});
    assert(learned::model_key(model) == named && named == "m\n4x16");
    bc::test::write_rad(model, kLayers, kExperts, 512, 512, {});
    write_counts(heat.string() + ".rank0", run_of({{3 * 16 + 9, 900}, {2 * 16 + 4, 800}, {1 * 16 + 15, 700}}));
    assert(learned::fold(round, heat) == 2400);
    bc::experts::OwnerPolicy p;
    p.heat = learned::rank_file(round, seed, "hot-first", model).string();
    p.heat_form = "hot-first";
    p.formats = "w4nl64";
    const uint64_t budget[1] = {4ull << 20};
    bc::experts::OwnerMap planned;
    std::string why;
    assert(bc::experts::plan_owners(c, {p}, {"gfx1100"}, {budget[0]}, &planned, &why));
    const auto& owned = planned.helpers[0].expert;
    assert(owned.size() >= 3 && owned[0] == std::make_pair(3u, 9u) && owned[1] == std::make_pair(2u, 4u) &&
           owned[2] == std::make_pair(1u, 15u));

    // a layer the engine keeps (one protected expert) holds the seed's places, so the helper holds as many as before:
    // the planner spends the same picks there, whatever was learned
    const fs::path partly = root / "p.rad", kept = learned::store_path(root, "model-c");
    bc::test::write_rad(partly, kLayers, kExperts, 512, 512, {}, 0, 0, false, {{1, 0}});
    bc::experts::Container pc;
    assert(pc.open(partly.c_str()));
    write_counts(heat.string() + ".rank0", run_of({{1 * 16 + 15, 900}, {3 * 16 + 9, 800}}));
    assert(learned::fold(kept, heat) == 1700);
    key = read_counts(learned::rank_file(kept, seed, "hot-first", partly));
    for (uint32_t e = 1; e < kExperts; ++e)   // protected layer 1: the seed's order, the learned count changes nothing
        assert(key[1 * 16 + e - 1] < key[1 * 16 + e]);
    assert(key[3 * 16 + 9] < key[0] && key[0] < key[1 * 16] && key[1 * 16 + 15] < key[2 * 16]);
    const uint64_t small[1] = {1ull << 20};
    size_t held[2];
    for (int learnt = 0; learnt < 2; ++learnt) {
        p.heat = learnt ? (root / "learned-placement").string() + "/" + kept.stem().string() + ".hot-first" : seed.string();
        bc::experts::OwnerMap m;
        assert(bc::experts::plan_owners(pc, {p}, {"gfx1100"}, {small[0]}, &m, &why));
        size_t outside = 0;
        for (auto [l, e] : m.helpers[0].expert) outside += l != 1;
        held[learnt] = outside;
    }
    assert(held[0] == held[1]);
    fs::remove_all(root);
}

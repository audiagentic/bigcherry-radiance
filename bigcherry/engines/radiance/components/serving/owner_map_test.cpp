// bc_owner_map_test: verify_owner_map against the shared planner on a synthetic .rad container (RSC08 slice S1).
// The manifest under test is the production example with its placement pointed at the fixture; its owner map is written
// from bc::experts::plan_owners with a hand-built policy, so the check is not the planner compared with itself: the
// policy the manifest implies (owner_policies) must also equal the hand-built one field by field.
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "owner_map.h"
#include "serving_codec.h"
#include "sha256.h"
#include "test_rad_fixture.h"

#include <cassert>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace v2 = bc::serving::v2;
using Json = nlohmann::json;

struct ScopedFixture {
    fs::path path;
    ~ScopedFixture() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string read(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

v2::Manifest decode_json(const Json& j) {
    v2::Manifest m;
    const v2::Status e = v2::decode(j, "", &m);
    if (e) {
        std::fprintf(stderr, "decode: %s %s\n", e->path.c_str(), e->message.c_str());
        assert(false);
    }
    return m;
}

bool refused_at(const v2::Manifest& m, const bc::experts::Container& model, const std::string& path) {
    const v2::Status s = bc::serving::verify_owner_map(m, model);
    if (!s || s->code != v2::ConfigErrorCode::ownership_mismatch) return false;
    if (s->path.find(path) != 0) std::fprintf(stderr, "wanted %s, got %s: %s\n", path.c_str(), s->path.c_str(), s->message.c_str());
    return s->path.find(path) == 0;
}
}  // namespace

int main(int, char**) {
    // Synthetic model data is scratch. Never create or delete repository-root files.
    const std::string scratch_template = (fs::temp_directory_path() / "bc-owner-map-XXXXXX").string();
    std::vector<char> scratch_name(scratch_template.begin(), scratch_template.end());
    scratch_name.push_back(char(0));
    const char* created = ::mkdtemp(scratch_name.data());
    if (!created) {
        std::perror("mkdtemp");
        return 1;
    }
    const ScopedFixture fixture{fs::path(created)};
    const fs::path& root = fixture.path;
    const auto model_path = root / "owners.rad";
    bc::test::write_rad(model_path, 4, 16, 512, 512, bc::test::embedded_profile(4, 16));
    bc::experts::Container model;
    assert(model.open(model_path.c_str()) && model.layers == 4 && model.experts == 16);
    const fs::path heat = root / "owners.hot-first";   // present so the placement is the declared one, not a fallback
    {
        std::vector<uint32_t> counts(128 * 16, 0);
        for (uint32_t l = 0; l < 4; ++l)
            for (uint32_t e = 0; e < 16; ++e) counts[l * 16 + e] = (e * 7 + l * 3) % 16 + 1;
        std::ofstream(heat, std::ios::binary).write(reinterpret_cast<const char*>(counts.data()), counts.size() * 4);
    }

    // the production example, its placement pointed at the fixture: tail strategy, shares 1/1/0, formats per helper
    Json j = Json::parse(read(fs::path(BC_CONTRACT_DIR) / "example.flashnext-4gpu.json"));
    j["spec"]["handoff"]["placement"]["heat_file"] = heat.string();
    const int64_t mib[3] = {10, 10, 5};
    for (int i = 0; i < 3; ++i) j["spec"]["processes"]["helpers"][i]["vram_budget_mib"] = mib[i];

    // the owner map the planner produces for a hand-built policy
    auto policy = [&](const char* formats) {
        bc::experts::OwnerPolicy p;
        p.heat = heat.string();
        p.heat_form = "hot-first";
        p.placement = "tail";
        p.formats = formats;
        p.shares = "1,1,0";
        p.balance_speeds = {1.0, 1.0};
        return p;
    };
    const std::vector<bc::experts::OwnerPolicy> hand = {policy("w4nl64,iq2_xxs"), policy("w4nl64,iq2_xxs"), policy("w4nl64")};
    const std::vector<std::string> archs = {"gfx1100", "gfx1100", "gfx1030"};
    const std::vector<uint64_t> budgets = {10ull << 20, 10ull << 20, 5ull << 20};
    bc::experts::OwnerMap planned;
    std::string why;
    assert(bc::experts::plan_owners(model, hand, archs, budgets, &planned, &why));
    assert(planned.helpers[0].expert.size() > 0 && planned.helpers[2].expert.size() > 0);

    Json helpers = Json::array();
    std::string all;
    for (size_t i = 0; i < planned.helpers.size(); ++i) {
        Json experts = Json::array();
        std::vector<std::array<int64_t, 2>> pairs;
        for (auto [l, e] : planned.helpers[i].expert) {
            experts.push_back(Json::array({l, e}));
            pairs.push_back({static_cast<int64_t>(l), static_cast<int64_t>(e)});
        }
        const std::string segment = v2::owner_segment(i, pairs);
        all += segment;
        helpers.push_back({{"owned_sha256", bc::serving::sha256_hex(segment)}, {"count", experts.size()},
                           {"bytes", planned.helpers[i].bytes}, {"experts", experts}});
    }
    j["spec"]["plan"]["owner_map"] = {{"owner_map_sha256", bc::serving::sha256_hex(all)}, {"helpers", helpers}};
    const v2::Manifest good = decode_json(j);

    // the policies the manifest implies are the hand-built ones, field by field
    const auto implied = bc::serving::owner_policies(good);
    assert(implied.size() == 3);
    for (size_t i = 0; i < 3; ++i)
        assert(implied[i].heat == hand[i].heat && implied[i].placement == hand[i].placement && implied[i].formats == hand[i].formats &&
               implied[i].shares == hand[i].shares && implied[i].balance == hand[i].balance);
    assert(bc::serving::helper_archs(good) == archs && bc::serving::helper_budgets(good) == budgets);

    // Independent worker selector agrees exactly with the decoded manifest's
    // validated owner-map IDs, order and bytes.
    for (uint32_t h = 0; h < hand.size(); ++h) {
        bc::experts::Owned worker;
        assert(bc::experts::select_owned(model, implied[h], archs[h], true, {},
                                         budgets.data(), h, uint32_t(hand.size()), &worker));
        assert(worker.expert == planned.helpers[h].expert &&
               worker.bytes == planned.helpers[h].bytes);
    }

    // The standalone verifier refuses what the reader would, itself, naming the field (it is a producer entry point).
    auto refused_code = [&](const v2::Manifest& m, v2::ConfigErrorCode code, const std::string& path) {
        const v2::Status s = bc::serving::verify_owner_map(m, model);
        if (!s || s->code != code || s->path.find(path) != 0)
            std::fprintf(stderr, "wanted %d at %s, got %s\n", static_cast<int>(code), path.c_str(), s ? (s->path + ": " + s->message).c_str() : "accepted");
        return s && s->code == code && s->path.find(path) == 0;
    };
    // an owner map equal to the planner's is accepted
    assert(!bc::serving::verify_owner_map(good, model));

    // RUM36: a manifest that records engine_resident_units makes the planner, the verifier and each helper's own selection
    // (from the policy the manifest implies) agree on the same pairs and digest; the map planned without it is refused.
    {
        const uint32_t n = 6;
        auto engine_hand = hand;
        for (auto& p : engine_hand) p.engine_units = n;
        bc::experts::OwnerMap em;
        assert(bc::experts::plan_owners(model, engine_hand, archs, budgets, &em, &why));
        assert(em.helpers[0].expert != planned.helpers[0].expert);
        Json ej = j;
        ej["spec"]["handoff"]["placement"]["engine_resident_units"] = n;
        Json ehelpers = Json::array();
        std::string eall;
        for (size_t i = 0; i < em.helpers.size(); ++i) {
            Json experts = Json::array();
            std::vector<std::array<int64_t, 2>> pairs;
            for (auto [l, e] : em.helpers[i].expert) {
                experts.push_back(Json::array({l, e}));
                pairs.push_back({static_cast<int64_t>(l), static_cast<int64_t>(e)});
            }
            const std::string segment = v2::owner_segment(i, pairs);
            eall += segment;
            ehelpers.push_back({{"owned_sha256", bc::serving::sha256_hex(segment)}, {"count", experts.size()},
                                {"bytes", em.helpers[i].bytes}, {"experts", experts}});
        }
        ej["spec"]["plan"]["owner_map"] = {{"owner_map_sha256", bc::serving::sha256_hex(eall)}, {"helpers", ehelpers}};
        const v2::Manifest eng = decode_json(ej);
        const auto engine_implied = bc::serving::owner_policies(eng);
        for (size_t i = 0; i < 3; ++i) assert(engine_implied[i].engine_units == n);
        assert(!bc::serving::verify_owner_map(eng, model));
        for (uint32_t h = 0; h < 3; ++h) {
            bc::experts::Owned worker;
            assert(bc::experts::select_owned(model, engine_implied[h], archs[h], true, {}, budgets.data(), h, 3, &worker));
            assert(worker.expert == em.helpers[h].expert && worker.bytes == em.helpers[h].bytes);
        }
        v2::Manifest stale = eng;
        stale.spec.plan.owner_map = good.spec.plan.owner_map;
        assert(bc::serving::verify_owner_map(stale, model));
    }

    // exact bytes: one byte more or less is refused at the helper's bytes pointer
    for (int64_t delta : {1, -1}) {
        v2::Manifest m = good;
        m.spec.plan.owner_map.helpers[1].bytes += delta;
        assert(refused_at(m, model, "spec.plan.owner_map.helpers[1].bytes"));
    }
    // bytes that the experts cannot take at all (the reader only refused bytes contradicting emptiness)
    {
        v2::Manifest m = good;
        m.spec.plan.owner_map.helpers[0].bytes = 1;
        assert(refused_at(m, model, "spec.plan.owner_map.helpers[0].bytes"));
    }
    // a different expert at a position, and a swap of two positions (the order is part of the selection)
    {
        v2::Manifest m = good;
        std::swap(m.spec.plan.owner_map.helpers[0].experts[0], m.spec.plan.owner_map.helpers[0].experts[1]);
        assert(refused_at(m, model, "spec.plan.owner_map.helpers[0].experts[0]"));
    }
    // one expert fewer, with its count kept consistent
    {
        v2::Manifest m = good;
        m.spec.plan.owner_map.helpers[2].experts.pop_back();
        m.spec.plan.owner_map.helpers[2].count -= 1;
        assert(refused_at(m, model, "spec.plan.owner_map.helpers[2].experts"));
    }
    // the declared placement decides the map: a different share, strategy or heat file gives a different selection
    {
        v2::Manifest m = good;
        m.spec.processes.helpers[0].share = 3;
        assert(refused_at(m, model, "spec.plan.owner_map.helpers[") );
    }
    {
        v2::Manifest m = good;
        m.spec.handoff->placement.strategy = v2::PlacementStrategy::kRoundrobin;
        assert(refused_code(m, v2::ConfigErrorCode::ownership_mismatch, "spec.processes.helpers[2].tier"));   // the tier follows the strategy
        m.spec.processes.helpers[2].tier = v2::HelperTier::kHead;
        assert(refused_at(m, model, "spec.plan.owner_map.helpers["));   // and with the tier consistent, the selection differs
    }
    // a placement the planner refuses (a format the tail card cannot run) names the owner map
    {
        v2::Manifest m = good;
        m.spec.processes.helpers[2].formats = {v2::ExpertFormat::kIq8r};
        assert(refused_at(m, model, "spec.plan.owner_map"));
    }
    {
        v2::Manifest m = good;
        m.spec.plan.owner_map.helpers.pop_back();   // one owned set short of the helpers: reported, not thrown
        assert(refused_code(m, v2::ConfigErrorCode::ownership_mismatch, "spec.plan.owner_map.helpers"));
        m = good;
        m.spec.plan.owner_map.helpers[0].count += 1;   // count is not its experts' number
        assert(refused_code(m, v2::ConfigErrorCode::ownership_mismatch, "spec.plan.owner_map.helpers[0].count"));
        m = good;
        m.spec.processes.helpers[0].gpu = "0000:ff:00.0";   // not among the facts
        assert(refused_code(m, v2::ConfigErrorCode::unresolved_reference, "spec.processes.helpers[0].gpu"));
        m = good;
        m.spec.processes.helpers[1].vram_budget_mib = 17592186044426;   // times 2^20 wraps to 10 MiB
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[1].vram_budget_mib"));
        assert(bc::serving::helper_budgets(m)[1] == (UINT64_MAX >> 20 << 20));   // and the converter itself saturates, never wraps
        m = good;
        m.spec.processes.helpers[0].share = 1000001;
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[0].share"));
        m = good;
        for (auto& h : m.spec.processes.helpers) h.share = 0;
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers"));
        m = good;   // the tier contradicts the tail strategy: the first helper declared the tail helper, the last a head
        m.spec.processes.helpers[0].tier = v2::HelperTier::kTail;
        m.spec.processes.helpers[2].tier = v2::HelperTier::kHead;
        assert(refused_code(m, v2::ConfigErrorCode::ownership_mismatch, "spec.processes.helpers[0].tier"));
        m = good;   // balance with three helpers (via the experiment shape) is not a selector policy
        m.spec.experiment = v2::Experiment{};
        m.spec.experiment->shape = v2::ExperimentShape{};
        m.spec.experiment->shape->helper_common = v2::HelperPatch{};
        m.spec.experiment->shape->helper_common->placement = v2::HelperPlacementPatch{true, std::vector<int64_t>{1000, 1000, 1000}};
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[0] (effective) placement.balance"));
        m = good;   // a helper's own settings turn balance on for it alone: inconsistent helpers are a configuration error
        m.spec.processes.helpers[1].settings = v2::HelperPatch{};
        m.spec.processes.helpers[1].settings->placement = v2::HelperPlacementPatch{true, std::vector<int64_t>{1000, 1000, 1000}};
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[1] (effective) placement.balance"));
        m = good;   // speeds with balance off, and balance on with the wrong number or a non-positive speed
        m.spec.processes.helper_common->placement.balance_speeds_milli = std::vector<int64_t>{1000, 1000, 1000};
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[0] (effective) placement.balance_speeds_milli"));
        m = good;
        m.spec.processes.helper_common->placement.balance = true;
        m.spec.processes.helper_common->placement.balance_speeds_milli = std::vector<int64_t>{1000, 1000};
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[0] (effective) placement.balance_speeds_milli"));
        m.spec.processes.helper_common->placement.balance_speeds_milli = std::vector<int64_t>{1000, 0, 1000};
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[0] (effective) placement.balance_speeds_milli"));
        m = good;   // two helpers on one GPU, and a helper on the engine's GPU
        m.spec.processes.helpers[1].gpu = m.spec.processes.helpers[0].gpu;
        assert(refused_code(m, v2::ConfigErrorCode::duplicate_field, "spec.processes.helpers[1].gpu"));
        m = good;
        m.spec.processes.engine.device.gpus = {m.spec.processes.helpers[2].gpu};
        assert(refused_code(m, v2::ConfigErrorCode::duplicate_field, "spec.processes.helpers[2].gpu"));
        m = good;   // negative share and budget
        m.spec.processes.helpers[0].share = -1;
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[0].share"));
        m = good;
        m.spec.processes.helpers[0].vram_budget_mib = -1;
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.processes.helpers[0].vram_budget_mib"));
        assert(bc::serving::helper_budgets(m)[0] == 0);   // clamped at both ends, never wrapped
        m = good;   // the tail strategy with one helper is the strategy's fault, not the owner map's
        m.spec.processes.helpers.resize(1);
        m.spec.plan.owner_map.helpers.resize(1);
        assert(refused_code(m, v2::ConfigErrorCode::invalid_value, "spec.handoff.placement.strategy"));
    }
    // Two-helper balance with non-default speeds, set through the experiment shape: the manifest's implied policy carries
    // them, and a map planned for them verifies.
    {
        Json jb = j;
        jb["spec"]["handoff"]["placement"]["strategy"] = "roundrobin";
        Json two = Json::array({jb["spec"]["processes"]["helpers"][0], jb["spec"]["processes"]["helpers"][1]});
        two[0]["share"] = 1;
        two[1]["share"] = 1;
        jb["spec"]["processes"]["helpers"] = two;
        const v2::Manifest base2 = decode_json(jb);   // owner map is wrong for two helpers: only the policies are used below
        v2::Manifest m = base2;
        m.spec.experiment = v2::Experiment{};
        m.spec.experiment->shape = v2::ExperimentShape{};
        m.spec.experiment->shape->helper_common = v2::HelperPatch{};
        m.spec.experiment->shape->helper_common->placement = v2::HelperPlacementPatch{true, std::vector<int64_t>{2000, 1000}};
        const auto pol = bc::serving::owner_policies(m);
        assert(pol.size() == 2 && pol[0].balance && pol[1].balance && pol[0].balance_speeds == std::vector<double>({2.0, 1.0}));
        bc::experts::OwnerPolicy hb;
        hb.heat = heat.string();
        hb.heat_form = "hot-first";
        hb.placement = "roundrobin";
        hb.formats = "w4nl64,iq2_xxs";
        hb.shares = "1,1";
        hb.balance = true;
        hb.balance_speeds = {2.0, 1.0};
        const std::vector<bc::experts::OwnerPolicy> hand2 = {hb, hb};
        bc::experts::OwnerMap bal;
        const std::vector<uint64_t> eq = {16 * 25344ull * 2, 16 * 25344ull * 2};   // MiB-aligned below
        std::vector<uint64_t> budgets2 = {20ull << 20, 20ull << 20};
        assert(bc::experts::plan_owners(model, hand2, {"gfx1100", "gfx1100"}, budgets2, &bal, &why));
        assert(!bal.helpers[0].expert.empty() && !bal.helpers[1].expert.empty());
        (void)eq;
        // the manifest records that map (the digests are the reader's to check); the verifier accepts it, and not the same map for speeds 1:1
        m.spec.processes.helpers[0].vram_budget_mib = m.spec.processes.helpers[1].vram_budget_mib = 20;
        m.spec.plan.owner_map.helpers.clear();
        for (const bc::experts::Owned& o : bal.helpers) {
            v2::OwnedSet set{};
            set.count = static_cast<int64_t>(o.expert.size());
            set.bytes = static_cast<int64_t>(o.bytes);
            for (auto [l, e] : o.expert) set.experts.push_back({static_cast<int64_t>(l), static_cast<int64_t>(e)});
            m.spec.plan.owner_map.helpers.push_back(std::move(set));
        }
        assert(!bc::serving::verify_owner_map(m, model));
        m.spec.experiment->shape->helper_common->placement->balance_speeds_milli = std::vector<int64_t>{1000, 1000};
        assert(refused_at(m, model, "spec.plan.owner_map.helpers["));   // other speeds split the experts differently
    }
    std::printf("ok\n");
    return 0;
}

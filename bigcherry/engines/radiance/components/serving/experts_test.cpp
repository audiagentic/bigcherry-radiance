// bc_experts_test: the GPU-free expert ownership (bc::experts) on a synthetic .rad container: the container reader,
// device sizing, plan_owners against each helper's own select_owned, the owner-map digest (spec §4) and refusals.
#ifdef NDEBUG
#undef NDEBUG   // the checks are assert()s: keep them live in Release component builds
#endif
#include "experts.h"
#include "sha256.h"
#include "test_rad_fixture.h"
#include "golden/golden_cases.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstddef>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <cstdio>
#include <filesystem>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;

// spec §4: owner_map_sha256 over "h<i>\n" + "<layer>:<expert>\n" per owned expert, in helper and selection order.
std::string digest(const bc::experts::OwnerMap& m) {
    std::string all;
    for (size_t i = 0; i < m.helpers.size(); ++i) {
        all += "h" + std::to_string(i) + "\n";
        for (const auto& [l, e] : m.helpers[i].expert) all += std::to_string(l) + ":" + std::to_string(e) + "\n";
    }
    return bc::serving::sha256_hex(all);
}
}  // namespace

int main(int argc, char** argv) {
    assert(argc == 2 && "usage: bc_experts_test <golden/owned_golden.txt>");
    const fs::path root = fs::current_path() / "bc-experts-fixture";
    fs::remove_all(root);
    fs::create_directories(root);
    // 4 layers x 16 routed W4NL64 experts, hidden 128, width 128: 25344 bytes an expert on the device.
    const auto model = root / "owners.rad";
    bc::test::write_rad(model, 4, 16, 128, 128, {});
    const auto model_prof = root / "owners-profile.rad";
    bc::test::write_rad(model_prof, 4, 16, 128, 128, bc::test::embedded_profile(4, 16));
    bc::experts::Container fp;
    assert(fp.open(model_prof.c_str()) && fp.profile && fp.h->prof_count == 64);
    bc::experts::Container f;
    assert(f.open(model.c_str()) && f.layers == 4 && f.experts == 16 && f.hidden == 128 && f.intermediate == 128);
    assert(bc::experts::laid_out_bytes(f, true, 0, 0) == 25344);
    {   // RSC74: counts and indices from the file must not wrap past the bounds checks
        const auto bad = root / "corrupt.rad";
        auto opens = [&](uint64_t at, auto value) {
            fs::copy_file(model, bad, fs::copy_options::overwrite_existing);
            std::fstream io(bad, std::ios::in | std::ios::out | std::ios::binary);
            io.seekp(std::streamoff(at));
            io.write(reinterpret_cast<const char*>(&value), sizeof value);
            io.close();
            bc::experts::Container c;
            return c.open(bad.c_str());
        };
        const uint64_t entry = f.hdr.dir_off;
        assert(opens(entry + offsetof(RadFileEntry, plane_first), uint64_t(0)));
        assert(!opens(entry + offsetof(RadFileEntry, plane_first), UINT64_MAX - 1));   // first + n_planes wraps to 1
        // count * sizeof(element) wraps to a small, in-range size
        assert(!opens(offsetof(RadFileHeader, dir_count), f.hdr.dir_count + (uint64_t(1) << 61)));
        assert(!opens(offsetof(RadFileHeader, plane_count), f.hdr.plane_count + (uint64_t(1) << 60)));
        assert(!opens(entry + offsetof(RadFileEntry, expert), INT32_MAX));
    }
    {
        const auto missing = root / "missing-top-k.rad", stated = root / "stated-top-k.rad";
        bc::test::write_rad(missing, 4, 16, 128, 128, {}, 0, 0, false, {}, 0);
        bc::test::write_rad(stated, 4, 16, 128, 128, {}, 4, 0, false, {}, 3);
        bc::experts::Container bad, good;
        MoeShape shape{};
        assert(bad.open(missing.c_str()) && bad.experts == 16 && !bad.top_k);
        assert(!bc::experts::container_shape(bad, &shape));
        assert(!bc::experts::backend_accepts(bad, "gfx1100", "w4nl64", false, nullptr));
        assert(good.open(stated.c_str()) && good.text_layers == 4);
        assert(bc::experts::container_shape(good, &shape) && shape.top_k == 3);
    }
    {   /* draft layers past n_layers: held when stored like the trunk's experts, the engine's otherwise */
        const auto like = root / "draft-like.rad", other = root / "draft-other.rad";
        bc::test::write_rad(like, 5, 16, 128, 128, {}, 4);
        bc::test::write_rad(other, 5, 16, 128, 128, {}, 4, 64);
        bc::experts::Container held, left;
        assert(held.open(like.c_str()) && held.text_layers == 4 && held.layers == 5 && held.weight(4, 15, 1));
        assert(left.open(other.c_str()) && left.text_layers == 4 && left.layers == 4 && !left.weight(4, 0, 0));
    }
    {
        const auto path = root / "ungated.rad";
        bc::test::write_rad(path, 1, 2, 128, 256, {}, 0, 0, true);
        bc::experts::Container mx;
        assert(mx.open(path.c_str()));
        MoeExpertDesc d{};
        assert(bc::experts::describe_expert(mx, 0, 0, &d));
        assert(d.weight.format == MOE_FMT_MXFP4_UP && d.gu_rows == 256 && d.gu_cols == 128);
        assert(bc::experts::laid_out_bytes(mx, true, 0, 0) == 2 * 128 * 256 * 17 / 32);
        assert(!bc::experts::backend_accepts(mx, "gfx1030", "w4nl64", false, nullptr));
        assert(bc::experts::backend_accepts(mx, "gfx1100", "mxfp4_up", false, nullptr));
        auto* scale = const_cast<RadFilePlane*>(mx.plane(mx.weight(0, 0, 1), 1));
        --scale->bytes;
        assert(!bc::experts::describe_expert(mx, 0, 0, &d));
        ++scale->bytes;
        auto* up = const_cast<RadFileEntry*>(mx.weight(0, 0, 0));
        up->shape[0] *= 2;
        assert(!bc::experts::describe_expert(mx, 0, 0, &d));
    }
    // RUM17: a later expert is part of the same backend contract as the first.
    {
        bc::experts::Container bad;
        assert(bad.open(model.c_str()));
        assert(bc::experts::backend_accepts(bad, "gfx1100", "w4nl64", false, nullptr));
        auto* down = const_cast<RadFileEntry*>(bad.weight(1, 3, 1));
        const auto cols = down->shape[1];
        down->shape[1] = cols / 2;
        assert(!bc::experts::backend_accepts(bad, "gfx1100", "w4nl64", false, nullptr));
        down->shape[1] = cols;
        bad.enc_store.push_back(bad.enc_store[0]);
        bad.encs = bad.enc_store.data();
        bad.hdr.enc_count = bad.enc_store.size();
        bad.enc_store[1].plane[2].dtype = RAD_BF16;
        down->enc = 1;
        assert(!bc::experts::backend_accepts(bad, "gfx1100", "w4nl64", false, nullptr));
        down->enc = 0;
        bad.expert[1 * bad.experts + 3][1] = nullptr;
        assert(!bc::experts::backend_accepts(bad, "gfx1100", "w4nl64", false, nullptr));
        bad.expert[1 * bad.experts + 3][0] = nullptr;
        assert(bc::experts::backend_accepts(bad, "gfx1100", "w4nl64", false, nullptr));
    }
    {   // RSC72: a whole layer stays with the engine when one expert is protected.
        const auto path = root / "protected.rad";
        bc::test::write_rad(path, 4, 16, 128, 128, bc::test::embedded_profile(4, 16),
                            0, 0, false, {{1, 15}});
        bc::experts::Container protected_layer;
        assert(protected_layer.open(path.c_str()));
        const std::vector<std::string> cards = {"gfx1100", "gfx1100"};
        const std::vector<uint64_t> budgets = {48 * 25344, 48 * 25344};
        std::vector<bc::experts::OwnerPolicy> policies(2);
        for (auto& policy : policies) policy.formats = "w4nl64";
        bc::experts::OwnerMap before, reserved, more;
        std::string why;
        assert(bc::experts::plan_owners(protected_layer, policies, cards, budgets, &before, &why));
        assert(before.routed == 63 && before.unowned.size() == 15);
        for (const auto& [layer, expert] : before.unowned) assert(layer == 1 && expert < 15);
        for (auto& policy : policies) policy.engine_units = 15;
        assert(bc::experts::plan_owners(protected_layer, policies, cards, budgets, &reserved, &why));
        assert(digest(before) == digest(reserved) && before.unowned == reserved.unowned);
        for (auto& policy : policies) policy.engine_units = 19;
        assert(bc::experts::plan_owners(protected_layer, policies, cards, budgets, &more, &why));
        assert(more.routed == 63 && more.unowned.size() == 19);
        for (const auto& local : before.unowned)
            assert(std::find(more.unowned.begin(), more.unowned.end(), local) != more.unowned.end());
    }
    // RUM38: an IQR-V4 container (u4 trellis codes, f32 row scales, a 2^16-byte trellis table a matrix) is described, sized and admitted
    // by a backend that lists "iqr", and refused by one that does not. The plane roles and dtypes are those of the Qwen4-35B-A3B IQ4R container.
    {
        bc::experts::Container q;
        assert(q.open(model.c_str()));
        RadEncoding iqr;
        rad_enc_clear(&iqr);
        rad_enc_copy_str(iqr.scheme, "tcq");
        rad_enc_copy_str(iqr.transform, "fwht128");
        rad_enc_add_plane(&iqr, "codes", RAD_U4, 1, 1);
        rad_enc_add_plane(&iqr, "scale", RAD_F32, 1, 0);
        rad_enc_add_table(&iqr, "trellis", RAD_U8, 65536, 1);
        rad_enc_add_table(&iqr, "trellis.mad", RAD_U32, 2, 1);
        rad_enc_add_plane(&iqr, "scale.col", RAD_F32, 0, 128);
        assert(rad_enc_valid(&iqr));
        q.enc_store[0] = iqr;
        q.encs = q.enc_store.data();
        for (uint32_t l = 0; l < q.layers; ++l)
            for (uint32_t e = 0; e < q.experts; ++e)
                for (int slot = 0; slot < 2; ++slot) const_cast<RadFileEntry*>(q.weight(l, e, slot))->n_planes = 5;
        MoeExpertDesc d{};
        assert(bc::experts::describe_expert(q, 0, 0, &d) && d.weight.format == MOE_FMT_IQR && d.weight.layout_id == 16 &&
               d.weight.scale_dtype == MOE_SCALE_F32 && d.weight.activation == MOE_ACT_I8_GROUP);
        // gate+up [256, 128]: 16384 + 1024 + 65536 + 8 + 4; down [128, 128]: 8192 + 512 + 65536 + 8 + 4
        assert(bc::experts::laid_out_bytes(q, true, 0, 0) == (16384 + 1024 + 65536 + 8 + 4) + (8192 + 512 + 65536 + 8 + 4));
        assert(bc::experts::backend_accepts(q, "gfx1100", "w4nl64,iqr", false, nullptr));
        assert(bc::experts::backend_accepts(q, "gfx1201", "iq8r,iqr", false, nullptr));
        assert(!bc::experts::backend_accepts(q, "gfx1100", "w4nl64,iq2_xxs", false, nullptr));
        assert(!bc::experts::backend_accepts(q, "gfx1030", "w4nl64,iq8r", false, nullptr));
        // The container states the trellis run per matrix, from its own shape (Qwen4: gate+up 128, down 256): both are accepted with their own
        // run, and any other difference between the two matrices' forms is still refused.
        q.enc_store[0].plane[2].block[0] = 128;
        q.enc_store.push_back(q.enc_store[0]);
        q.encs = q.enc_store.data();
        q.hdr.enc_count = q.enc_store.size();
        q.enc_store[1].plane[2].block[0] = 256;
        for (uint32_t l = 0; l < q.layers; ++l)
            for (uint32_t e = 0; e < q.experts; ++e) const_cast<RadFileEntry*>(q.weight(l, e, 1))->enc = 1;
        assert(bc::experts::describe_expert(q, 0, 0, &d) && d.weight.format == MOE_FMT_IQR && d.gu_run == 128 && d.dn_run == 256);
        assert(bc::experts::backend_accepts(q, "gfx1100", "w4nl64,iqr", false, nullptr));
        assert(bc::experts::backend_accepts(q, "gfx1201", "iq8r,iqr", false, nullptr));
        q.enc_store[1].plane[1].block[1] = 1;   // a different row-scale layout in the down matrix is not a run
        assert(!bc::experts::describe_expert(q, 0, 0, &d));
        q.enc_store[1].plane[1].block[1] = q.enc_store[0].plane[1].block[1];
        q.enc_store[1].plane[2].extent[0] = 32768;   // nor is a different table
        assert(!bc::experts::describe_expert(q, 0, 0, &d));
        q.enc_store[1] = q.enc_store[0];
        for (uint32_t l = 0; l < q.layers; ++l)
            for (uint32_t e = 0; e < q.experts; ++e) const_cast<RadFileEntry*>(q.weight(l, e, 1))->enc = 0;
        assert(bc::experts::describe_expert(q, 0, 0, &d) && d.gu_run == 128 && d.dn_run == 128);
        q.enc_store[0].plane[2].extent[0] = 60000;   // a trellis table that is not a power of two is no IQR
        assert(!bc::experts::backend_accepts(q, "gfx1100", "w4nl64,iqr", false, nullptr));
    }
    // A heat ranking: uint32[128 layers][16 experts], a different order in every layer.
    std::vector<uint32_t> heat(128 * 16, 0);
    for (uint32_t l = 0; l < 4; ++l)
        for (uint32_t e = 0; e < 16; ++e) heat[l * 16 + e] = (e * 7 + l * 3) % 16 + 1;
    const auto heat_path = root / "owners.hot-first";
    {
        std::ofstream h(heat_path, std::ios::binary);
        h.write(reinterpret_cast<const char*>(heat.data()), static_cast<std::streamsize>(heat.size() * 4));
    }
    auto policy = [&](const char* formats) {
        bc::experts::OwnerPolicy p;
        p.heat = heat_path.string();
        p.heat_form = "hot-first";
        p.placement = "tail";
        p.formats = formats;
        p.shares = "1,1,1";
        return p;
    };
    const std::vector<bc::experts::OwnerPolicy> pols = {policy("w4nl64,iq2_xxs"), policy("w4nl64,iq2_xxs"),
                                                        policy("w4nl64")};
    const std::vector<std::string> archs = {"gfx1100", "gfx1100", "gfx1030"};
    const uint64_t e = 25344;
    bc::experts::OwnerMap map;
    std::string why;
    // Two heads of 20 experts each, a tail of 10: 50 of 64 owned, 14 left to the engine.
    assert(bc::experts::plan_owners(f, pols, archs, {20 * e, 20 * e, 10 * e}, &map, &why));
    assert(map.routed == 64 && map.helpers.size() == 3);
    assert(map.helpers[0].expert.size() == 20 && map.helpers[1].expert.size() == 20 && map.helpers[2].expert.size() == 10);
    assert(map.helpers[2].bytes == 10 * e && map.unowned.size() == 14);
    // Each helper's own selection (as the helper process runs it) is exactly its part of the map.
    uint64_t b[3] = {20 * e, 20 * e, 10 * e};
    for (uint32_t h = 0; h < 3; ++h) {
        bc::experts::Owned own;
        assert(bc::experts::select_owned(f, pols[h], archs[h], true, {}, b, h, 3, &own));
        assert(own.expert == map.helpers[h].expert && own.bytes == map.helpers[h].bytes);
    }
    // The digest is stable, and any change of budget changes it.
    bc::experts::OwnerMap again;
    assert(bc::experts::plan_owners(f, pols, archs, {20 * e, 20 * e, 10 * e}, &again, &why));
    assert(digest(again) == digest(map) && digest(map).size() == 64);
    bc::experts::OwnerMap bigger_tail;
    assert(bc::experts::plan_owners(f, pols, archs, {20 * e, 20 * e, 14 * e}, &bigger_tail, &why));
    assert(bigger_tail.helpers[2].expert.size() == 14 && bigger_tail.unowned.size() == 10);
    assert(digest(bigger_tail) != digest(map));
    // RUM36 engine-first reservation, max-count heat (the shipped form): the engine keeps the hottest N distinct units; the
    // helpers rank the rest, so the owned set shrinks to what is left. Neutral where nothing is idle: the same unit counts as
    // the helper-first plan, with the tail still on the coldest.
    {
        auto count_of = [](uint32_t l, uint32_t x) { return (x * 7 + l * 3) % 16 + 1; };
        auto counts_of = [&](const std::vector<std::pair<uint32_t, uint32_t>>& v) {
            std::vector<uint32_t> c;
            for (const auto& [l, x] : v) c.push_back(count_of(l, x));
            return c;
        };
        std::vector<uint32_t> keys(128 * 16, 0);
        for (uint32_t l = 0; l < 4; ++l)
            for (uint32_t x = 0; x < 16; ++x) keys[l * 16 + x] = 16 - count_of(l, x);
        const auto path = root / "owners.engine-first";
        {
            std::ofstream h(path, std::ios::binary);
            h.write(reinterpret_cast<const char*>(keys.data()), static_cast<std::streamsize>(keys.size() * 4));
        }
        auto reserved = pols;
        for (auto& p : reserved) { p.heat = path.string(); p.engine_units = 14; }
        auto helper_first = reserved;
        for (auto& p : helper_first) p.engine_units = 0;
        bc::experts::OwnerMap first, engine;
        assert(bc::experts::plan_owners(f, helper_first, archs, {20 * e, 20 * e, 10 * e}, &first, &why));
        assert(bc::experts::plan_owners(f, reserved, archs, {20 * e, 20 * e, 10 * e}, &engine, &why));
        // Neutral: the same counts of owned and unowned units; the reservation only changes which units they are.
        for (int h = 0; h < 3; ++h) assert(engine.helpers[h].expert.size() == first.helpers[h].expert.size());
        assert(engine.unowned.size() == 14 && first.unowned.size() == 14);
        uint32_t owned_max = 0, unowned_min = 99, tail_max = 0, heads_min = 99;
        for (int h = 0; h < 3; ++h)
            for (uint32_t c : counts_of(engine.helpers[h].expert)) {
                owned_max = std::max(owned_max, c);
                if (h == 2) tail_max = std::max(tail_max, c); else heads_min = std::min(heads_min, c);
            }
        for (uint32_t c : counts_of(engine.unowned)) unowned_min = std::min(unowned_min, c);
        assert(unowned_min >= owned_max);   // the engine kept the hottest
        assert(tail_max <= heads_min);      // the slow tail still takes the coldest of the remainder
        // Helper-first left the engine a middle band (the tail takes the coldest, the heads the hottest); engine-first keeps the hottest.
        assert(engine.unowned != first.unowned);
        // Every helper's own selection, as it runs it from the same policy, is exactly its part of the map.
        uint64_t b3[3] = {20 * e, 20 * e, 10 * e};
        for (uint32_t h = 0; h < 3; ++h) {
            bc::experts::Owned own;
            assert(bc::experts::select_owned(f, reserved[h], archs[h], true, {}, b3, h, 3, &own));
            assert(own.expert == engine.helpers[h].expert);
        }
        assert(digest(engine) != digest(first));
    }
    // The heat file is a key read as "smaller value = owned first". The same route counts written in the max-count
    // form make a helper own the hottest experts; written raw they make it own the coldest. 16 units, four per count
    // value, so the cut falls between count values.
    {
        auto count_of = [](uint32_t l, uint32_t x) { return (x * 7 + l * 3) % 16 + 1; };
        auto write_keys = [&](const char* name, bool max_count) {
            std::vector<uint32_t> keys(128 * 16, 0);
            for (uint32_t l = 0; l < 4; ++l)
                for (uint32_t x = 0; x < 16; ++x) keys[l * 16 + x] = max_count ? 16 - count_of(l, x) : count_of(l, x);
            const auto path = root / name;
            std::ofstream h(path, std::ios::binary);
            h.write(reinterpret_cast<const char*>(keys.data()), static_cast<std::streamsize>(keys.size() * 4));
            return path;
        };
        // The same file read in each declared form: raw route counts declared as counts own the hottest, exactly as the
        // max-count file does; a raw file is never read as max-count unless it is declared so.
        auto declared = [&](const fs::path& path, const char* form) {
            bc::experts::OwnerPolicy p = policy("w4nl64,iq2_xxs");
            p.heat = path.string();
            p.heat_form = form;
            p.placement = "roundrobin";
            p.shares.clear();
            const uint64_t b1[1] = {16 * e};
            bc::experts::Owned own;
            const bool ok = bc::experts::select_owned(f, p, "gfx1100", true, {}, b1, 0, 1, &own);
            return std::make_pair(ok, own);
        };
        const auto max_count = write_keys("owners.max-count", true), raw = write_keys("owners.raw", false);
        for (const auto* form : {"hot-first"})
            for (uint32_t c : [&] { std::vector<uint32_t> v; for (const auto& [l, x] : declared(max_count, form).second.expert) v.push_back(count_of(l, x)); return v; }())
                assert(c >= 13);
        const auto from_counts = declared(raw, "counts");
        assert(from_counts.first && from_counts.second.expert == declared(max_count, "hot-first").second.expert);
        // Declared the other way round it is the documented misreading, now by declaration and not by accident.
        for (const auto& [l, x] : declared(raw, "hot-first").second.expert) assert(count_of(l, x) <= 4);
        // No declaration, or an unknown one, is refused.
        assert(!declared(raw, "").first && !declared(raw, "max-count").first);
        // Engine-first reserves the hottest of a counts file as it does of its hot-first twin.
        {
            auto reserved = [&](const fs::path& path, const char* form) {
                bc::experts::OwnerPolicy p = policy("w4nl64,iq2_xxs");
                p.heat = path.string();
                p.heat_form = form;
                p.placement = "roundrobin";
                p.shares.clear();
                p.engine_units = 10;
                const uint64_t b1[1] = {16 * e};
                bc::experts::Owned own;
                assert(bc::experts::select_owned(f, p, "gfx1100", true, {}, b1, 0, 1, &own));
                return own.expert;
            };
            assert(reserved(raw, "counts") == reserved(max_count, "hot-first"));
            for (const auto& [l, x] : reserved(raw, "counts")) assert(count_of(l, x) <= 14);   // the engine kept the hottest ones (16 and 15, part of 14)
        }
    }
    // The tail card runs only w4nl64; an iq8r-only formats list for it is refused, naming the helper.
    auto refused = pols;
    refused[2].formats = "iq8r";
    assert(!bc::experts::plan_owners(f, refused, archs, {20 * e, 20 * e, 10 * e}, &map, &why));
    assert(why.find("helper 2 (gfx1030)") != std::string::npos);
    assert(!bc::experts::plan_owners(f, pols, archs, {20 * e, 20 * e}, &map, &why));
    assert(why.find("one policy, card and budget per helper") != std::string::npos);
    // The same cases the pre-move worker selection ran (golden/README.md): every helper's owned set, line for line.
    {
        std::string got;
        for (const golden::Case& c : golden::cases()) {
            bc::experts::OwnerPolicy p;
            p.formats = "w4nl64";
            for (const auto& [k, v] : c.env) {
                const std::string key = k;
                if (key == "HEAT") { p.heat = v == "@heat" ? heat_path.string() : v; p.heat_form = "hot-first"; }
                else if (key == "PLACEMENT") p.placement = v;
                else if (key == "FORMATS") p.formats = v;
                else if (key == "SHARES") p.shares = v;
            }
            std::vector<uint64_t> budgets;
            for (uint64_t n : c.budget_experts) budgets.push_back(n * golden::kExpertBytes);
            for (uint32_t i = 0; i < c.helpers; ++i) {
                bc::experts::Owned o;
                const bool ok = bc::experts::select_owned(c.embedded_profile ? fp : f, p, "host", false, {}, budgets.data(), i, c.helpers, &o);
                got += std::string(c.name) + " " + std::to_string(i) + (ok ? " ok " : " refused ") + std::to_string(ok ? o.bytes : 0);
                if (ok)
                    for (auto [l, expert_id] : o.expert)
                        got += " " + std::to_string(l) + ":" + std::to_string(expert_id);
                got += "\n";
            }
        }
        std::ifstream gin(argv[1]);
        std::ostringstream want;
        want << gin.rdbuf();
        if (got != want.str()) {
            std::ofstream(root / "owned_got.txt") << got;
            std::fprintf(stderr, "owned sets differ from %s (ours in %s)\n", argv[1], (root / "owned_got.txt").c_str());
        }
        assert(got == want.str());
    }
    // Policies the worker's environment parser would never build are refused at the library boundary, never thrown on or truncated.
    {
        bc::experts::Owned own;
        const uint64_t two[2] = {20 * e, 20 * e};
        bc::experts::OwnerPolicy plain = policy("w4nl64");
        plain.placement = "roundrobin";
        plain.shares = "0,0";
        assert(!bc::experts::select_owned(f, plain, "gfx1100", true, {}, two, 0, 2, &own));
        plain.shares = "4294967296,1";
        assert(!bc::experts::select_owned(f, plain, "gfx1100", true, {}, two, 0, 2, &own));
        // error order: no budget, then backend, then the layout check, then the shares
        bool layout_called = false;
        const auto layout = [&] { layout_called = true; return false; };
        const uint64_t none[2] = {0, 20 * e};
        plain.shares = "0,0";
        assert(!bc::experts::select_owned(f, plain, "gfx1100", true, layout, none, 0, 2, &own) && !layout_called);
        assert(!bc::experts::select_owned(f, plain, "gfx1100", true, layout, two, 0, 2, &own) && layout_called);
        for (bool foreign : {false, true}) {
            assert(!bc::experts::select_owned(
                f, plain, "gfx1100", true,
                [foreign]() -> bool {
                    if (foreign)
                        throw 17; // NOLINT(bugprone-std-exception-baseclass): deliberate nonstandard throw
                    throw std::runtime_error("layout callback failed");
                },
                two, 0, 2, &own));
        }
        // more helpers than the uint8 combine contributor mask holds
        std::vector<bc::experts::OwnerPolicy> many(r3::moe_shm::kCombineMaskBits + 1, policy("w4nl64"));
        assert(!bc::experts::plan_owners(f, many, std::vector<std::string>(many.size(), "gfx1100"),
                                         std::vector<uint64_t>(many.size(), 4 * e), &map, &why));
    }
    fs::remove_all(root);
    std::printf("ok\n");
    return 0;
}

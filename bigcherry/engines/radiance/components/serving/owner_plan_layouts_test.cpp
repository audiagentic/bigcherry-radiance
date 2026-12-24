// The owner plan alone (plan_owner_map, what the P1 producer reads) against the owner map and helper settings of the full manifest
// (build_manifest), for EVERY layout the release ships (engines/radiance/configs/*.yaml, through the generated presets) on the
// card-free four-card host. They must agree byte for byte; a layout the full path refuses must be refused by the plan alone too.
#include "manifest_writer.h"
#include "test_manifest_fixture.h"
#include "test_native_session_fixture.h"
#include "v2/manifest.h"

#include <algorithm>
#include <cstdio>
#include <iostream>

namespace fs = std::filesystem;
namespace sv = bc::serving;
using sv::Json;

static void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "owner plan layouts FAIL: " << what << "\n";
        std::exit(1);
    }
}

// A complete live-placement record (readings of one Flash-Next policy run; effect, lane and drift values synthetic) under
// the identity a start computes for `spec`, as a store file.
static void write_record(const fs::path& file, const Json& spec) {
    const Json identity = sv::policy_identity(spec);
    const auto cards = [](const Json& list) {
        std::string out;
        for (const Json& c : list) out += (out.empty() ? "{arch = " : ", {arch = ") + c.at("arch").dump() + "}";
        return "[" + out + "]";
    };
    std::ofstream(file) << "schema_version = 1\n[[live_policy_record]]\nkind = \"radiance.live_policy\"\n"
        "layout = \"flashnext-4gpu\"\nobjective = \"balanced\"\nseeded = \"2026-11-05\"\nevidence = \"test record\"\n"
        "identity.model = " << identity.at("model").dump() << "\nidentity.engine_cards = " << cards(identity.at("engine_cards")) <<
        "\nidentity.helper_cards = " << cards(identity.at("helper_cards")) << "\n"
        "measured_under.histogram_period_s = 1\nmeasured_under.power_profile = \"stock\"\n"
        "costs.txn_p50_ns = 1770000000\ncosts.txn_p95_ns = 2720000000\ncosts.copy_bytes_per_s = 160000000\n"
        "costs.lane_lost_ns = 100000000\ncosts.abort_quiescent_ns = 1500000000\npriors.heat_gap_max_ns = 5040000000\n"
        "priors.heat_watermarked = 0\npriors.hot_set_k = 5931\npriors.marginal_error_ppm = 23000\n"
        "priors.marginal_observations = 3\npriors.drift_half_life_observations = 59000000\n"
        "priors.observation_rate_per_s = 10000000\npriors.tail_share_gain_ppm = 45000\n"
        "priors.tail_lane_service_ns_per_s = 750000000\npriors.tail_lane_row_ns = 22222222\npriors.effect_rows_per_s = 64\n"
        "priors.effect_noise_max_ns = 2500000\npriors.effect_row_noise_ns = 1550000\n"
        "priors.effect_window_noise_ladder = [[8, 80000], [16, 40000], [32, 16000], [64, 10000], [128, 8000]]\n";
}

int main() {
    std::string name = (fs::temp_directory_path() / "bc-owner-plan-XXXXXX").string();
    check(::mkdtemp(name.data()) != nullptr, "scratch directory");
    const fs::path host = fs::canonical(name);
    bc::test::write_fake_host(host);
    const fs::path home = host / "runtime-home";
    fs::create_directories(home);
    const Json facts = sv::detect(host);

    std::vector<std::string> layouts;
    for (const auto& entry : fs::directory_iterator(BC_CONFIGS_DIR))
        if (entry.path().extension() == ".yaml") layouts.push_back(entry.path().stem().string());
    std::sort(layouts.begin(), layouts.end());
    check(!layouts.empty(), "the release ships layouts");

    const fs::path heat = host / "writer.hot-first";
    // 128 histogram columns as the fixture heat file has, by the layout's own fixture experts
    const auto write_heat = [&](uint32_t experts) {
        std::vector<uint32_t> counts(128 * experts, 0);
        for (uint32_t l = 0; l < 4; ++l)
            for (uint32_t e = 0; e < experts; ++e) counts[l * experts + e] = (e * 7 + l * 3) % 16 + 1;
        std::ofstream(heat, std::ios::binary)
            .write(reinterpret_cast<const char*>(counts.data()), static_cast<std::streamsize>(counts.size() * sizeof counts[0]));
    };
    size_t compared = 0, refused = 0, helpers_seen = 0;
    // A layout that states an explicit whole-expert split names its model's expert count (the counts sum to it): the fixture model of that layout has
    // as many routed experts as the split's sum, so the same split is validated and planned as shipped, with no count typed here.
    const auto fixture_experts = [&](const std::string& layout) {
        std::ifstream in(fs::path(BC_CONFIGS_DIR) / (layout + ".yaml"));
        std::string line;
        while (std::getline(in, line)) {
            const size_t at = line.find("expert-split:");
            if (at == std::string::npos || line.find('#') < at) continue;
            uint32_t sum = 0;
            for (const char* p = line.c_str() + at + 13; *p; ++p)
                if (*p >= '0' && *p <= '9') {
                    char* end = nullptr;
                    sum += static_cast<uint32_t>(std::strtoul(p, &end, 10));
                    p = end - 1;
                }
            return sum;
        }
        return uint32_t{16};   // the fixture model's own count
    };
    for (const std::string& layout : layouts) {
        const uint32_t experts = fixture_experts(layout);
        bc::test::write_rad(host / "model.rad", 4, experts, 128, 128, {});
        write_heat(experts);
        check(sv::fixture::has_preset(layout), layout + ": a generated preset exists for every shipped YAML");
        const auto resolve_with = [&](bool helpers_outside_session) {
            sv::Options options;
            options.sys_root = host;
            options.model_root = host;
            options.sets = {"engine.model=" + Json((host / "model.rad").string()).dump(),
                            "engine.radiance_home=" + Json(home.string()).dump()};
            if (helpers_outside_session)   // a layout with helpers names its heat and histogram files, as a real start does
                options.sets.insert(options.sets.end(), {"handoff.heat=" + Json(heat.string()).dump(),
                                                         "handoff.histogram=" + Json((host / "vram-histogram").string()).dump()});
            sv::fixture::use(options, layout, fs::path(BC_CONFIGS_DIR));   // the generated preset of this shipped YAML
            return sv::resolve(options, facts);
        };
        sv::ManifestInputs inputs;
        std::string why_resolve;
        try {
            try {
                inputs.resolved = resolve_with(false);
            } catch (const std::exception& e) {
                if (std::string(e.what()).find("handoff.histogram") == std::string::npos) throw;
                inputs.resolved = resolve_with(true);
            }
        } catch (const std::exception& e) {
            why_resolve = e.what();
        }
        if (!why_resolve.empty()) {   // the layout does not fit this host: the same refusal on both paths is not testable here
            std::printf("owner-plan %-36s not resolvable on the test host: %s\n", layout.c_str(), why_resolve.substr(0, 90).c_str());
            ++refused;
            continue;
        }
        inputs.native_config = sv::NativeConfigSnapshot::read(fs::path(BC_CONFIGS_DIR) / (layout + ".yaml"), host);
        inputs.profile = "production";
        inputs.instance_id = "11111111-1111-4111-8111-111111111111";
        inputs.producer_sha256 = std::string(64, 'a');
        inputs.s10.power_profile = inputs.s10.power_rules.name = "observe-only";
        inputs.s10.now_unix_s = 1800000000;
        inputs.s10.calibration_records = Json::array();

        std::string full_error, plan_error;
        std::optional<sv::BuiltManifest> full;
        std::optional<sv::OwnerPlan> plan;
        try { full = sv::build_manifest(inputs); } catch (const std::exception& e) { full_error = e.what(); }
        try { plan = sv::plan_owner_map(inputs); } catch (const std::exception& e) { plan_error = e.what(); }
        if (!full) {
            std::printf("owner-plan %-36s full manifest refused: %s\n", layout.c_str(), full_error.substr(0, 90).c_str());
            ++refused;
            continue;
        }
        check(plan.has_value(), layout + ": the full manifest builds but the plan alone refuses: " + plan_error);
        const Json& want = full->document.at("spec").at("plan").at("owner_map");
        check(plan->owner_map.dump() == want.dump(), layout + ": owner map differs from the full manifest's");
        const auto back = sv::v2::read_manifest(full->text, "owner plan layouts", sv::v2::PlanUse::measuring);
        check(back.ok(), layout + ": the built manifest reads back");
        const size_t n = full->document.at("spec").at("processes").at("helpers").size();
        check(plan->helper_settings.size() == n, layout + ": one effective setting per helper");
        for (size_t i = 0; i < n; ++i) {
            const auto& got = plan->helper_settings[i];
            const auto exp = sv::v2::effective_helper_settings(back.value(), i);
            check(got.lanes.small_lanes == exp.lanes.small_lanes && got.runtime.power_save == exp.runtime.power_save,
                  layout + ": helper " + std::to_string(i) + " settings differ");
        }
        helpers_seen += n;
        // RUM57: the manifest a production start writes with a matching record in the store carries live_policy only when
        // handoff.live_moves is on.
        if (layout == "flashnext-4gpu") {
            const fs::path store = host / "live-policy-calibration.toml";
            write_record(store, full->document.at("spec"));
            sv::ManifestInputs measured = inputs;
            bc::test::set_measured_manifest_fixture(measured, *full, facts);
            // the writer also asks for the receipt parts the fixture leaves to the session
            const fs::path binary = host / "radiance-test-binary";
            std::ofstream(binary) << "matched engine fixture\n";
            measured.engine_binary = binary;
            measured.measured->plan.owner.emplace();
            measured.measured->plan.key = sv::plan_key(measured.measured->key_inputs);
            // the fixture's stand-in worker footprint is not what this checks: the helpers keep their whole budget
            for (auto& card : measured.s10.p1_record["resource_inputs"]["helper_footprints"])
                for (const char* part : {"lanes_bytes", "pointer_banks_bytes", "slot_map_bytes", "incoming_slot_bytes", "total_bytes"})
                    card[part] = 0;
            measured.calibration_cache = store;
            const auto placement = [&](const char* moves) {
                measured.resolved.values["handoff"]["live_moves"] = moves;
                return sv::build_manifest(measured).document.at("spec").at("handoff").at("placement");
            };
            check(!placement("off").contains("live_policy"), "live moves off: a matching record must not be applied");
            check(placement("on").contains("live_policy"), "live moves on: the matching record is applied");
        }
        std::printf("owner-plan %-36s identical (%zu helpers)\n", layout.c_str(), n);
        ++compared;
    }
    std::printf("owner-plan layouts: %zu shipped, %zu compared identical, %zu not buildable on the test host (%zu helpers compared)\n",
                layouts.size(), compared, refused, helpers_seen);
    check(compared == layouts.size() && refused == 0, "every shipped layout was built and compared (a layout this host cannot build would hide a gap)");
    fs::remove_all(host);
    return 0;
}

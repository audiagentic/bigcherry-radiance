#include "admission.h"

#include <nlohmann/json.hpp>

#ifdef NDEBUG
#undef NDEBUG  // Keep this test's assertions live in RelWithDebInfo builds.
#endif
#include <cassert>
#include <cstdint>
#include <string>

namespace v2 = bc::serving::v2;
using Json = nlohmann::json;

constexpr int64_t MiB = 1024 * 1024;
constexpr const char* kBdf = "0000:09:00.0";

void check_wire(const v2::ConfigError& error, const char* reason, const char* resource,
                int64_t expected_shortfall, bool gpu) {
    assert(error.code == v2::ConfigErrorCode::admission_refused);
    assert(v2::exit_code_of(error) == 4);
    assert(error.room_refusal);
    const v2::RoomRefusal& r = *error.room_refusal;
    Json j = Json::parse(v2::room_refusal_json(r));
    assert(j.size() == 13);
    assert(j.at("schema_version") == 1);
    assert(j.at("kind") == "serving_admission_refusal");
    assert(j.at("phase") == "before_weights");
    assert(j.at("reason_code") == reason);
    assert(j.at("resource") == resource);
    assert(j.at("shortfall_bytes") == expected_shortfall);
    assert(j.at("required_bytes").get<int64_t>() -
               j.at("available_bytes").get<int64_t>() == expected_shortfall);
    assert(j.at("required_bytes").get<int64_t>() ==
               j.at("allocations_still_to_come_bytes").get<int64_t>() +
                   j.at("headroom_bytes").get<int64_t>());
    int64_t terms = 0;
    for (auto it = j.at("component_breakdown").begin(); it != j.at("component_breakdown").end(); ++it)
        terms += it.value().get<int64_t>();
    assert(terms == j.at("allocations_still_to_come_bytes").get<int64_t>());
    if (gpu) {
        assert(j.at("device_bdf") == kBdf);
        assert(j.at("may_change") == Json::array({"gpu_elastic_kv"}));
    } else {
        assert(j.at("device_bdf").is_null());
    }
    // Human text and generic error JSON are rendered from precisely this struct.
    const std::string human = v2::render_human("radiance", error);
    assert(human.find(std::to_string(expected_shortfall)) != std::string::npos);
    assert(human.find(resource) != std::string::npos);
    assert(Json::parse(v2::render_json(error)).at("admission_refusal") == j);
}

int main() {
    {
        // RSC69 B2: the R9700 holds twice as many experts as either XTX.
        const auto gib = [](double n) { return static_cast<int64_t>(n * 1024 * MiB); };
        const v2::RankPoolInput xtx{gib(20.64), gib(2.42), gib(7.62), gib(0.11), gib(6.02)};
        const v2::RankPoolInput r9700{gib(28.59), gib(2.38), gib(15.23), gib(0.11), gib(1.03)};
        constexpr int64_t one = 6455033856;
        const auto fit = v2::refit_rank_pools({xtx, xtx, r9700}, 0, one, one, one, 0);
        assert(fit && fit.value().size() == 3);
        assert(fit.value()[0].kv_bytes == one && fit.value()[0].kv_mib == 6156);
        assert(fit.value()[1].kv_mib == 6156 && fit.value()[2].kv_mib == 6156);
        // Nominal cache ceilings can be below a full session.
        auto low_ceiling = xtx;
        low_ceiling.cache_ceiling = one - MiB;
        const auto preserved = v2::refit_rank_pools({low_ceiling, r9700}, 0, one, one - MiB, one - MiB, 0);
        assert(preserved && preserved.value()[0].kv_bytes == one);
        auto no_cache = r9700;
        no_cache.claimable = 18147 * MiB;
        no_cache.cache_ceiling = 0;
        auto experts_only = v2::refit_rank_pools({no_cache, xtx, xtx}, 0, one, one, one, 0);
        assert(experts_only && experts_only.value()[0].kv_mib == 1 && experts_only.value()[1].kv_mib == 6156);
        --no_cache.claimable;
        assert(!v2::refit_rank_pools({no_cache, xtx}, 0, one, one, one, 0));
        assert(fit.value()[0].weights_mib == 10394 && fit.value()[2].weights_mib == 18146);
        const int64_t session = 5 * MiB + MiB / 2;
        v2::RankPoolInput stream{10 * MiB + 9 * MiB / 10, MiB, 4 * MiB, 0, 8 * MiB, false};
        const auto rounded = v2::refit_rank_pools({stream}, 0, session, session, 8 * MiB, 0);
        assert(rounded && rounded.value()[0].kv_bytes >= session);
        assert(rounded.value()[0].kv_mib == 6 && rounded.value()[0].weights_mib == 4);
        const auto streaming = stream;
        stream.all_resident = true;
        const auto fixed = v2::refit_rank_pools({stream}, 0, session, session, 8 * MiB, 0);
        assert(fixed && fixed.value()[0].weights_mib == 5 && fixed.value()[0].kv_mib == 5);
        const auto limited = v2::refit_rank_pools({streaming, stream}, 0, session, session, 8 * MiB, 0);
        assert(limited && limited.value()[0].weights_mib == 5 && limited.value()[0].kv_mib == 5);
        auto tighter = xtx;
        tighter.claimable = (10394 + 5500) * MiB - 1;
        const auto reduced = v2::refit_rank_pools({r9700, tighter, xtx}, 0, one, one, one, 0);
        assert(reduced);
        assert(reduced.value()[0].kv_mib == 5499 && reduced.value()[1].kv_mib == 5499 &&
               reduced.value()[2].kv_mib == 5499);
        tighter.claimable = 10393 * MiB;
        assert(!v2::refit_rank_pools({r9700, tighter}, 0, one, one, one, 0));
        assert(!v2::refit_rank_pools({}, 0, one, one, one, 0));
    }
    {
        constexpr int64_t floor = 54010966016LL, claimable = 27029782528LL + 332 * MiB;
        const auto fit = [&](int64_t bytes) {
            return v2::refit_serving_pools(claimable, 0, 0, 0, bytes, 332 * MiB, 332 * MiB, 332 * MiB, 0);
        };
        assert(!fit(floor));  // serving check uses the original floor
        for (int64_t seed : {0, 1, 9216}) {
            const int64_t configured = floor + (9216 - seed) * MiB;
            const auto trial = v2::measurement_pool(seed, claimable, 0, 0, 332 * MiB, configured, 2 * MiB);
            assert(trial.pool_mib > seed && fit(trial.floor_bytes));
            assert(trial.floor_bytes + (trial.pool_mib - seed) * MiB == configured + 4 * MiB);
        }
        assert(v2::measurement_pool(0, claimable, 0, 0, 332 * MiB, 0, 1).pool_mib == 0);
        assert(v2::measurement_pool(1, claimable, claimable, 0, MiB, floor, 1).pool_mib == 1);
        assert(v2::measurement_pool(1, claimable, 0, 0, MiB, floor, INT64_MAX).pool_mib == 1);
    }
    {
        // RSC55 5c, one card: a session of 3.70 GiB that does not fit beside the experts. Before, the pool stayed and
        // the refit refused the floor; now what is left after a minimal floor is set aside and the pool takes the rest.
        constexpr int64_t claimable = 7200 * MiB, statics = 3451 * MiB, stage = 776 * MiB, one = 3789 * MiB,
                          floor = 6359 * MiB, unit = 3 * MiB;
        const auto fit = [&](int64_t bytes) {
            return v2::refit_serving_pools(claimable, statics, bytes, stage, bytes, one, one, one, 0);
        };
        assert(!fit(floor));
        const auto trial = v2::measurement_pool(7208, claimable, statics, stage, one, floor, unit);
        assert(trial.pool_mib > 7208 && trial.floor_bytes >= 2 * unit && fit(trial.floor_bytes));
        assert(trial.floor_bytes + (trial.pool_mib - 7208) * MiB == floor + 2 * unit);
        // a session that leaves 3 MiB, less than the minimal floor, is kept whole as it was: 3 MiB hold 2 of floor
        const auto tight = v2::measurement_pool(7208, statics + stage + one + 3 * MiB, statics, stage, one, floor, unit);
        assert(tight.floor_bytes == 2 * MiB && tight.pool_mib == 7208 + (floor - 2 * MiB + 2 * unit) / MiB);
        // the weights and the minimal floor alone do not fit: nothing is set aside and the pool stays
        assert(v2::measurement_pool(7208, statics + stage + 2 * unit, statics, stage, one, floor, unit).pool_mib == 7208);
    }
    v2::EnginePlan expected{};
    expected.vram.statics = 4 * MiB;
    expected.vram.experts = 7 * MiB;
    expected.vram.stage = 2 * MiB;
    expected.vram.expert_floor = 7 * MiB;
    expected.vram.kv_ceiling = 8 * MiB;
    expected.kv_one_session.bytes = 3 * MiB;
    expected.vram.kv_resolved = 3 * MiB;
    expected.vram.claimable = 17 * MiB;
    v2::EnginePlan live = expected;
    const int64_t required = 4 * MiB + 7 * MiB + 2 * MiB + 3 * MiB;
    live.vram.claimable = required - MiB;
    auto refused = v2::check_engine_plan(expected, live, kBdf);
    assert(refused);
    check_wire(*refused, "gpu_room", "vram", MiB, true);
    Json components = Json::parse(v2::room_refusal_json(*refused->room_refusal)).at("component_breakdown");
    assert(components == Json({{"statics", 4 * MiB}, {"experts", 7 * MiB},
                               {"stage", 2 * MiB}, {"kv", 3 * MiB}}));

    // A resolved pool that does not fit is the same GPU refusal.
    live.vram.claimable = required;
    live.vram.kv_resolved = 3 * MiB + MiB;
    refused = v2::check_engine_plan(expected, live, kBdf);
    assert(refused);
    check_wire(*refused, "gpu_room", "vram", MiB, true);

    // The expert floor is this start's, not a pinned value: one that rose (another expert ranking) is admitted where
    // the experts, staging and KV still fit, and refused, not served short, where they do not or the experts are under it.
    {
        auto risen = expected;
        risen.vram.expert_floor = risen.vram.experts = 8 * MiB;
        risen.vram.claimable = required + MiB;
        assert(!v2::check_engine_plan(expected, risen, kBdf));
        risen.vram.claimable = required;   // no room for the extra expert beside the same KV pool
        auto short_room = v2::check_engine_plan(expected, risen, kBdf);
        assert(short_room);
        check_wire(*short_room, "gpu_room", "vram", MiB, true);
        risen.vram.claimable = required + MiB;
        risen.vram.experts = 7 * MiB;   // under the floor
        assert(v2::check_engine_plan(expected, risen, kBdf));
        // The pool the engine refitted to keep the floor: smaller than planned is admitted, also below one full session
        // (reported, not refused; RSC17). The ceiling and the card's plane move with the ranking and are not compared.
        auto planned = expected;
        planned.vram.kv_resolved = 5 * MiB;
        auto refit = planned;
        refit.vram.expert_floor = refit.vram.experts = 8 * MiB;
        refit.vram.expert_ceiling += MiB;
        refit.vram.kv_resolved = 4 * MiB;
        refit.vram.claimable = required + 2 * MiB;
        assert(!v2::check_engine_plan(planned, refit, kBdf));
        refit.vram.kv_resolved = 2 * MiB;
        assert(!v2::check_engine_plan(planned, refit, kBdf));
    }

    // NCK27: under the floor is admitted only with no host pool on several cards, where the engine proves each rank after
    // the split; one card, or any host pool, keeps the floor.
    {
        auto two = expected;
        two.vram.cards.resize(2);   // two alike cards
        two.vram.claimable = required;
        two.host_pool_mib = 0;
        auto under = two;
        under.vram.experts = 6 * MiB;
        assert(!v2::check_engine_plan(two, under, kBdf));
        auto pooled = two;
        pooled.host_pool_mib = 1;
        auto pooled_under = under;
        pooled_under.host_pool_mib = 1;
        assert(v2::check_engine_plan(pooled, pooled_under, kBdf));
        auto one = two;
        one.vram.cards.resize(1);
        auto one_under = one;
        one_under.vram.experts = 6 * MiB;
        assert(v2::check_engine_plan(one, one_under, kBdf));
    }

    // No authoritative BDF: offline tests can inspect the config error, but
    // must not manufacture a retryable S11 wire result.
    refused = v2::check_engine_plan(expected, live);
    assert(refused && !refused->room_refusal);

    // The pool holds an unowned expert only where the card cannot: room is claimable minus statics, staging and the
    // preferred KV (one full session, or the calibrated backing, whichever is more).
    {
        auto card = expected;
        card.vram.claimable = 100 * MiB;
        card.vram.statics = 10 * MiB;
        card.vram.stage = 5 * MiB;
        card.vram.kv_ceiling = 40 * MiB;
        card.kv_one_session.bytes = 5 * MiB;
        card.vram.expert_ceiling = 60 * MiB;   // room: 100 - 10 - 5 - 5 = 80
        constexpr int64_t unowned = 60 * MiB;
        assert(v2::unowned_experts_beyond_vram(card, unowned, 1, 0) == 0);
        // The calibrated backing raises the KV the experts leave room for: 50% of 40 = 20 -> room 65, still holds 60.
        assert(v2::unowned_experts_beyond_vram(card, unowned, 1, 500000) == 0);
        // 80% backing = 32 -> room 53 < 60: the card cannot hold them, the pool sizes as before.
        assert(v2::unowned_experts_beyond_vram(card, unowned, 1, 800000) == unowned);
        // An expert plane larger than the unowned count still has to fit.
        card.vram.expert_ceiling = 90 * MiB;
        assert(v2::unowned_experts_beyond_vram(card, unowned, 1, 0) == unowned);
        // Helpers hold most experts: the engine card's ceiling is every expert, which it cannot hold -> unchanged.
        card.vram.expert_ceiling = 400 * MiB;
        assert(v2::unowned_experts_beyond_vram(card, 7 * MiB, 1, 0) == 7 * MiB);
        // Unmeasured or out-of-range terms never invent room.
        card.vram.expert_ceiling = 60 * MiB;
        assert(v2::unowned_experts_beyond_vram(card, unowned, 1, 1000000) == unowned);
        assert(v2::unowned_experts_beyond_vram(card, unowned, 0, 0) == unowned);
        card.vram.statics = 200 * MiB;
        assert(v2::unowned_experts_beyond_vram(card, unowned, 1, 0) == unowned);
    }

    // The calibrated backing fraction applies when the engine allocates its
    // pools, not merely after it has committed a one-session GPU KV pool.
    // A measuring start and a serving start must derive the same floor from
    // the selected calibration, including when experts are already at floor.
    {
        constexpr int64_t calibrated_ppm = 600000;  // selected seed in the manifest fixture
        auto backed = expected;
        backed.vram.claimable = backed.vram.statics + backed.vram.experts +
                                backed.vram.stage + 6 * MiB;
        backed.vram.kv = backed.kv_one_session.bytes;
        backed.vram.kv_resolved = backed.vram.kv;
        const auto fitted_backing = v2::refit_serving_pools(
            backed.vram.claimable, backed.vram.statics, backed.vram.experts,
            backed.vram.stage, backed.vram.expert_floor, backed.vram.kv,
            backed.kv_one_session.bytes, backed.vram.kv_ceiling, calibrated_ppm);
        assert(fitted_backing);
        assert(fitted_backing.value().kv_bytes >=
               v2::kv_preferred(backed.vram.kv_ceiling,
                               backed.kv_one_session.bytes, calibrated_ppm));
        assert(fitted_backing.value().experts_bytes == backed.vram.experts);
        assert((fitted_backing.value().weights_mib +
                fitted_backing.value().kv_mib) * MiB +
                backed.vram.stage <= backed.vram.claimable);
        backed.vram.experts = fitted_backing.value().experts_bytes;
        backed.vram.kv = fitted_backing.value().kv_bytes;
        backed.vram.kv_resolved = fitted_backing.value().kv_mib * MiB;
        assert(!v2::check_engine_plan(backed, backed, kBdf));
        // Preserve the expert ownership floor, rather than silently reducing
        // its resident set to reach a KV preference the card cannot hold: the
        // cache takes what is left, here below one full-length session.
        const auto short_card = v2::refit_serving_pools(
            backed.vram.claimable - 4 * MiB, backed.vram.statics,
            backed.vram.experts, backed.vram.stage, backed.vram.expert_floor,
            3 * MiB, backed.kv_one_session.bytes, backed.vram.kv_ceiling,
            calibrated_ppm);
        assert(short_card);
        assert(short_card.value().experts_bytes == backed.vram.experts);
        assert(short_card.value().kv_bytes == 2 * MiB);
        assert(short_card.value().kv_bytes < backed.kv_one_session.bytes);
        // One session larger than the card (--max-model-len past the pool): the
        // engine's split takes the experts below their floor; the refit gives
        // the floor back and the cache keeps the rest.
        const auto oversize = v2::refit_serving_pools(
            backed.vram.claimable, backed.vram.statics, 0, 0,
            backed.vram.expert_floor, 8 * MiB, 100 * MiB, 800 * MiB, 0);
        assert(oversize);
        assert(oversize.value().experts_bytes == backed.vram.expert_floor);
        assert(oversize.value().kv_bytes ==
               backed.vram.claimable - backed.vram.statics - backed.vram.expert_floor);
        // Statics, expert floor and staging that do not fit stay refused.
        const auto impossible = v2::refit_serving_pools(
            backed.vram.statics + backed.vram.expert_floor + backed.vram.stage - MiB,
            backed.vram.statics, backed.vram.experts, backed.vram.stage,
            backed.vram.expert_floor, 3 * MiB, backed.kv_one_session.bytes,
            backed.vram.kv_ceiling, calibrated_ppm);
        assert(!impossible &&
               impossible.error().code == v2::ConfigErrorCode::admission_refused);
    }

    // Host/pinned memory near miss: required = exact measured components +
    // measured headroom, not a guessed reserve or a coarse MiB threshold.
    const int64_t pool = 8 * MiB;
    const int64_t embedding = 2 * MiB;
    refused = v2::check_host_room("host_pool", pool + embedding - MiB, 0,
                                  {{"host_pool", pool}, {"embedding", embedding}});
    assert(refused);
    check_wire(*refused, "pin_room", "host_pool", MiB, false);
    assert(refused->room_refusal->may_change == std::vector<std::string>({"host_kv"}));

    refused = v2::check_host_room("host_ram", 12 * MiB - MiB, 2 * MiB,
                                  {{"host_pool", 7 * MiB}, {"ngram", 3 * MiB}});
    assert(refused);
    check_wire(*refused, "host_room", "host_ram", MiB, false);

    // Fits exactly, invalid figures and absent components are not refusals.
    assert(!v2::check_host_room("host_pool", pool + embedding, 0,
                                {{"host_pool", pool}, {"embedding", embedding}}));
    auto invalid = v2::check_host_room("host_pool", -1, 0, {{"host_pool", pool}});
    assert(invalid && invalid->code == v2::ConfigErrorCode::invalid_value &&
           v2::exit_code_of(*invalid) == 2 && !invalid->room_refusal);
    invalid = v2::check_host_room("host_ram", 0, 1, {});
    assert(invalid && invalid->code == v2::ConfigErrorCode::invalid_value);
    // RUM05: the R9700 measured KV ceiling (347090944) was 1036288 bytes
    // smaller than the engine's own one-session KV size (348127232).
    // A resolved KV of one session beside every expert does not fit the card;
    // the refit pays for it from the experts.
    v2::EnginePlan r9700 = expected;
    r9700.vram.statics = 5800083456LL;
    r9700.vram.experts = 26852414456LL;
    r9700.vram.expert_floor = 0;
    r9700.vram.stage = 0;
    r9700.vram.kv_ceiling = 347090944LL;
    r9700.vram.kv_resolved = 348127232LL;
    r9700.kv_one_session.bytes = 348127232LL;
    r9700.vram.claimable = 32999588856LL;
    refused = v2::check_engine_plan(r9700, r9700, kBdf);
    assert(refused && refused->room_refusal);
    check_wire(*refused, "gpu_room", "vram", 1036288LL, true);
    // Spending exactly the one-session shortfall from the *elastic expert*
    // share admits at the boundary, with no hand-picked VRAM allowance.
    const auto fitted = v2::refit_serving_pools(
        r9700.vram.claimable, r9700.vram.statics, r9700.vram.experts,
        r9700.vram.stage, r9700.vram.expert_floor, r9700.vram.kv_ceiling,
        r9700.kv_one_session.bytes, r9700.vram.kv_ceiling, 0);
    assert(fitted);
    assert(fitted.value().experts_bytes < r9700.vram.experts);
    assert(fitted.value().kv_bytes >= r9700.kv_one_session.bytes);
    assert(fitted.value().weights_mib * MiB + fitted.value().kv_mib * MiB
               <= r9700.vram.claimable);
    assert(fitted.value().experts_bytes >= r9700.vram.expert_floor);
    const int64_t exact_pool_bytes =
        (fitted.value().weights_mib + fitted.value().kv_mib) * MiB;
    const auto exact = v2::refit_serving_pools(
        exact_pool_bytes, r9700.vram.statics, fitted.value().experts_bytes,
        0, fitted.value().experts_bytes, r9700.vram.kv_ceiling,
        r9700.kv_one_session.bytes, r9700.vram.kv_ceiling, 0);
    assert(exact);
    const auto one_byte_short = v2::refit_serving_pools(
        exact_pool_bytes - 1, r9700.vram.statics, fitted.value().experts_bytes,
        0, fitted.value().experts_bytes, r9700.vram.kv_ceiling,
        r9700.kv_one_session.bytes, r9700.vram.kv_ceiling, 0);
    // One byte short takes the cache below one session; the expert floor holds.
    assert(one_byte_short);
    assert(one_byte_short.value().experts_bytes == fitted.value().experts_bytes);
    assert(one_byte_short.value().kv_bytes < r9700.kv_one_session.bytes);
    assert((one_byte_short.value().weights_mib + one_byte_short.value().kv_mib) * MiB
               <= exact_pool_bytes - 1);
    // An otherwise admissible split can miss the exact MiB boundary only
    // because weights and KV are rounded independently. Keep the available
    // KV backing, rather than dropping to the minimum one-session allowance.
    const int64_t rounded_statics = 10 * MiB;
    const int64_t rounded_experts = 3 * MiB + MiB / 2;
    const int64_t rounded_kv = 20 * MiB + MiB / 2;
    const int64_t rounded_stage = MiB;
    const int64_t rounded_claimable =
        rounded_statics + rounded_experts + rounded_kv + rounded_stage + MiB / 2;
    const auto rounded = v2::refit_serving_pools(
        rounded_claimable, rounded_statics, rounded_experts,
        rounded_stage, rounded_experts, rounded_kv,
        rounded_kv / 2, rounded_kv, 0);
    assert(rounded);
    assert(rounded.value().experts_bytes == rounded_experts);
    assert(rounded.value().kv_mib == rounded_kv / MiB);
    assert(rounded.value().kv_bytes == rounded_kv / MiB * MiB);
    assert((rounded.value().weights_mib + rounded.value().kv_mib) * MiB +
               rounded_stage <= rounded_claimable);

    // Repeat the owner/engine admission using the exact refitted split.
    // A changed live free-VRAM sample is allowed to change only elastic
    // experts; the same full-session KV and fixed terms must still pass.
    v2::EnginePlan planned = r9700;
    planned.vram.experts = fitted.value().experts_bytes;
    planned.vram.kv = fitted.value().kv_bytes;
    planned.vram.kv_resolved = fitted.value().kv_mib * MiB;
    assert(!v2::check_engine_plan(planned, planned, kBdf));
    auto drifting = planned;
    drifting.vram.claimable -= 1;
    auto live_fit = v2::refit_serving_pools(
        drifting.vram.claimable, drifting.vram.statics, drifting.vram.experts,
        drifting.vram.stage, drifting.vram.expert_floor, drifting.vram.kv,
        drifting.kv_one_session.bytes, drifting.vram.kv_ceiling, 0);
    assert(live_fit);
    drifting.vram.experts = live_fit.value().experts_bytes;
    drifting.vram.kv = live_fit.value().kv_bytes;
    drifting.vram.kv_resolved = live_fit.value().kv_mib * MiB;
    assert(!v2::check_engine_plan(planned, drifting, kBdf));
    r9700.vram.experts -= 1036288LL;
    assert(!v2::check_engine_plan(r9700, r9700, kBdf));
    r9700.vram.claimable -= 1;
    refused = v2::check_engine_plan(r9700, r9700, kBdf);
    assert(refused && refused->room_refusal);
    check_wire(*refused, "gpu_room", "vram", 1, true);
    return 0;
}

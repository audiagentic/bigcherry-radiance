#include "worker_policy_calibration.h"
#include <cassert>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
#include <string>
#include <vector>

using namespace r3::policy;

int main() {
    // A calibration report line ends in a real newline and carries no backslash-n text: the launcher anchors its record search
    // at the start of a line, so a waiting line that ran into the next report hid a complete record for 80 minutes.
    {
        const std::string line = calibration_report_line("calibration waiting: drift_window (x)");
        assert(line.size() > 1 && line.back() == '\n');
        assert(line.find("\\n") == std::string::npos);
        const std::string joined = line + "RHP16_CALIBRATION_JSON {}\n";
        assert(joined.find("\nRHP16_CALIBRATION_JSON ") != std::string::npos);
    }
    // Use the hook's actual ring capacity and accepted source observations.
    DriftTracker drift(1, 4);
    Measured m;
    m.drift_capacity = drift.capacity();
    for (uint64_t obs = 1; obs <= 3; ++obs) {
        drift.add({double(5 - obs), double(obs)}, obs * 10);
        m.drift_intervals = drift.intervals();
        if (obs > 1) m.delta_gap_ns.add(1000000000.0);
        assert(!calibration_settled(m));
    }
    drift.add({1, 4}, 40);
    m.drift_intervals = drift.intervals();
    m.drift_horizon_observations = drift.horizon_observations();
    m.drift_half_life_observations = drift.half_life_observations();
    m.delta_gap_ns.add(1000000000.0);
    // Heat horizon alone is not convergence: a move and independent quiet
    // timing series must also be observed.
    assert(!calibration_settled(m));
    // Cost series carry the rank resolution of the quantile the record reports from them, computed from that quantile (never typed).
    const size_t high_n=Series::resolution(CalibrationQuantile::high,64), median_n=Series::resolution(CalibrationQuantile::median,64);
    assert(high_n && median_n && high_n<=64 && median_n<=high_n); // both quantiles resolve within the retention
    assert(high_n==20 && median_n==2); // the derived values for 0.95 and 0.5: 1/(1-q), by the nearest-rank rule
    const auto fill_cost=[&](Measured& x) {
        for(size_t i=0;i<high_n;++i) {x.transaction_ns.add(10.0+double(i));x.lane_lost_ns.add(100.0);}
        for(size_t i=0;i<median_n;++i)x.slowest_helper_copy_bps.add(1000000.0);
    };
    fill_cost(m);
    m.tail.gain_ppm.add(1000.0);
    m.tail_lane_service_ns_per_s.add(200000000.0);
    m.tail_lane_row_ns.add(1250.0);
    m.hot_set_k = 2;
    m.marginal_error = 0.025;
    m.marginal_observations = 40;
    m.observation_rate_per_s = 10.0;

    // RHP19: serialized helper progress carries the exact retained ring,
    // accepted delta gap and observation-space horizon for the launcher.
    {
        const auto progress=calibration_drift_progress(m);
        assert(progress.at("capacity")==4);
        assert(progress.at("intervals")==4);
        assert(progress.at("horizon_observations")==30);
        assert(progress.at("observation_rate_per_s")==10);
        assert(progress.at("accepted_gap_ns")==1000000000ull);
        assert(progress.at("accepted_heat_deltas")==0);
    }
    // The status line: the record's own measured/absent split, the drift overlap, the transaction counts and the waiting words.
    {
        Measured settled=m;
        settled.drift_overlap_nearest=0.93; settled.drift_overlap_farthest=0.41;
        settled.committed_transactions=3; settled.tail_committed_transactions=2;
        settled.abort_ns.add(5000.0);
        const auto status=calibration_status(settled);
        assert(status.at("measured").contains("txn_p50_ns"));
        assert(!status.at("absent").contains("abort_quiescent_ns"));
        assert(status.at("measured").contains("abort_quiescent_ns"));
        assert(status.at("transactions").at("aborts")==1);
        assert(status.at("transactions").at("committed")==3);
        assert(status.at("drift").at("overlap_nearest")==0.93);
        assert(status.at("drift").at("overlap_farthest")==0.41);
        const auto unsettled=calibration_status(Measured{});
        assert(unsettled.at("measured").empty() || !unsettled.at("measured").contains("txn_p50_ns"));
        assert(unsettled.at("absent").contains("txn_p50_ns"));
        assert(unsettled.at("absent").contains("abort_quiescent_ns"));
        assert(unsettled.at("transactions").at("aborts")==0);
        assert(unsettled.at("waiting").get<std::string>().rfind("calibration waiting: ",0)==0);
    }

    // No input accepted => no watermark measurement or settled record.
    assert(!calibration_settled(m));
    m.accepted_heat_delta(true);
    m.effect_required_quiet_windows=2;
    m.effect.normalized_noise_ns.add(10.0);
    m.effect.normalized_noise_ns.add(-10.0);
    m.effect.quiet_delta_ns.add(5.0);
    m.effect.quiet_comparisons=2;
    m.effect.sampled_rows_per_s=20.0;
    m.effect_cadence_ns=1000000000ull;
    // A too-short published series must not certify calibration.
    m.effect_window_noise_ladder={{5,80000,3},{10,40000,3}};
    assert(!calibration_settled(m));
    const auto short_row=calibration_record(m,
        {std::string(64,'b'),"flashnext-4gpu","balanced"},"2026-11-06");
    assert(short_row.at("absent").at("effect_window_noise_ladder").is_string());
    m.effect_window_noise_ladder.push_back({20,20000,3});
    assert(calibration_settled(m));
    const Measured settled_once = m; // every condition holds: the base of the latch cases below
    assert(m.drift_capacity == 4 && m.drift_horizon_observations == 30);
    // A counter discontinuity clears the horizon; the same cadence must not
    // accidentally certify a reset source.
    drift.add({2, 3}, 1);
    m.drift_intervals = drift.intervals();
    assert(!calibration_settled(m));

    m.drift_intervals = m.drift_capacity;
    m.transaction_ns=Series{64};
    for(size_t i=0;i<high_n;++i)m.transaction_ns.add(i+2<high_n?10.0:30.0); // p50 reads 10 and the 0.95 rank reads 30
    m.hot_set_k = 2;
    m.marginal_error = 0.025;
    m.marginal_observations = 40;
    m.observation_rate_per_s = 10.0;

    const auto row = calibration_record(m, {std::string(64, 'a'), "flashnext-4gpu", "balanced"}, "2026-11-05");
    assert(row.at("measurements").at("txn_p50_ns") == 10);
    assert(row.at("measurements").at("txn_p95_ns") == 30);
    assert(row.at("measurements").at("hot_set_k") == 2);
    assert(row.at("measurements").at("heat_watermarked") == 1);
    Measured mixed = m;
    mixed.accepted_heat_delta(false);
    mixed.accepted_heat_delta(true); // once unwatermarked, always zero
    assert(calibration_record(mixed, {std::string(64, 'd'), "flashnext-4gpu", "balanced"},
                              "2026-11-06").at("measurements").at("heat_watermarked") == 0);
    Measured unobserved = m;
    unobserved.accepted_heat_deltas = 0;
    unobserved.accepted_unwatermarked_heat = false;
    assert(!calibration_settled(unobserved));
    const auto no_heat = calibration_record(unobserved,
        {std::string(64, 'e'), "flashnext-4gpu", "balanced"}, "2026-11-06");
    assert(no_heat.at("absent").at("heat_watermarked") == "no accepted heat deltas");
    assert(row.at("measurements").at("marginal_error_ppm") == 25000);
    assert(row.at("measurements").at("copy_bytes_per_s") == 1000000);
    assert(!row.at("absent").contains("copy_bytes_per_s"));
    assert(row.at("measurements").at("tail_lane_service_ns_per_s") == 200000000);
    assert(row.at("measurements").at("tail_lane_row_ns") == 1250);
    Measured no_requests=m;
    no_requests.tail_lane_row_ns=Series{64};
    assert(!calibration_settled(no_requests));
    const auto missing_request=calibration_record(no_requests,
        {std::string(64, 'c'), "flashnext-4gpu", "balanced"}, "2026-11-06");
    assert(missing_request.at("absent").at("tail_lane_row_ns").is_string());
    assert(!missing_request.at("measurements").contains("tail_lane_row_ns"));
    assert(row.at("measurements").at("lane_lost_ns") == 100);
    assert(row.at("measurements").at("effect_row_noise_ns") == 10);
    assert(row.at("measurements").at("effect_noise_max_ns") == 5);
    assert(row.at("measurements").at("effect_window_noise_ladder").size()==3);
    assert(row.at("measurements").at("effect_window_noise_ladder")[2][0]==20);
    for (const char* removed : {"effect_window_samples", "effect_quiet_windows",
                                "noise_false_revert_rate_ppm", "effect_noise_quantile_ns",
                                "effect_noise_floor_ns"}) {
        assert(!row.at("measurements").contains(removed));
        assert(!row.at("absent").contains(removed));
    }
    // Only the tail quiesce/reopen measurement is missing. The logged
    // condition must be exact, deduplicated, and the structural no-peer
    // path must still emit a partial record after one derived horizon.
    Measured only_lane=m;
    only_lane.lane_lost_ns=Series{64};
    only_lane.committed_transactions=1;
    only_lane.tail_committed_transactions=1;
    const auto missing_lane=calibration_missing_planner(only_lane);
    assert(missing_lane.size()==1 && missing_lane[0].name=="lane_lost_ns");
    CalibrationProgressTimeout planner_watch;
    std::string line;
    const uint64_t watch_start=1000000000ull;
    assert(planner_watch.observe(only_lane,missing_lane,watch_start,false,&line));
    assert(line=="calibration waiting: lane_lost_ns (no tail quiesce/reopen interval yet)");
    assert(!planner_watch.observe(only_lane,missing_lane,watch_start+1,false,&line));
    assert(!calibration_settled(only_lane,true,true));
    const uint64_t wait_gap=uint64_t(std::max({
        only_lane.delta_gap_ns.max(),double(only_lane.effect_cadence_ns),
        double(only_lane.effect_cadence_ns*2)}));
    const uint64_t wait_span=wait_gap*only_lane.drift_capacity;
    assert(!planner_watch.expired(watch_start+1,only_lane,
                                  only_lane.effect_cadence_ns,
                                  only_lane.effect_cadence_ns*2));
    Measured later_large_gap=only_lane;
    later_large_gap.delta_gap_ns.add(double(wait_span*10));
    assert(!planner_watch.expired(watch_start+wait_span-1,later_large_gap,
                                  only_lane.effect_cadence_ns,
                                  only_lane.effect_cadence_ns*2));
    assert(planner_watch.expired(watch_start+wait_span,later_large_gap,
                                 only_lane.effect_cadence_ns,
                                 only_lane.effect_cadence_ns*2));
    const auto partial_lane=calibration_record(only_lane,
        {std::string(64,'f'),"flashnext-4gpu","balanced"},"2026-11-06",
        true,"tail large lane has no peer reference on this layout",true);
    assert(partial_lane.at("absent").size()>=1);
    assert(partial_lane.at("absent").at("lane_lost_ns")==
           "no verified tail-helper quiesce-to-reopen interval");
    assert(!partial_lane.at("measurements").contains("lane_lost_ns"));
    assert(partial_lane.at("measurements").contains("copy_bytes_per_s"));
    assert(partial_lane.at("evidence").get<std::string>().find("partial calibration")!=std::string::npos);

    Measured no_copy=m;
    no_copy.slowest_helper_copy_bps=Series{64};
    const auto absent_copy=calibration_record(no_copy,
        {std::string(64, 'b'), "flashnext-4gpu", "balanced"}, "2026-11-06");
    assert(absent_copy.at("absent").at("copy_bytes_per_s").is_string());
    assert(!absent_copy.at("measurements").contains("copy_bytes_per_s"));
    assert(row.at("absent").at("abort_quiescent_ns") == "none observed");
    assert(row.at("absent").size() + row.at("measurements").size() == 19);

    // The relative peer can remain unpublished indefinitely. Wait for the
    // measured heat-gap horizon, not an arbitrary wall-clock timeout. All
    // non-effect evidence must still be present before emitting the record.
    Measured no_effect=m;
    no_effect.effect=EffectSamples{};
    no_effect.effect_window_noise_ladder.clear();
    no_effect.abort_ns.add(100.0); // every non-effect field now measured
    assert(!calibration_settled(no_effect));
    // Effect-only evidence is bounded even when no publisher becomes active.
    CalibrationProgressTimeout no_publishers;
    std::string effect_line;
    const uint64_t effect_start=1000000000ull;
    assert(no_publishers.observe(no_effect,{},effect_start,true,&effect_line));
    assert(effect_line=="calibration waiting: effect signal (published relative-service windows not converged)");
    assert(!no_publishers.observe(no_effect,{},effect_start+1,true,&effect_line));
    const uint64_t effect_span=uint64_t(CalibrationProgressTimeout::wait_span(
        no_effect,no_effect.effect_cadence_ns,2*no_effect.effect_cadence_ns));
    assert(!no_publishers.effect_expired(effect_start+1,no_effect,
        no_effect.effect_cadence_ns,2*no_effect.effect_cadence_ns));
    Measured later_effect_gap=no_effect;
    later_effect_gap.delta_gap_ns.add(double(effect_span*10));
    assert(!no_publishers.effect_expired(effect_start+effect_span-1,later_effect_gap,
        no_effect.effect_cadence_ns,2*no_effect.effect_cadence_ns));
    assert(no_publishers.effect_expired(effect_start+effect_span,later_effect_gap,
        no_effect.effect_cadence_ns,2*no_effect.effect_cadence_ns));
    assert(calibration_settled(no_effect,true));
    // A long pre-request/helper warm-up must never consume the outage budget.
    EffectSignalTimeout warming;
    const uint64_t start=1000000000ULL;
    const uint64_t gap=uint64_t(no_effect.delta_gap_ns.max());
    const uint64_t age=2*no_effect.effect_cadence_ns;
    const uint64_t period=std::max({gap,no_effect.effect_cadence_ns,age});
    const uint64_t horizon=period*std::max<size_t>(3,no_effect.drift_capacity);
    warming.observe(false,false,start,true);
    assert(!warming.expired(start+100*horizon,no_effect,no_effect.effect_cadence_ns,age));
    warming.observe(true,false,start+100*horizon,true);
    assert(!warming.expired(start+101*horizon-1,no_effect,no_effect.effect_cadence_ns,age));
    assert(warming.expired(start+101*horizon,no_effect,no_effect.effect_cadence_ns,age));
    EffectSignalTimeout unavailable;
    unavailable.observe(true,false,start,true);
    assert(!unavailable.expired(start+horizon-1,no_effect,no_effect.effect_cadence_ns,age));
    assert(!calibration_settled(no_effect,unavailable.expired(
        start+horizon-1,no_effect,no_effect.effect_cadence_ns,age)));
    assert(unavailable.expired(start+horizon,no_effect,no_effect.effect_cadence_ns,age));
    assert(calibration_settled(no_effect,true)); // planner ready; no effect wait
    const auto structural=calibration_record(no_effect,
        {std::string(64,'f'),"flashnext-4gpu","balanced"},"2026-11-06",true,
        "tail large lane has no peer reference on this layout");
    assert(structural.at("absent").at("effect_window_noise_ladder") ==
           "tail large lane has no peer reference on this layout");
    const auto fallback=calibration_record(no_effect,
        {std::string(64,'f'),"flashnext-4gpu","balanced"},"2026-11-06",true);
    for(const char* field : {"effect_rows_per_s","effect_noise_max_ns",
                             "effect_row_noise_ns","effect_window_noise_ladder"}) {
        assert(!fallback.at("measurements").contains(field));
        assert(fallback.at("absent").at(field).get<std::string>().find(
            "relative tail/peer service unavailable")!=std::string::npos);
    }
    // Partial means missing EFFECT ONLY, not discarding independently
    // observed transactions, accepted heat gaps, slowest ACK copy rate, etc.
    const auto& values=fallback.at("measurements");
    assert(values.at("txn_p50_ns")==10 && values.at("txn_p95_ns")==30);
    assert(values.at("copy_bytes_per_s")==1000000);
    assert(values.at("heat_gap_max_ns")==1000000000);
    assert(values.at("heat_watermarked")==1);
    assert(values.at("marginal_error_ppm")==25000);
    assert(values.at("abort_quiescent_ns")==100);
    assert(values.size()==15 && fallback.at("absent").size()==4);
    assert(!fallback.at("absent").contains("heat_gap_max_ns"));
    assert(!fallback.at("absent").contains("copy_bytes_per_s"));
    // Even if old effect data was once collected, an active outage cannot
    // claim it as fresh evidence. A resumed valid series clears the deadline.
    const auto stale=calibration_record(m,
        {std::string(64,'f'),"flashnext-4gpu","balanced"},"2026-11-06",true);
    assert(!stale.at("measurements").contains("effect_window_noise_ladder"));
    unavailable.observe(true,true,start+horizon,true);
    assert(!unavailable.expired(start+2*horizon,no_effect,no_effect.effect_cadence_ns,age));
    unavailable.observe(false,false,start+2*horizon,true);
    assert(!unavailable.expired(start+3*horizon-1,no_effect,no_effect.effect_cadence_ns,age));
    // No heat-gap measurement => no timeout can use a configured fallback
    // as if the feed had actually made progress.
    Measured no_gaps=no_effect;
    no_gaps.delta_gap_ns=Series{64};
    assert(!unavailable.expired(start+5*horizon,no_gaps,no_gaps.effect_cadence_ns,age));
    // Calib14 ordering: helper heartbeat reports waiting before any accepted
    // histogram delta; neither a baseline nor elapsed wall time arms a timer.
    // Even preloaded other measurements cannot manufacture heat evidence.
    const uint64_t epoch=1000000000ull;
    const uint64_t cadence=only_lane.effect_cadence_ns;
    const uint64_t age_bound=2*cadence;
    Measured pre_heat=only_lane;
    pre_heat.accepted_heat_deltas=0;
    pre_heat.delta_gap_ns=Series{256};
    pre_heat.drift_intervals=0;
    CalibrationProgressTimeout startup;
    auto pending=calibration_missing_planner(pre_heat);
    assert(startup.observe(pre_heat,pending,epoch,false,&line));
    assert(line.find("heat_watermarked (no accepted heat deltas)")!=std::string::npos);
    assert(!startup.observe(pre_heat,pending,epoch+1000000000000ull,false,&line));
    assert(!startup.expired(epoch+1000000000000ull,pre_heat,cadence,age_bound));
    assert(!startup.effect_expired(epoch+1000000000000ull,pre_heat,cadence,age_bound));
    assert(!calibration_settled(pre_heat,true,true));
    // The first accepted delta opens the feed but is not a measured gap:
    // no condition can expire on the second's initial heartbeat.
    pre_heat.accepted_heat_delta(true);
    pre_heat.drift_intervals=1;
    pending=calibration_missing_planner(pre_heat);
    startup.observe(pre_heat,pending,epoch+1000000000000ull,false,&line);
    assert(!startup.expired(epoch+2000000000000ull,pre_heat,cadence,age_bound));
    pre_heat.accepted_heat_delta(true); // second accepted delta establishes the gap
    pre_heat.drift_intervals=2;
    pre_heat.delta_gap_ns.add(double(cadence));
    const uint64_t basis_start=epoch+2000000000000ull;
    startup.observe(pre_heat,calibration_missing_planner(pre_heat),basis_start,false,&line);
    const uint64_t span=uint64_t(CalibrationProgressTimeout::wait_span(
        pre_heat,cadence,age_bound));
    assert(span>0);
    assert(!startup.expired(basis_start+span-1,pre_heat,cadence,age_bound));
    // A missing measured condition with no further progress eventually emits
    // exactly one partial calibration record with its true missing reason.
    assert(startup.expired(basis_start+span,pre_heat,cadence,age_bound));
    const auto stalled=calibration_record(pre_heat,
        {std::string(64,'h'),"flashnext-4gpu","balanced"},"2026-11-06",
        true,"tail large lane has no peer reference on this layout",true);
    assert(stalled.at("evidence").get<std::string>().find("partial calibration")!=std::string::npos);
    assert(stalled.at("absent").contains("lane_lost_ns"));

    // Copy ACK cannot be timed before a committed transaction. In contrast,
    // the lane-loss clock requires a COMMITTED move involving the tail;
    // committing only on other helpers is not its first opportunity.
    Measured no_tx=only_lane;
    no_tx.slowest_helper_copy_bps=Series{64};
    no_tx.committed_transactions=0;
    no_tx.tail_committed_transactions=0;
    CalibrationProgressTimeout tx_watch;
    auto missing_tx=calibration_missing_planner(no_tx);
    tx_watch.observe(no_tx,missing_tx,epoch,false,nullptr);
    assert(!tx_watch.expired(epoch+100*span,no_tx,cadence,age_bound));
    no_tx.committed_transactions=1;
    tx_watch.observe(no_tx,missing_tx,epoch+100*span,false,nullptr);
    assert(tx_watch.expired(epoch+101*span,no_tx,cadence,age_bound));
    Measured tail_tx=only_lane;
    tail_tx.tail_committed_transactions=0;
    CalibrationProgressTimeout tail_watch;
    tail_watch.observe(tail_tx,missing_lane,epoch,false,nullptr);
    assert(!tail_watch.expired(epoch+100*span,tail_tx,cadence,age_bound));
    tail_tx.tail_committed_transactions=1;
    tail_watch.observe(tail_tx,missing_lane,epoch+100*span,false,nullptr);
    assert(tail_watch.expired(epoch+101*span,tail_tx,cadence,age_bound));

    // Genuine progress in the unmet condition, not a heartbeat or another
    // counter, renews its frozen deadline. This applies to drift retention
    // as well as to effect-only quiet-window measurements.
    Measured drifting=m;
    drifting.drift_half_life_observations=0;
    drifting.drift_horizon_observations=100;
    CalibrationProgressTimeout drift_watch;
    auto missing_drift=calibration_missing_planner(drifting);
    drift_watch.observe(drifting,missing_drift,epoch,false,nullptr);
    assert(!drift_watch.expired(epoch+span-1,drifting,cadence,age_bound));
    drifting.drift_horizon_observations+=100;
    missing_drift=calibration_missing_planner(drifting);
    drift_watch.observe(drifting,missing_drift,epoch+span-1,false,nullptr);
    assert(!drift_watch.expired(epoch+span,drifting,cadence,age_bound));
    assert(drift_watch.expired(epoch+2*span-1,drifting,cadence,age_bound));
    CalibrationProgressTimeout effect_watch;
    effect_watch.observe(no_effect,{},epoch,true,nullptr);
    assert(!effect_watch.effect_expired(epoch+span-1,no_effect,cadence,age_bound));
    Measured growing_effect=no_effect;
    growing_effect.effect_required_quiet_windows=2;
    growing_effect.effect.quiet_comparisons++;   // one clause of the gate advanced (1 of 2 comparisons)
    effect_watch.observe(growing_effect,{},epoch+span-1,true,nullptr);
    assert(!effect_watch.effect_expired(epoch+span,growing_effect,cadence,age_bound));
    assert(effect_watch.effect_expired(epoch+2*span-1,growing_effect,cadence,age_bound));
    // Activity past what the gate asks for is not progress: more comparisons and a larger noise total renew nothing.
    CalibrationProgressTimeout activity_watch;
    Measured active=no_effect;
    active.effect_required_quiet_windows=2;
    active.effect.quiet_comparisons=2;
    activity_watch.observe(active,{},epoch,true,nullptr);
    for(int i=1;i<=10;++i) {
        active.effect.quiet_comparisons+=5;
        active.effect.normalized_noise_ns.add(double(i));
        active.effect.quiet_delta_ns.add(0);
        activity_watch.observe(active,{},epoch+uint64_t(i)*span/8,true,nullptr);
    }
    assert(activity_watch.effect_expired(epoch+2*span,active,cadence,age_bound));

    // The separate publisher timeout cannot run across the pre-feed phase.
    EffectSignalTimeout prefeed_effect;
    prefeed_effect.observe(true,false,epoch,false);
    assert(!prefeed_effect.expired(epoch+100*span,pre_heat,cadence,age_bound));
    prefeed_effect.observe(true,false,epoch+100*span,true);
    assert(!prefeed_effect.expired(epoch+100*span+1,pre_heat,cadence,age_bound));
    Measured entirely_missing{};
    assert(calibration_settled(entirely_missing,true)); // bounded timeout emits incomplete record
    assert(!calibration_settled(entirely_missing,true,true)); // structural no-peer awaits planner
    assert(calibration_settled(no_effect,true,true)); // structural no-peer with planner ready
    const auto partial=calibration_record(entirely_missing,
        {std::string(64,'g'),"flashnext-4gpu","balanced"},"2026-11-06",true);
    assert(partial.at("absent").contains("drift_half_life_observations"));
    assert(partial.at("absent").contains("effect_window_noise_ladder"));

    // Qualification: only a record with no timeout under it is filed.
    using Kind=EffectAbsence::Kind;
    const auto ab=[](bool structural,bool large,bool timed_out,bool stalled) {return classify_effect_absence(structural,large,timed_out,stalled);};
    assert(ab(false,false,false,false).kind==Kind::none && !ab(false,false,false,false).absent());
    assert(ab(true,true,false,false).structural() && ab(true,true,false,false).reason.find("large lane")!=std::string::npos);
    assert(ab(true,false,false,false).reason.find("small lane")!=std::string::npos);
    assert(ab(true,true,true,true).structural());            // a layout that cannot be judged stays structural even after a timeout
    assert(ab(false,false,true,false).kind==Kind::timeout && ab(false,false,false,true).kind==Kind::timeout);
    assert(ab(false,false,false,true).reason!=ab(false,false,true,false).reason);
    assert(calibration_unqualified_reasons(false,"",ab(false,false,false,false)).empty());
    assert(calibration_unqualified_reasons(false,"",ab(true,true,false,false)).empty());      // structural absence qualifies
    assert(calibration_unqualified_reasons(false,"",ab(true,true,true,false)).empty());       // also after a timeout on such a layout
    assert(calibration_unqualified_reasons(false,"",ab(false,false,true,false)).size()==1);   // a timeout does not
    assert(calibration_unqualified_reasons(true,"txn_p95_ns",ab(false,false,false,false)).size()==1);
    assert(calibration_unqualified_reasons(true,"w",ab(false,false,false,true)).size()==2);
    {
        const auto line=calibration_unqualified_line(nlohmann::json{{"a",1}},{"r"});
        assert(line.rfind("RHP16_CALIBRATION_UNQUALIFIED_JSON ",0)==0 && line.back()=='\n');
        assert(line.find("RHP16_CALIBRATION_JSON ")==std::string::npos);
    }
    {   // The error's progress token and the latch stamps follow the raw source counter; the sample size of the error is the decayed population.
        Measured x;x.accepted_heat_deltas=1;x.source_observations=900;x.marginal_observations=40;x.marginal_error=0;
        bool found=false;
        for(const auto& c:calibration_missing_planner(x))
            if(c.name=="marginal_error_ppm"){found=true;assert(c.progress==900);}
        assert(found);
        x.marginal_error=0.02;x.drift_generation=0;
        CalibrationLatch l;l.observe(x);
        Measured lapsed=x;lapsed.marginal_error=0;lapsed.marginal_observations=0;
        assert(l.provenance(lapsed).find("source observations 0..900")!=std::string::npos);
        assert(l.apply(lapsed).marginal_observations==40);
    }
    // Cost series are qualified by rank resolution: a positive but too-short series does not settle, and the settle happens at exactly
    // the derived sample count. The workload series (gain, lane service and per-row time) need only presence.
    {
        const auto series_with=[](size_t n,double base) {
            Series x{64};for(size_t i=0;i<n;++i)x.add(base+double(i));return x;
        };
        const auto names=[](const Measured& x) {
            std::string out;for(const auto& c:calibration_missing_planner(x))out+=c.name+" ";return out;
        };
        {   Measured under=settled_once;under.transaction_ns=series_with(high_n-1,10.0);
            assert(!calibration_settled(under));
            assert(names(under).find("txn_p95_ns")!=std::string::npos && names(under).find("txn_p50_ns")==std::string::npos);
            const auto reason=calibration_missing_planner(under).front().reason;
            assert(reason.find("rank resolution "+std::to_string(high_n))!=std::string::npos);
            under.transaction_ns=series_with(high_n,10.0);
            assert(calibration_settled(under)); }
        {   Measured under=settled_once;under.lane_lost_ns=series_with(high_n-1,100.0);
            assert(!calibration_settled(under) && names(under).find("lane_lost_ns")!=std::string::npos);
            under.lane_lost_ns=series_with(high_n,100.0);assert(calibration_settled(under)); }
        {   Measured under=settled_once;under.slowest_helper_copy_bps=series_with(median_n-1,1000000.0);
            assert(!calibration_settled(under) && names(under).find("copy_bytes_per_s")!=std::string::npos);
            under.slowest_helper_copy_bps=series_with(median_n,1000000.0);assert(calibration_settled(under)); }
        {   Measured one=settled_once;one.tail.gain_ppm=Series{64};one.tail.gain_ppm.add(1000.0);
            one.tail_lane_service_ns_per_s=series_with(1,200000000.0);one.tail_lane_row_ns=series_with(1,1250.0);
            assert(calibration_settled(one)); }  // one sample of a workload series is enough: it is reported, not gated
        assert(calibration_cost_unresolved(Measured{}) );
        Measured under=settled_once;under.transaction_ns=series_with(high_n-1,10.0);
        assert(calibration_cost_unresolved(under) && !calibration_cost_unresolved(settled_once));
    }
    // The latch holds COHERENT GROUPS. A group is the set of quantities one derivation combines, held from a single evaluation in
    // which the whole group held, restored whole, invalidated by a source reset (new drift generation) and kept across thinning.
    {
        Measured base=settled_once;
        base.drift_generation=1;base.rate_basis_observations=5;
        const auto lapse_half_life=[](Measured x) {x.drift_half_life_observations=0;x.drift_horizon_observations=0;return x;};
        const auto lapse_window=[](Measured x) {x.drift_intervals=x.drift_capacity/2;return x;};  // ring thinning
        const auto lapse_error=[](Measured x) {x.marginal_error=0;x.marginal_observations=0;return x;};
        const auto lapse_rate=[](Measured x) {x.observation_rate_per_s=0;return x;};
        // evaluation A: error and rate group hold, the half-life group has lapsed; B: the half-life group holds, error lapsed.
        Measured a=lapse_window(lapse_half_life(base));
        Measured b=lapse_rate(lapse_error(base));
        b.accepted_heat_deltas=base.accepted_heat_deltas+5;
        b.drift_half_life_observations=base.drift_half_life_observations+7; // a later, different window
        Measured c=lapse_window(lapse_half_life(lapse_error(lapse_rate(base)))); // everything lapsed
        c.accepted_heat_deltas=base.accepted_heat_deltas+9;
        for(const auto& live:{a,b,c}) assert(!calibration_settled(live)); // the instantaneous rule never settles
        CalibrationLatch latch;
        for(const auto& live:{a,b,c}) latch.observe(live);
        const Measured held=latch.apply(c);
        assert(calibration_settled(held));
        assert(held.marginal_error==base.marginal_error && held.marginal_observations==base.marginal_observations);
        assert(held.drift_half_life_observations==b.drift_half_life_observations); // the LAST evaluation the group held in
        assert(held.drift_intervals==held.drift_capacity); // the window state travels with its half-life
        const std::string where=latch.provenance(c);
        assert(where.find("drift half-life group measured at accepted heat delta "+std::to_string(b.accepted_heat_deltas))!=
               std::string::npos);
        assert(where.find("source observations ")!=std::string::npos && where.find("..")!=std::string::npos);
        assert(latch.apply(base).drift_half_life_observations==base.drift_half_life_observations); // live is never overridden
        assert(latch.provenance(base).empty());
        const auto row=calibration_record(held,{std::string(64,'h'),"flashnext-4gpu","balanced"},"2026-12-14",
                                          false,"",false,where);
        assert(row.at("evidence").get<std::string>().rfind("latched: ",0)==0);
        // A source reset starts a new generation: nothing held before it is restored, even though it was measured.
        Measured reset=c;reset.drift_generation=2;
        assert(!calibration_settled(latch.apply(reset)));
        assert(latch.provenance(reset).empty());
        // Ring thinning is not a reset: the same generation keeps the groups (that is the c case above).
        // After the reset the latch starts over and holds what the new window measures.
        Measured fresh=base;fresh.drift_generation=2;
        latch.observe(fresh);
        assert(calibration_settled(latch.apply(lapse_window(lapse_half_life(lapse_error(lapse_rate(fresh)))))));
        // A mixed-window combination cannot settle: the window held in one evaluation and the half-life in another, never together.
        Measured window_only=base;window_only.drift_half_life_observations=0;window_only.drift_horizon_observations=0;
        Measured half_life_only=lapse_window(base);
        CalibrationLatch mixed;
        mixed.observe(window_only);mixed.observe(half_life_only);
        assert(!calibration_settled(mixed.apply(lapse_window(lapse_half_life(base)))));
        // The error without its observation count is not a group member either.
        Measured error_without_count=base;error_without_count.marginal_observations=0;
        CalibrationLatch split;
        split.observe(error_without_count);
        assert(!calibration_settled(split.apply(lapse_error(base))));
        // A latch with nothing observed changes nothing.
        assert(!calibration_settled(CalibrationLatch{}.apply(c)));
    }
}

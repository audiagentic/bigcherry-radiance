#pragma once
// Pure RHP16 lab evidence serialization. No GPU, clock, filesystem, or fabricated measurements.
// An absent field names the unavailable event; configured gate targets are NEVER serialized as samples.
#include "worker_policy_measure.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <nlohmann/json.hpp>
#include <string>
#include <map>
#include <string>
#include <vector>

namespace r3::policy {
// The quantile levels the record reports. The conditions that qualify a series read the same constants, so a record value and the
// samples needed to resolve it cannot disagree.
struct CalibrationQuantile {
    static constexpr double median = 0.5, high = 0.95;
};
struct CalibrationIdentity {
    std::string plan_cache_key, layout, objective;
};
// No relative service progress for a full measured heat horizon must not
// hold the calibration launcher hostage. A single slot read is not progress:
// both the tail and a peer must have added routed rows in a lane.
class EffectSignalTimeout {
    uint64_t missing_since_=0;
    bool publishers_seen_=false;
public:
    void observe(bool active_publishers,bool overlapping_rows,uint64_t now_ns,
                 bool heat_evidence_ready) {
        if(active_publishers)publishers_seen_=true;
        if(!heat_evidence_ready) {
            missing_since_=0;
            return; // baseline or one accepted delta does not establish a timed feed
        }
        if(!publishers_seen_)return; // do not time out during helper/workload warm-up
        if(overlapping_rows)missing_since_=0;
        else if(!missing_since_ && now_ns)missing_since_=now_ns;
    }
    bool expired(uint64_t now_ns,const Measured& m,uint64_t cadence_ns,
                 uint64_t max_heat_age_ns) const {
        if(!missing_since_ || now_ns<missing_since_ ||
           !m.accepted_heat_deltas || !m.delta_gap_ns.total() ||
           m.delta_gap_ns.max()<=0 || !m.drift_intervals ||
           !cadence_ns || !max_heat_age_ns)return false;
        // A measured accepted heat gap is mandatory. Cadence and freshness
        // remain minimum horizon scales, not substitutes for that gap.
        const long double gap=std::max({static_cast<long double>(m.delta_gap_ns.max()),
                                        static_cast<long double>(cadence_ns),
                                        static_cast<long double>(max_heat_age_ns)});
        const long double span=gap*std::max<size_t>(3,m.drift_capacity);
        return static_cast<long double>(now_ns-missing_since_)>=span;
    }
};
// One entry per unmet PLANNER requirement (effect-only evidence is optional).
// The progress token advances only when evidence for this specific unmet
// requirement advances, not when unrelated heat/transactions continue.
struct MissingPlannerCondition {
    std::string name, reason;
    uint64_t progress = 0;
};
inline std::vector<MissingPlannerCondition> calibration_missing_planner(const Measured& m) {
    std::vector<MissingPlannerCondition> out;
    const auto need = [&](bool ready, const char* name, const char* reason, uint64_t progress=0) {
        if (!ready) out.push_back({name,reason,progress});
    };
    need(m.accepted_heat_deltas>0, "heat_watermarked", "no accepted heat deltas");
    need(m.drift_capacity && m.drift_intervals==m.drift_capacity,
         "drift_window", "retained observation-spaced window not full", m.drift_intervals);
    need(m.delta_gap_ns.total() >= (m.drift_intervals ? m.drift_intervals-1 : 1) &&
         m.delta_gap_ns.max()>0, "heat_gap_max_ns",
         "not enough consecutive accepted heat delta gaps", m.delta_gap_ns.total());
    need(m.hot_set_k>0, "hot_set_k", "no tail-helper expert capacity");
    need(std::isfinite(m.marginal_error) && m.marginal_error>0,
         "marginal_error_ppm", "marginal relative error absent or zero (measured over one observed drift half-life)",
         m.source_observations);
    need(m.marginal_observations>0, "marginal_observations",
         "no positive observation count over one drift half-life",m.accepted_heat_deltas);
    need(std::isfinite(m.observation_rate_per_s) && m.observation_rate_per_s>0,
         "observation_rate_per_s", "no two accepted counter/time points establish a positive rate",
         m.accepted_heat_deltas);
    need(m.drift_half_life_observations>0, "drift_half_life_observations",
         "half-overlap crossing not observed in retained drift horizon",
         m.drift_horizon_observations);
    // COST series: what a move costs, not whether it helps, so a probe can supply them on demand (the probe cycle). Each is qualified
    // by the rank resolution of the quantile the record reports from it, computed from that quantile and the series retention.
    const auto cost_reason=[](const Series& s,double q,const char* none) {
        if(s.quantile(q)>0 && !s.resolves(q))
            return "samples " + std::to_string(s.count()) + " below the rank resolution " + std::to_string(s.resolution(q)) +
                   " of the " + std::to_string(q).substr(0,4) + " quantile";
        return std::string(none);
    };
    const auto cost_ready=[](const Series& s,double q) {return s.quantile(q)>0 && s.resolves(q);};
    need(cost_ready(m.transaction_ns,CalibrationQuantile::median), "txn_p50_ns",
         cost_reason(m.transaction_ns,CalibrationQuantile::median,"no positive committed transaction wall time").c_str(),
         m.transaction_ns.total());
    need(cost_ready(m.transaction_ns,CalibrationQuantile::high), "txn_p95_ns",
         cost_reason(m.transaction_ns,CalibrationQuantile::high,"no positive committed transaction wall time").c_str(),
         m.transaction_ns.total());
    need(m.tail.gain_ppm.quantile(CalibrationQuantile::median)>0, "tail_share_gain_ppm",
         "no committed plan with positive predicted tail-share saving", m.tail.gain_ppm.total());
    need(cost_ready(m.slowest_helper_copy_bps,CalibrationQuantile::median), "copy_bytes_per_s",
         cost_reason(m.slowest_helper_copy_bps,CalibrationQuantile::median,
                     "no committed transaction with complete per-receiver READY ACK timings").c_str(),
         m.slowest_helper_copy_bps.total());
    need(m.tail_lane_service_ns_per_s.quantile(CalibrationQuantile::median)>0, "tail_lane_service_ns_per_s",
         "no positive sampled tail-lane service per second", m.tail_lane_service_ns_per_s.total());
    need(m.tail_lane_row_ns.quantile(CalibrationQuantile::median)>0, "tail_lane_row_ns",
         "no positive tail-lane service per routed row", m.tail_lane_row_ns.total());
    need(m.lane_lost_ns.count()>0 && m.lane_lost_ns.resolves(CalibrationQuantile::high), "lane_lost_ns",
         cost_reason(m.lane_lost_ns,CalibrationQuantile::high,"no tail quiesce/reopen interval yet").c_str(),
         m.lane_lost_ns.total());
    return out;
}
// A cost series (what a move costs: transaction time, copy rate, lane loss) is still short of its quantile's rank resolution.
inline bool calibration_cost_unresolved(const Measured& m) {
    for(const auto& c:calibration_missing_planner(m))
        if(c.name=="txn_p50_ns" || c.name=="txn_p95_ns" || c.name=="copy_bytes_per_s" || c.name=="lane_lost_ns")return true;
    return false;
}
inline std::string calibration_waiting_message(const std::vector<MissingPlannerCondition>& missing,
                                               bool effect_waiting=false) {
    std::string message = "calibration waiting: ";
    for (const auto& c : missing) {
        if (message != "calibration waiting: ") message += ", ";
        message += c.name + " (" + c.reason + ")";
    }
    if (effect_waiting) {
        if (message != "calibration waiting: ") message += ", ";
        message += "effect signal (published relative-service windows not converged)";
    }
    return message == "calibration waiting: " ? std::string{} : message;
}
// One calibration report line as it reaches the helper's log: the text and a real newline. The launcher finds the record with
// `grep '^RHP16_CALIBRATION_JSON '`, so no line may end in anything else (a literal backslash-n here once glued the record onto the
// end of a waiting line and the launcher never saw it).
inline std::string calibration_report_line(const std::string& text) { return text + "\n"; }

// Evidence for the outer launcher deadline: measured by the helper from
// actual retained source deltas. No configured gate is forged as a sample.
inline nlohmann::json calibration_drift_progress(const Measured& m) {
    return {
        {"capacity",m.drift_capacity},
        {"intervals",m.drift_intervals},
        {"horizon_observations",m.drift_horizon_observations},
        {"observation_rate_per_s",uint64_t(std::ceil(std::max(0.0,m.observation_rate_per_s)))},
        {"accepted_gap_ns",uint64_t(std::ceil(std::max(0.0,m.delta_gap_ns.max())))},
        {"accepted_heat_deltas",m.accepted_heat_deltas}
    };
}

// An accepted heat delta opens the feed, but the first positive measured heat
// gap and a retained drift snapshot establish the no-progress timer basis.
// Configured age/cadence alone cannot be used as evidence of feed progress.
class CalibrationProgressTimeout {
    struct Pending {
        uint64_t since_ns=0, progress=0;
        long double frozen_span_ns=0;
    };
    std::map<std::string,Pending> pending_;
    uint64_t effect_since_ns_=0;
    long double effect_frozen_span_ns_=0;
    std::array<uint64_t,7> effect_progress_{};
    std::string last_message_;

    static bool has_basis(const Measured& m) {
        return m.accepted_heat_deltas && m.delta_gap_ns.total() &&
               m.delta_gap_ns.max()>0 && m.drift_intervals && m.drift_capacity;
    }
    static bool measurable(const std::string& name,const Measured& m) {
        if(!has_basis(m) || name=="heat_watermarked")return false;
        if(name=="txn_p50_ns" || name=="txn_p95_ns" || name=="tail_share_gain_ppm" ||
           name=="copy_bytes_per_s")return m.committed_transactions>0;
        if(name=="tail_lane_service_ns_per_s" || name=="tail_lane_row_ns" ||
           name=="lane_lost_ns")return m.tail_committed_transactions>0;
        // Drift/observation requirements need the first retained snapshot.
        // Planner capacity is known, but may only time out after live heat.
        return true;
    }
public:
    bool observe(const Measured& m,const std::vector<MissingPlannerCondition>& missing,
                 uint64_t now_ns,bool effect_waiting,std::string* changed_line) {
        std::map<std::string,Pending> next;
        for(const auto& c:missing) {
            auto it=pending_.find(c.name);
            Pending p=it==pending_.end()?Pending{}:it->second;
            if(!measurable(c.name,m)) {
                p.since_ns=0;
                p.frozen_span_ns=0;
            } else if(!p.since_ns || c.progress!=p.progress) {
                p.since_ns=now_ns;
                p.frozen_span_ns=0;
            }
            p.progress=c.progress;
            next.emplace(c.name,p);
        }
        pending_.swap(next);
        // Only progress TOWARD the settle gate renews the effect timer: each term is one clause of the gate, clamped where the gate
        // is a count, so a counter that keeps growing past what the gate asks for (more quiet comparisons, a larger noise total)
        // is activity, not convergence, and cannot hold the timer off for ever. The ladder gains a rung only while its rows double.
        const std::array<uint64_t,7> progress={
            std::min<uint64_t>(m.effect.quiet_comparisons,m.effect_required_quiet_windows),
            std::min<uint64_t>(m.effect.normalized_noise_ns.count(),2),
            m.effect.row_noise_ns()>0,
            m.effect.quiet_delta_ns.max()>0,
            m.effect.sampled_rows_per_s>0,
            m.effect_window_noise_ladder.size(),
            m.effect_window_noise_ladder.empty()?0:
                uint64_t(double(m.effect_window_noise_ladder.back().rows)>=
                         m.effect.sampled_rows_per_s*double(m.effect_cadence_ns)/1000000000.0)
        };
        if(effect_waiting && has_basis(m)) {
            if(!effect_since_ns_ || progress!=effect_progress_) {
                effect_since_ns_=now_ns;
                effect_frozen_span_ns_=0;
            }
        } else {
            effect_since_ns_=0;
            effect_frozen_span_ns_=0;
        }
        effect_progress_=progress;
        const std::string message=calibration_waiting_message(missing,effect_waiting);
        if(message==last_message_)return false;
        last_message_=message;
        if(changed_line)*changed_line=message;
        return !message.empty();
    }
    static long double wait_span(const Measured& m,uint64_t cadence_ns,
                                 uint64_t max_heat_age_ns) {
        if(!has_basis(m) || !cadence_ns || !max_heat_age_ns)return 0;
        const long double gap=std::max({static_cast<long double>(m.delta_gap_ns.max()),
                                        static_cast<long double>(cadence_ns),
                                        static_cast<long double>(max_heat_age_ns)});
        return gap*m.drift_capacity;
    }
    bool expired(uint64_t now_ns,const Measured& m,uint64_t cadence_ns,
                 uint64_t max_heat_age_ns) {
        const long double span=wait_span(m,cadence_ns,max_heat_age_ns);
        if(span<=0)return false;
        for(auto& [name,p]:pending_) {
            if(!p.since_ns || !measurable(name,m))continue;
            // Freeze per-condition once it becomes measurable: subsequent
            // larger heat gaps must not extend its deadline.
            if(p.frozen_span_ns<=0)p.frozen_span_ns=span;
            if(now_ns>=p.since_ns &&
               static_cast<long double>(now_ns-p.since_ns)>=p.frozen_span_ns)
                return true;
        }
        return false;
    }
    bool effect_expired(uint64_t now_ns,const Measured& m,uint64_t cadence_ns,
                        uint64_t max_heat_age_ns) {
        const long double span=wait_span(m,cadence_ns,max_heat_age_ns);
        if(!effect_since_ns_ || span<=0)return false;
        if(effect_frozen_span_ns_<=0)effect_frozen_span_ns_=span;
        return now_ns>=effect_since_ns_ &&
               static_cast<long double>(now_ns-effect_since_ns_)>=
                   effect_frozen_span_ns_;
    }
};
// The drift-derived quantities are recomputed from a retained window that a source discontinuity clears and that the ring
// thins as it coarsens, so each of them can hold for a moment and lapse again. Requiring all of them at one instant can wait
// forever on evidence that was measured, so the calibrating report path remembers them, but only as COHERENT GROUPS: quantities
// that the derivation combines (the margin scales the marginal error by the ratio of two observation counts; the half-life
// belongs to the window it was crossed in; the rate to the interval it was measured over) are held together, from one
// evaluation in which the whole group held, and restored together or not at all. A source reset starts a new drift generation
// and invalidates every group (a held value must never outlive the window that produced it); thinning does not. Each group
// carries the accepted heat delta and the source-observation range it was measured over. No dwell or other constant: a group is
// held exactly when its own condition holds. The live policy reads Measured directly and never sees the latch.
class CalibrationLatch {
    struct Stamp {
        bool have=false;
        uint64_t heat_delta=0,observations_from=0,observations_to=0;
    };
    static bool window_full(const Measured& m) {return m.drift_capacity && m.drift_intervals==m.drift_capacity;}
    static bool error_group(const Measured& m) {
        return std::isfinite(m.marginal_error) && m.marginal_error>0 && m.marginal_observations>0;
    }
    static bool half_life_group(const Measured& m) {return window_full(m) && m.drift_half_life_observations>0;}
    static bool rate_group(const Measured& m) {return std::isfinite(m.observation_rate_per_s) && m.observation_rate_per_s>0;}
    uint64_t generation_=0;
    Stamp error_stamp_,half_life_stamp_,rate_stamp_;
    double error_=0,rate_=0;
    uint64_t error_observations_=0,half_life_=0,horizon_=0,rate_basis_=0;
    size_t intervals_=0,capacity_=0;
    void forget() {
        error_stamp_=half_life_stamp_=rate_stamp_=Stamp{};
    }
public:
    void observe(const Measured& m) {
        if(m.drift_generation!=generation_) {
            generation_=m.drift_generation;
            forget();
        }
        if(error_group(m)) {
            error_stamp_={true,m.accepted_heat_deltas,m.rate_basis_observations,m.source_observations};
            error_=m.marginal_error;error_observations_=m.marginal_observations;
        }
        if(half_life_group(m)) {
            half_life_stamp_={true,m.accepted_heat_deltas,
                              m.source_observations>m.drift_horizon_observations ?
                                  m.source_observations-m.drift_horizon_observations : 0,
                              m.source_observations};
            intervals_=m.drift_intervals;capacity_=m.drift_capacity;
            half_life_=m.drift_half_life_observations;horizon_=m.drift_horizon_observations;
        }
        if(rate_group(m)) {
            rate_stamp_={true,m.accepted_heat_deltas,m.rate_basis_observations,m.source_observations};
            rate_=m.observation_rate_per_s;rate_basis_=m.rate_basis_observations;
        }
    }
    // The live measurement with each lapsed group restored whole from the last evaluation in which that group held.
    Measured apply(Measured m) const {
        if(m.drift_generation!=generation_)return m;
        if(error_stamp_.have && !error_group(m)) {
            m.marginal_error=error_;m.marginal_observations=error_observations_;
        }
        if(half_life_stamp_.have && !half_life_group(m)) {
            m.drift_intervals=intervals_;m.drift_capacity=capacity_;
            m.drift_half_life_observations=half_life_;m.drift_horizon_observations=horizon_;
        }
        if(rate_stamp_.have && !rate_group(m)) {
            m.observation_rate_per_s=rate_;m.rate_basis_observations=rate_basis_;
        }
        return m;
    }
    // Provenance for the record's evidence text: the groups taken from an earlier evaluation, where each was measured.
    std::string provenance(const Measured& live) const {
        std::string out;
        const auto add=[&](bool lapsed,const Stamp& s,const char* name) {
            if(live.drift_generation!=generation_ || !lapsed || !s.have)return;
            out+=std::string(out.empty()?"":", ")+name+" measured at accepted heat delta "+std::to_string(s.heat_delta)+
                 " (source observations "+std::to_string(s.observations_from)+".."+std::to_string(s.observations_to)+")";
        };
        add(!error_group(live),error_stamp_,"marginal error group");
        add(!half_life_group(live),half_life_stamp_,"drift half-life group");
        add(!rate_group(live),rate_stamp_,"observation rate group");
        return out;
    }
};
inline bool calibration_settled(const Measured& m,bool effect_absent=false,
                                bool structural_unjudgeable=false) {
    // A separate progress watchdog bounds planner evidence on EVERY path,
    // including the structural no-peer case. The effect timeout still
    // independently permits a partial record when the peer never publishes.
    if (effect_absent && !structural_unjudgeable) return true;
    const bool planner_ready=calibration_missing_planner(m).empty();
    if (!planner_ready || effect_absent) return planner_ready;
    return m.effect_required_quiet_windows &&
           m.effect.quiet_comparisons >= m.effect_required_quiet_windows &&
           m.effect.normalized_noise_ns.count() >= 2 &&
           m.effect.row_noise_ns() > 0 &&
           m.effect.quiet_delta_ns.max() > 0 &&
           m.effect.sampled_rows_per_s > 0 &&
           m.effect_window_noise_ladder.size() >= 3 &&
           double(m.effect_window_noise_ladder.back().rows) >=
               m.effect.sampled_rows_per_s * double(m.effect_cadence_ns) / 1000000000.0;
}
inline nlohmann::json calibration_record(const Measured& m,
                                          const CalibrationIdentity& identity,
                                          const std::string& utc_date,
                                          bool effect_absent=false,
                                          const std::string& effect_reason=
                                              "relative tail/peer service unavailable for a measured heat-gap horizon",
                                          bool planner_partial=false,
                                          const std::string& latched="") {
    using Json = nlohmann::json;
    Json measured = Json::object(), absent = Json::object();
    constexpr uint64_t max_exact = (uint64_t(1) << 53) - 1;
    const auto sample = [&](const char* name, double value, const char* reason, bool zero_ok=false) {
        if (std::isfinite(value) && (value>0.0 || (zero_ok && value==0)) &&
            value <= double(max_exact))
            measured[name] = static_cast<uint64_t>(std::ceil(value));
        else absent[name] = reason;
    };
    const auto no_hook = [&](const char* name, const char* why) { absent[name] = why; };
    sample("txn_p50_ns", m.transaction_ns.quantile(CalibrationQuantile::median), "no positive committed transaction wall time");
    sample("txn_p95_ns", m.transaction_ns.quantile(CalibrationQuantile::high), "no positive committed transaction wall time");
    // The journal has only aggregate wall times; copy bytes/time is NOT a
    // measured per-helper DMA rate, and cannot be used as slowest-helper data.
    sample("copy_bytes_per_s", m.slowest_helper_copy_bps.quantile(CalibrationQuantile::median),
           "no committed transaction with complete per-receiving-helper copy ACK timings");
    sample("heat_gap_max_ns", m.delta_gap_ns.max(), "no consecutive accepted heat deltas");
    if (m.accepted_heat_deltas)
        sample("heat_watermarked", m.accepted_unwatermarked_heat ? 0.0 : 1.0,
               "no accepted heat deltas", true);
    else no_hook("heat_watermarked", "no accepted heat deltas");
    sample("hot_set_k", double(m.hot_set_k), "no tail-helper expert capacity");
    sample("marginal_error_ppm", m.marginal_error * 1000000.0,
           "marginal relative error absent, zero, or outside representable range");
    sample("marginal_observations", double(m.marginal_observations),
           "no positive accepted source observation count");
    sample("drift_half_life_observations", double(m.drift_half_life_observations),
           "half-overlap crossing not observed in retained drift horizon");
    sample("observation_rate_per_s", m.observation_rate_per_s,
           "no two accepted counter/time points establish a positive source rate");
    sample("tail_share_gain_ppm", m.tail.gain_ppm.quantile(CalibrationQuantile::median),
           "no committed plan with positive predicted relative tail-share saving");
    sample("tail_lane_service_ns_per_s", m.tail_lane_service_ns_per_s.quantile(CalibrationQuantile::median),
           "no positive tail-helper sampled lane service time over a measured wall interval");
    sample("tail_lane_row_ns", m.tail_lane_row_ns.quantile(CalibrationQuantile::median),
           "no positive tail-helper service nanoseconds per routed row in the same interval");
    if (m.lane_lost_ns.count())
        sample("lane_lost_ns", m.lane_lost_ns.quantile(CalibrationQuantile::high),
               "invalid measured quiesce-to-reopen interval", true);
    else no_hook("lane_lost_ns", "no verified tail-helper quiesce-to-reopen interval");
    if(effect_absent) {
        // An unjudgeable lane has no relative effect measurement. Retain
        // the actual cause in each absent field for serving provenance.
        for(const char* name : {"effect_rows_per_s","effect_noise_max_ns",
                                "effect_row_noise_ns","effect_window_noise_ladder"})
            absent[name]=effect_reason;
    } else {
        sample("effect_rows_per_s", m.effect.sampled_rows_per_s,
               "no positive measured sampled-lane routed-row rate over wall time");
        // No false-revert objective is available to the helper: this is the actual
        // observed maximum, not a mislabeled objective-specific quantile.
        sample("effect_noise_max_ns", m.effect.quiet_delta_ns.max(),
               "no positive observed maximum quiet-window service-time difference");
        sample("effect_row_noise_ns", m.effect.row_noise_ns(),
               "no variable signed quiet-window deltas for per-row dispersion");
        if(m.effect_window_noise_ladder.size() >= 3 &&
           double(m.effect_window_noise_ladder.back().rows) >=
               m.effect.sampled_rows_per_s * double(m.effect_cadence_ns) / 1000000000.0) {
            Json ladder=Json::array();
            for(const auto& point:m.effect_window_noise_ladder)
                ladder.push_back(Json::array({point.rows,point.noise_ppm}));
            measured["effect_window_noise_ladder"]=std::move(ladder);
        } else no_hook("effect_window_noise_ladder",
                      "published tail service too short to measure adjacent windows through one policy cadence");
    }
    sample("abort_quiescent_ns", m.abort_ns.quantile(CalibrationQuantile::high), "none observed");
    // Cycle transactions repeat ONE move group; the cost quantiles above rest partly on them, and the record must not read as
    // that many independent moves.
    const std::string cycle_note = m.probe_cycle_samples ?
        "; cost quantiles include " + std::to_string(m.probe_cycle_samples) + " probe-cycle transactions (restore and re-apply) of one move group of " +
        std::to_string(m.probe_cycle_bytes) + " bytes, not independent moves" : std::string();
    return Json{{"plan_cache_key", identity.plan_cache_key},
                {"layout", identity.layout}, {"objective", identity.objective},
                {"seeded", utc_date},
                {"evidence", (latched.empty()?std::string():"latched: "+latched+"; ")+std::string(planner_partial ?
                    "partial calibration: stalled planner conditions remain absent with explicit reasons; serving must independently validate completeness" :
                    effect_absent ?
                    "effect unjudgeable: " + effect_reason + "; planner measurements independently observed" :
                    "accepted heat, closed journals, per-helper READY/RESERVED/CLEANED ACK timing, sampled lane service and committed planner gains")+cycle_note},
                {"measurements", measured}, {"absent", absent}};
}
// Why the effect judgement is absent, named once and used everywhere (the record's wording, the qualification, the tests). STRUCTURAL:
// the layout can never be judged (a published tail lane has no peer reference); no wait fixes it, so a record without it still
// qualifies. TIMEOUT: the layout could be judged but the signal did not arrive or converge in time; that record is unqualified.
struct EffectAbsence {
    enum class Kind { none, structural, timeout };
    Kind kind = Kind::none;
    std::string reason;
    bool absent() const { return kind != Kind::none; }
    bool structural() const { return kind == Kind::structural; }
};
inline EffectAbsence classify_effect_absence(bool structural_unjudgeable, bool tail_large_lane_unjudgeable, bool signal_timed_out,
                                             bool convergence_stalled) {
    using Kind = EffectAbsence::Kind;
    // A layout that cannot be judged stays structural even if its signal also timed out: waiting longer could not have helped.
    if (structural_unjudgeable)
        return {Kind::structural, tail_large_lane_unjudgeable ? "tail large lane has no peer reference on this layout"
                                                              : "tail small lane has no peer reference on this layout"};
    if (convergence_stalled) return {Kind::timeout, "relative tail/peer service did not converge within derived heat horizon"};
    if (signal_timed_out) return {Kind::timeout, "relative tail/peer service unavailable for a measured heat-gap horizon"};
    return {};
}
// A settled record is QUALIFIED to become a stored calibration only when nothing in it rests on a timeout: the planner evidence did
// not stall, and an absent effect judgement is structural (the layout cannot be judged at all), not an effect signal that timed out
// or never converged. Anything else is reported, with these reasons, but never ingested. Empty = qualified.
inline std::vector<std::string> calibration_unqualified_reasons(bool planner_timed_out, const std::string& planner_waiting,
                                                                const EffectAbsence& effect) {
    std::vector<std::string> reasons;
    if (planner_timed_out) reasons.push_back("planner evidence stalled (timeout): " + planner_waiting);
    if (effect.kind == EffectAbsence::Kind::timeout)
        reasons.push_back("effect judgement absent through a timeout, not the layout: " + effect.reason);
    return reasons;
}
// The helper's line for a record that settled but is not qualified: the row it would have filed plus why it is not filed.
inline std::string calibration_unqualified_line(const nlohmann::json& row, const std::vector<std::string>& reasons) {
    return "RHP16_CALIBRATION_UNQUALIFIED_JSON " + nlohmann::json{{"reasons", reasons}, {"row", row}}.dump() + "\n";
}
// The helper's progress as one JSON object, at the cadence of the drift progress line (calibration_drift_progress): the record
// the helper would file now (measured values and absent reasons, built by calibration_record itself, so there is no second list of
// quantities), the drift overlap that decides the half-life crossing, the transaction counts, and the words of the waiting line.
inline nlohmann::json calibration_status(const Measured& m) {
    using Json = nlohmann::json;
    const Json now = calibration_record(m, CalibrationIdentity{}, "", false, "", true);
    return Json{
        {"measured", now.at("measurements")}, {"absent", now.at("absent")},
        {"drift", {{"intervals", m.drift_intervals}, {"capacity", m.drift_capacity},
                   {"horizon_observations", m.drift_horizon_observations},
                   {"overlap_nearest", m.drift_overlap_nearest}, {"overlap_farthest", m.drift_overlap_farthest},
                   {"half_life_observations", m.drift_half_life_observations}}},
        {"transactions", {{"committed", m.committed_transactions}, {"tail_committed", m.tail_committed_transactions},
                          {"aborts", m.abort_ns.count()}, {"probe_cycle_samples", m.probe_cycle_samples},
                          {"probe_cycle_bytes", m.probe_cycle_bytes}}},
        {"accepted_heat_deltas", m.accepted_heat_deltas},
        {"waiting", calibration_waiting_message(calibration_missing_planner(m))}};
}
} // namespace r3::policy

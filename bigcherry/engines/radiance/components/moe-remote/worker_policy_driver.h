#pragma once
// Stage-1 live placement: one off-lane CPU worker, one v23 Controller.
// The worker only reads copies, never a mailbox, lane, GPU or private pool.
#include "worker_policy_config.h"
#include "worker_policy_live.h"
#include "worker_policy_effect.h"
#include "worker_policy_measure.h"
#include "worker_policy_calibration.h"
#include "worker_policy_probe.h"
#include "worker_policy_derive.h"
#include <ctime>
#include <optional>
#include "worker_epoch.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>

namespace r3::policy {
class Driver {
    friend struct DriverTestAccess;
public:
    static constexpr uint32_t kMeasuredWorseReason=0x4d57; // distinct from Controller faults
    struct Negative {
        uint64_t observed_ns=0, until_ns=0;
        uint32_t reason=0;
    };
    struct Evidence {
        uint64_t evaluated=0, no_change=0, proposed=0, committed=0, aborted=0;
        uint64_t learned_ineligible=0, bytes_moved=0;
        uint64_t transition_samples=0, transition_ns_total=0, transition_ns_max=0;
        double predicted_saving=0;
        uint64_t effect_windows_judged=0, effect_kept=0, effect_reverted=0;
        uint64_t effect_undecided=0, effect_revert_attempts=0, effect_revert_aborts=0;
        uint64_t probe_cycles=0, probe_cycle_aborts=0; // calibrate-only; never in proposed/committed/aborted
        double effect_noise_floor=0, effect_last_ratio=0;
        bool unwatermarked_heat=false;
        std::map<std::string,uint64_t> reasons;
    };
private:
    struct Snapshot {
        OwnerSnapshot owners;
        std::vector<uint64_t> last_move;
        std::map<std::pair<uint32_t,uint32_t>, Negative> excluded;
        uint64_t now_ns=0, cooldown_until_ns=0, terminal_generation=0;
        PolicyControls controls; // the planner limits of THIS evaluation (the probe ramp while calibrating)
    };
    struct Result {
        OwnerSnapshot owners;
        heat::Plan plan;
        std::string reason;
        bool evaluated=false, unwatermarked=false;
        uint64_t terminal_generation=0, valid_until_ns=0;
    };
    Settings settings_;
    const r3::epoch::Clock& clock_;
    ServiceSource* service_=nullptr;
    EffectGate effect_;
    WindowNoiseTracker window_noise_{true}; // tail service RELATIVE to row-weighted peer service
    uint64_t next_window_noise_check_ns_=0;
    EffectSignalTimeout effect_signal_timeout_;
    uint64_t effect_post_started_ns_=0; // closed transaction time, even without a signal
    uint64_t effect_post_deadline_ns_=0; // frozen at close, never extended by new gaps
    ServiceSnapshot last_relative_service_{};
    bool last_relative_service_valid_=false;
    OwnerSnapshot revert_before_{},revert_after_{};
    bool revert_requested_=false,reverting_=false,revert_failed_=false;
    // Calibrate-only probe cycle: after a probe commit, while a COST series (transaction time, copy rate, lane loss) is short of the
    // rank resolution of its quantile, one move group is restored and re-applied through the Controller, each a verified transaction
    // that feeds the cost series and nothing else. The serving driver never enters it (settings_.calibrating gates every use).
    enum class Cycle {none,restore,reapply};
    Cycle cycle_=Cycle::none;
    bool cycle_flight_=false,cycle_off_=false;
    heat::Plan cycle_plan_;                           // the one move group the cycle repeats
    OwnerSnapshot cycle_before_{},cycle_after_{},cycle_current_{};
    uint64_t cycle_progress_=0;                       // total cost-series samples when the last cycle began
    std::unique_ptr<HeatSource> source_;
    std::vector<uint64_t> budgets_;
    uint64_t stride_=0;
    std::vector<uint8_t> protected_;
    // RHP16: what the setting derivations are made from. Written by the worker thread (heat) and the epoch thread
    // (transactions), read by evidence and tests, so behind their own lock.
    mutable std::mutex measure_lock_;
    Measured measured_;
    DriftTracker drift_{1};
    uint64_t last_delta_poll_ns_=0, first_delta_poll_ns_=0, first_delta_observations_=0;
    std::optional<CalibrationIdentity> calibration_identity_;
    CalibrationProgressTimeout calibration_progress_;
    CalibrationLatch calibration_latch_; // calibrating report path only; the live policy reads measured() directly
    bool calibration_printed_=false;
    heat::Heat heat_;
    uint64_t consumed_=0;
    MoveHistory history_;
    bool seeded_=false, inflight_=false;
    uint64_t due_ns_=0, cooldown_until_ns_=0, txn_=0, terminal_generation_=0;
    uint64_t started_ns_=0, next_heartbeat_ns_=0;
    std::atomic<uint64_t> last_feed_advance_ns_{0};
    heat::Plan pending_plan_;
    std::map<std::pair<uint32_t,uint32_t>,Negative> negatives_;
    Evidence evidence_;
    std::mutex lock_;
    std::condition_variable cv_;
    bool stop_=false, queued_=false, ready_=false, evaluating_=false;
    // RHP16: calibrating mode proposes only probes (probe.h) until the record settles, then adopts derived settings.
    ProbeRamp ramp_;
    std::optional<Settings> pending_adopt_;   // guarded by lock_; applied by submit between epochs
    std::string pending_digest_;
    Snapshot job_;
    Result result_;
    std::thread worker_;
    static uint64_t add_saturating(uint64_t a,uint64_t b) {
        return b > UINT64_MAX-a ? UINT64_MAX : a+b;
    }
    uint64_t feed_window_ns() const {
        // Derived solely from mandatory explicit age and poll cadence controls.
        return add_saturating(settings_.cadence_ns,settings_.controls.max_heat_age_ns);
    }
    // Bound post-move judgment by the gate's own k routed-row windows at the
    // measured row rate, plus one observed heat gap. Missing rate/window data
    // falls back to the mandatory heat-age limit; never wait indefinitely.
    uint64_t effect_post_wait_ns() const {
        const Measured m=measured();
        const double rows_per_s=m.effect.sampled_rows_per_s;
        if(!settings_.effect_window_samples || !settings_.effect_min_quiet_windows ||
           !std::isfinite(rows_per_s) || rows_per_s<=0)
            return settings_.controls.max_heat_age_ns;
        const long double duration=std::ceil(
            (static_cast<long double>(settings_.effect_window_samples)*
             static_cast<long double>(settings_.effect_min_quiet_windows)*1000000000.0L)/
            static_cast<long double>(rows_per_s));
        const uint64_t windows=duration>=static_cast<long double>(UINT64_MAX)?
            UINT64_MAX:uint64_t(duration);
        const double measured_gap=m.delta_gap_ns.quantile(0.5);
        const uint64_t gap=std::isfinite(measured_gap) && measured_gap>0 ?
            (measured_gap>=static_cast<double>(UINT64_MAX)?UINT64_MAX:
             uint64_t(std::ceil(measured_gap))) :
            settings_.controls.max_heat_age_ns;
        return add_saturating(windows,gap);
    }
    void effect_unjudgeable(const char* reason) {
        effect_.abort();
        effect_post_started_ns_=0;
        effect_post_deadline_ns_=0;
        pending_plan_={};
        ++evidence_.effect_undecided;
        record_no_change(reason);
    }
    bool no_live_feed(uint64_t now_ns) const {
        const uint64_t advanced=last_feed_advance_ns_.load(std::memory_order_acquire);
        const uint64_t since=advanced ? advanced : started_ns_;
        return started_ns_ && now_ns>=add_saturating(since,feed_window_ns());
    }
    void prune_expired(uint64_t now_ns) {
        bool changed=false;
        for(auto it=negatives_.begin();it!=negatives_.end();)
            if(now_ns>=it->second.until_ns) {
                it=negatives_.erase(it);
                changed=true;
            } else ++it;
        if(changed)++terminal_generation_; // expired cache snapshot invalidates queued work
    }
    void record_no_change(const std::string& why) {
        ++evidence_.no_change;
        ++evidence_.reasons[why.empty()?"unspecified":why];
    }
    Result evaluate(const Snapshot& copy) {
        Result r;
        r.owners=copy.owners;
        r.terminal_generation=copy.terminal_generation;
        timespec rt{};
        if(clock_gettime(CLOCK_REALTIME,&rt)!=0 || rt.tv_sec<0) {
            r.reason="realtime_clock";return r;
        }
        const uint64_t realtime=uint64_t(rt.tv_sec)*1000000000ULL+uint64_t(rt.tv_nsec);
        HeatDelta delta{};
        std::string why;
        // Poll timestamp is sampled after queue delays, not at job capture.
        const uint64_t poll_now=clock_.now_ns();
        if(!poll_now) {r.reason="monotonic_clock";return r;}
        r.valid_until_ns=poll_now;
        const auto status=source_->poll(poll_now,realtime,&delta,&why);
        if(source_->authenticated_histogram_file() &&
           delta.file_advanced && status!=HeatPoll::INVALID)
            last_feed_advance_ns_.store(poll_now,std::memory_order_release);
        if(status==HeatPoll::INVALID) {r.reason="heat_invalid";return r;}
        if(status==HeatPoll::BASELINE) {
            // A discontinuity invalidates prior coverage. Rebase, never
            // pretend missing observations were consumed as a fresh delta.
            heat_=heat::Heat(copy.owners.layers,copy.owners.experts,
                             settings_.controls.half_life_observations);
            consumed_=delta.observation_count;
            reset_drift();
            r.reason="heat_baseline";return r;
        }
        if(status==HeatPoll::UNCHANGED) {r.reason="heat_unchanged";return r;}
        const bool unwatermarked=!delta.complete_observations;
        if(unwatermarked &&
           !(settings_.accept_unwatermarked_heat &&
             delta.provenance==HeatProvenance::ENGINE_HISTOGRAM_FILE &&
             source_->authenticated_histogram_file())) {
            r.reason="heat_unwatermarked";return r;
        }
        if(delta.age_ns>settings_.controls.max_heat_age_ns) {
            heat_=heat::Heat(copy.owners.layers,copy.owners.experts,
                             settings_.controls.half_life_observations);
            consumed_=delta.observation_count;
            reset_drift();
            r.reason="heat_stale";return r;
        }
        // Absolute expiry uses original file observation age at the poll.
        r.valid_until_ns=add_saturating(
            poll_now,settings_.controls.max_heat_age_ns-delta.age_ns);
        if(!consume_heat(delta,&heat_,&consumed_,
                         settings_.accept_unwatermarked_heat)) {
            r.reason="heat_invalid_coverage";return r;
        }
        {
            std::lock_guard<std::mutex> guard(measure_lock_);
            measured_.accepted_heat_delta(delta.complete_observations);
            if(last_delta_poll_ns_ && poll_now>last_delta_poll_ns_)
                measured_.delta_gap_ns.add(double(poll_now-last_delta_poll_ns_));
            last_delta_poll_ns_=poll_now;
            measured_.source_observations=delta.observation_count;
            if (!first_delta_poll_ns_) {
                first_delta_poll_ns_=poll_now;
                first_delta_observations_=delta.observation_count;
                measured_.rate_basis_observations=delta.observation_count;
            } else if (poll_now>first_delta_poll_ns_ && delta.observation_count>first_delta_observations_) {
                const unsigned __int128 numerator=
                    static_cast<unsigned __int128>(delta.observation_count-first_delta_observations_)*1000000000ull;
                measured_.observation_rate_per_s=
                    double(numerator)/double(poll_now-first_delta_poll_ns_);
            }
            // Observation-spaced retention: base spacing is the observed
            // route rate over one evaluation cadence, distributed across the
            // measured drift ring. When that ring fills, DriftTracker
            // coarsens by pairs so the horizon grows independent of cadence.
            const long double base=std::ceil(
                static_cast<long double>(measured_.observation_rate_per_s)*
                static_cast<long double>(settings_.cadence_ns)/
                (1000000000.0L*std::max<size_t>(drift_.capacity(),1)));
            const uint64_t spacing=!std::isfinite(base) || base<1 ? 1 :
                base>=static_cast<long double>(UINT64_MAX) ? UINT64_MAX : uint64_t(base);
            drift_.add(std::vector<double>(delta.counts.begin(),delta.counts.end()),
                       delta.observation_count,spacing);
            measured_.drift_half_life_observations=drift_.half_life_observations();
            measured_.drift_horizon_observations=drift_.horizon_observations();
            {
                const auto curve=drift_.curve();
                measured_.drift_overlap_nearest=curve.empty()?0.0:curve.back().overlap;
                measured_.drift_overlap_farthest=curve.empty()?0.0:curve.front().overlap;
            }
            measured_.drift_intervals=drift_.intervals();
            measured_.drift_capacity=drift_.capacity();
            // The error and its population come from the same pooled intervals of one drift half-life, never the decayed heat
            // (calibrating heat has no memory beyond its latest window) and never extrapolated; absent until the half-life is seen.
            const DriftTracker::Marginal marginal=drift_.marginal();
            measured_.marginal_error=marginal.error;
            measured_.marginal_observations=marginal.observations;
        }
        r.unwatermarked=unwatermarked;
        const size_t n=copy.owners.owner.size();
        std::vector<uint64_t> physical(n,stride_);
        std::vector<LedgerView> ledgers;
        if(!derive_active_ledgers(copy.owners,physical,budgets_,stride_,
                                  &ledgers,&why)) {
            r.reason="ledger_invalid";return r;
        }
        std::vector<ExpertView> experts(n);
        for(size_t i=0;i<n;++i) {
            auto& e=experts[i];
            e.bytes=stride_;
            e.last_move_ns=copy.last_move[i];
            e.protected_expert=!copy.owners.runtime[i] || protected_[i];
            e.target_eligible.assign(copy.owners.helpers,0);
            const int32_t from=copy.owners.owner[i];
            if(from<0) continue; // never move engine-local experts
            // Learned eligibility is optimistic. The receiving helper's
            // immutable frozen slot and private physical reservation remain
            // authoritative: v23 fail-closes a refused destination.
            for(uint32_t d=0;d<copy.owners.helpers;++d) {
                const auto it=copy.excluded.find({uint32_t(i),d});
                const bool banned=it!=copy.excluded.end() && poll_now<it->second.until_ns;
                e.target_eligible[d]=uint8_t(d==uint32_t(from) ||
                   (!e.protected_expert && budgets_[d]>=stride_ && !banned));
            }
        }
        heat::Input input;
        if(!build_input(copy.owners,experts,ledgers,heat_,delta,copy.controls,
                        poll_now,copy.cooldown_until_ns,false,&input,
                        &why,settings_.accept_unwatermarked_heat)) {
            r.reason="input_invalid";return r;
        }
        r.evaluated=true;
        r.plan=heat::propose(input,settings_.head_shares);
        if(!r.plan.valid)r.reason="plan_invalid";
        else if(r.plan.no_change) {
            if(poll_now<copy.cooldown_until_ns)r.reason="abort_cooldown";
            else if(r.plan.heat_total==0)r.reason="flat_heat";
            else r.reason="no_improvement_or_margin";
        }
        return r;
    }
    void loop() {
        for(;;) {
            Snapshot copy;
            {
                std::unique_lock<std::mutex> guard(lock_);
                cv_.wait(guard,[&] {return stop_||queued_;});
                if(stop_)return;
                copy=std::move(job_);
                queued_=false;
                evaluating_=true;
            }
            Result res=evaluate(copy);
            {
                std::lock_guard<std::mutex> guard(lock_);
                evaluating_=false;
                if(stop_)return;
                result_=std::move(res);
                ready_=true;
            }
        }
    }
public:
    // Each barrier is independent, so a terminal transaction, cooldown,
    // heat expiry or live ban is rechecked against the CURRENT state.
    static const char* proposal_rejection(
        uint64_t result_generation,uint64_t current_generation,
        uint64_t valid_until_ns,uint64_t now_ns,uint64_t cooldown_until_ns,
        const heat::Plan& plan,
        const std::map<std::pair<uint32_t,uint32_t>,Negative>& negatives) {
        if(result_generation!=current_generation)return "stale_terminal_generation";
        if(now_ns<cooldown_until_ns)return "abort_cooldown";
        if(!valid_until_ns || now_ns>=valid_until_ns)return "heat_expired_before_proposal";
        for(const auto& move:plan.delta) {
            if(move.to<0)return "invalid_destination";
            const auto it=negatives.find({move.expert,uint32_t(move.to)});
            if(it!=negatives.end() && now_ns<it->second.until_ns)
                return "negative_destination";
        }
        return nullptr;
    }
    Driver(Settings settings,std::unique_ptr<HeatSource> source,
           std::vector<uint64_t> budgets,uint64_t stride,
           std::vector<uint8_t> protected_experts,const r3::epoch::Clock& clock,
            ServiceSource* service=nullptr,
            std::optional<CalibrationIdentity> calibration_identity=std::nullopt)
        :settings_(std::move(settings)),clock_(clock),service_(service),
         effect_({settings_.effect_window_samples,settings_.effect_min_quiet_windows,
                  settings_.effect_noise_multiplier}),source_(std::move(source)),
         budgets_(std::move(budgets)),stride_(stride),
         protected_(std::move(protected_experts)),
          calibration_identity_(std::move(calibration_identity)),
         heat_(uint32_t(protected_.size()),1,settings_.controls.half_life_observations) {
        // Heat shape is replaced with the coherent ACTIVE layout at first
        // capture; no constructor accesses shared memory.
        reset_drift();
        measured_.effect_required_quiet_windows=settings_.effect_gate||settings_.calibrating?settings_.effect_min_quiet_windows:0;
        measured_.effect_cadence_ns=settings_.cadence_ns;
        if(settings_.calibrating)ramp_=ProbeRamp(stride_,budgets_);
    }
    ~Driver() { stop(); }
    // The hot set the drift is measured on: as many experts as the tail helper holds.
    size_t hot_set_k() const {return (budgets_.empty()||!stride_)?0:size_t(budgets_.back()/stride_);}
    void reset_drift() {
        std::lock_guard<std::mutex> guard(measure_lock_);
        drift_=DriftTracker(std::max<size_t>(hot_set_k(),1));
        measured_.drift_half_life_observations=0;measured_.drift_horizon_observations=0;measured_.marginal_error=0;
        measured_.hot_set_k=hot_set_k();
        measured_.drift_intervals=0;measured_.drift_capacity=drift_.capacity();
        measured_.marginal_observations=0;measured_.source_observations=0;measured_.observation_rate_per_s=0;
        ++measured_.drift_generation;measured_.rate_basis_observations=0;
        last_delta_poll_ns_=0;first_delta_poll_ns_=0;first_delta_observations_=0;
    }
    Measured measured() const {std::lock_guard<std::mutex> guard(measure_lock_);return measured_;}
    Driver(const Driver&)=delete;
    Driver& operator=(const Driver&)=delete;
    bool start() {
        if(!settings_.enabled)return true;
        // A calibrating driver must be able to probe and to report what it measured.
        if(settings_.calibrating && (!ramp_.usable() || !calibration_identity_ || !service_))return false;
        if(!source_ || !stride_ || budgets_.empty() || !controls_valid(settings_.controls) ||
           settings_.cadence_ns==0 || settings_.abort_cooldown_ns==0 ||
           settings_.learned_eligibility_ttl_ns==0 ||
           (settings_.effect_gate &&
               (!service_ || !effect_.valid() || !settings_.effect_revert_ttl_ns)) ||
           budgets_.size()!=settings_.head_shares.size()) return false;
        started_ns_=clock_.now_ns();
        if(!started_ns_)return false;
        next_heartbeat_ns_=add_saturating(started_ns_,feed_window_ns());
        worker_=std::thread([this]{loop();});
        return true;
    }
    bool running() const {return worker_.joinable();}
    void stop() {
        {
            std::lock_guard<std::mutex> guard(lock_);
            stop_=true;
            queued_=false;
        }
        cv_.notify_all();
        if(worker_.joinable())worker_.join();
    }
    const Evidence& evidence() const {return evidence_;}
    /* Replace the settings with `next` at the next epoch boundary: when no transaction is in flight and no evaluation is
     * running or waiting. The helper's own worker thread keeps running; nothing restarts. False when `next` is not a
     * complete, valid policy for this driver's helpers. */
    bool adopt(Settings next,const std::string& digest=std::string()) {
        if(!next.enabled || next.calibrating || !controls_valid(next.controls) || next.cadence_ns==0 || next.abort_cooldown_ns==0 ||
           next.learned_eligibility_ttl_ns==0 || next.head_shares.size()!=budgets_.size() ||
           (next.effect_gate && (!service_ || !next.effect_revert_ttl_ns ||
                                 !EffectGate({next.effect_window_samples,next.effect_min_quiet_windows,
                                              next.effect_noise_multiplier}).valid())))
            return false;
        std::lock_guard<std::mutex> guard(lock_);
        pending_adopt_=std::move(next);
        pending_digest_=digest;
        return true;
    }
    bool adoption_pending() {
        std::lock_guard<std::mutex> guard(lock_);
        return pending_adopt_.has_value();
    }
    bool calibrating() const {return settings_.calibrating;}
    void heartbeat(uint64_t now_ns) {
        if (settings_.enabled && started_ns_ && calibration_identity_ && !calibration_printed_) {
            // Sample the SAME published tail slots used by EffectGate, at the
            // existing CPU epoch heartbeat (~2 ms), not at the much slower
            // proposal cadence. No GPU query or additional collector thread.
            ServiceSnapshot tail{};
            const bool service_ok=service_ && service_->snapshot(&tail);
            bool overlapping_rows=false;
            if(service_ok) {
                if(last_relative_service_valid_)
                    for(unsigned i=0;i<2;++i) {
                        const auto& current=tail.lane[i];
                        const auto& prior=last_relative_service_.lane[i];
                        if(current.relative && current.rows>prior.rows &&
                           current.reference_rows>prior.reference_rows)
                            overlapping_rows=true;
                    }
                // Preserve the interval baseline through staggered updates:
                // tail rows and peer rows need not advance on the same 2 ms tick.
                if(overlapping_rows || !last_relative_service_valid_)
                    last_relative_service_=tail;
                last_relative_service_valid_=true;
            } else last_relative_service_valid_=false;
            if(service_ok) {
                std::array<WindowNoiseTracker::Counts,2> counters{};
                for(unsigned i=0;i<2;++i)
                    counters[i]={tail.lane[i].samples,tail.lane[i].rows,tail.lane[i].time_ns,
                                 tail.lane[i].reference_rows,tail.lane[i].reference_time_ns};
                window_noise_.add(counters);
            } else window_noise_.reset(); // never bridge a missing/stale slot
            if(!next_window_noise_check_ns_ || now_ns>=next_window_noise_check_ns_) {
                auto ladder=window_noise_.ladder();
                {
                    std::lock_guard<std::mutex> guard(measure_lock_);
                    measured_.effect_window_noise_ladder=std::move(ladder);
                }
                next_window_noise_check_ns_=add_saturating(now_ns,settings_.cadence_ns);
                // The adaptive ring can coarsen after its first measurement;
                // publish the latest measured basis every policy cadence.
                // What the verdict will use: a lapsed group is shown as the latch holds it, so the owner does not see a group
                // that is held flicker between present and absent.
                const Measured current=measured();
                calibration_latch_.observe(current);
                const Measured shown=calibration_latch_.apply(current);
                const auto live_drift=calibration_drift_progress(shown);
                std::fputs(calibration_report_line("RHP19_DRIFT_PROGRESS_JSON " + live_drift.dump()).c_str(),stderr);
                // The same cadence, the owner's progress view: what is measured, what is absent and why, the drift overlap, the transactions.
                std::fputs(calibration_report_line("RHP16_CALIBRATION_STATUS_JSON " + calibration_status(shown).dump()).c_str(),stderr);
            }
            const Measured live=measured();
            calibration_latch_.observe(live);
            const Measured m=calibration_latch_.apply(live);
            const bool heat_timing_ready=m.accepted_heat_deltas &&
                m.delta_gap_ns.total() && m.delta_gap_ns.max()>0 &&
                m.drift_intervals>0;
            effect_signal_timeout_.observe(service_ && service_->active_publishers(),
                                           overlapping_rows,now_ns,heat_timing_ready);
            // A published tail lane without ANY peer rows cannot produce a
            // relative verdict on that lane, even if another lane is usable.
            // No quiet ladder can fix this layout mismatch.
            const bool structural_unjudgeable=service_ok &&
                service_->active_publishers() &&
                (tail.unjudgeable_tail_lane[0] || tail.unjudgeable_tail_lane[1]);
            const bool effect_timed_out=effect_signal_timeout_.expired(
                now_ns,m,settings_.cadence_ns,settings_.controls.max_heat_age_ns);
            const bool effect_missing=structural_unjudgeable || effect_timed_out;
            const auto missing=calibration_missing_planner(m);
            const bool effect_waiting=missing.empty() && !effect_missing &&
                !calibration_settled(m,false,false);
            std::string waiting;
            if(calibration_progress_.observe(m,missing,now_ns,effect_waiting,&waiting))
                std::fputs(calibration_report_line(waiting).c_str(),stderr);
            const bool effect_stalled=calibration_progress_.effect_expired(
                now_ns,m,settings_.cadence_ns,settings_.controls.max_heat_age_ns);
            const bool effect_absent=effect_missing || effect_stalled;
            const EffectAbsence absence=effect_absent ? classify_effect_absence(structural_unjudgeable,tail.unjudgeable_tail_lane[1],
                                                                               effect_timed_out,effect_stalled) : EffectAbsence{};
            const std::string& effect_reason=absence.reason;
            const bool planner_timed_out=calibration_progress_.expired(
                now_ns,m,settings_.cadence_ns,settings_.controls.max_heat_age_ns);
            if (calibration_settled(m,effect_absent,
                                    structural_unjudgeable && !effect_timed_out) ||
                planner_timed_out) {
                if(planner_timed_out)
                    std::fprintf(stderr,
                        "policy calibration: planner evidence stalled (%s); emitting partial record\n",
                        calibration_waiting_message(missing).c_str());
                std::time_t now=std::time(nullptr);
                std::tm utc{};
                char date[11]{};
                if (now>=0 && ::gmtime_r(&now,&utc) &&
                    std::strftime(date,sizeof(date),"%Y-%m-%d",&utc)) {
                    const auto row=calibration_record(m,*calibration_identity_,date,
                                                      effect_absent,effect_reason,planner_timed_out,
                                                      calibration_latch_.provenance(live));
                    if(effect_absent)
                        std::fprintf(stderr,
                            "policy calibration: effect unjudgeable (%s); effect quantities absent\n",
                            effect_reason.c_str());
                    const auto reasons=calibration_unqualified_reasons(
                        planner_timed_out,calibration_waiting_message(missing),absence);
                    if(reasons.empty())
                        std::fprintf(stderr,"RHP16_CALIBRATION_JSON %s\n",row.dump().c_str());
                    else // reported with its reasons, never filed, and no derived policy is adopted from it
                        std::fputs(calibration_unqualified_line(row,reasons).c_str(),stderr);
                    std::fflush(stderr);
                    calibration_printed_=true; // exactly once per helper run
                    if(settings_.calibrating && reasons.empty())request_adoption(row);
                }
            }
        }
        if(!settings_.enabled || !started_ns_ || now_ns<next_heartbeat_ns_)return;
        if(no_live_feed(now_ns))
            std::fprintf(stderr,
                "policy no_live_feed=1 window_ns=%llu (engine needs R3_MOE_WORKER_HISTOGRAM_PERIOD_S)\n",
                (unsigned long long)feed_window_ns());
        next_heartbeat_ns_=add_saturating(now_ns,feed_window_ns());
    }
    // The calibrated record, derived with the SAME function the owner uses (worker_policy_derive.h). A record that cannot
    // derive (partial planner evidence) leaves the static placement in place and says why.
    void request_adoption(const nlohmann::json& row) {
        try {
            const auto& measurements=row.at("measurements");
            const auto absent=row.contains("absent")?row.at("absent"):nlohmann::json::object();
            const auto values=derive::derive_policy_values(
                measurements,absent,settings_.objective_effect_windows,
                settings_.objective_false_revert_rate_ppm,stride_,budgets_);
            Settings next;
            std::string error;
            if(!next.derived_from(values,settings_,&error))throw std::runtime_error(error);
            if(!adopt(std::move(next),derive::policy_digest(values)))
                throw std::runtime_error("derived settings are not valid for this helper set");
        } catch(const std::exception& e) {
            std::fprintf(stderr,"policy calibration: derived policy not adopted, static placement kept: %s\n",e.what());
            std::fflush(stderr);
        }
    }
    // Epoch thread only, with nothing in flight: swap in the pending settings while the evaluation worker is idle.
    void apply_adoption() {
        std::string digest;
        {
            std::lock_guard<std::mutex> guard(lock_);
            if(!pending_adopt_ || queued_ || ready_ || evaluating_)return;
            settings_=std::move(*pending_adopt_);
            pending_adopt_.reset();
            digest=std::move(pending_digest_);
            heat_.half_life_observations=settings_.controls.half_life_observations;
        }
        effect_=EffectGate({settings_.effect_window_samples,settings_.effect_min_quiet_windows,
                            settings_.effect_noise_multiplier});
        effect_post_started_ns_=effect_post_deadline_ns_=0;
        {
            std::lock_guard<std::mutex> guard(measure_lock_);
            measured_.effect_required_quiet_windows=settings_.effect_gate||settings_.calibrating?settings_.effect_min_quiet_windows:0;
            measured_.effect_cadence_ns=settings_.cadence_ns;
        }
        negatives_.clear();
        ++terminal_generation_;
        due_ns_=0;
        std::fprintf(stderr,"RHP16_POLICY_ACTIVE %s\n",digest.c_str());
        std::fflush(stderr);
    }
    size_t negative_count(uint64_t now_ns) const {
        size_t n=0;
        for(const auto& [key,entry]:negatives_)if(now_ns<entry.until_ns)++n;
        return n;
    }
    void stop_cycle() {cycle_=Cycle::none;cycle_off_=true;cycle_flight_=false;}
    uint64_t cost_samples(const Measured& m) const {
        return m.transaction_ns.total()+m.slowest_helper_copy_bps.total()+m.lane_lost_ns.total();
    }
    // Begin one restore/re-apply pair of the probe that just committed, when a cost series still needs samples.
    void maybe_begin_cycle(const OwnerSnapshot& active,const Measured& m) {
        if(!settings_.calibrating || cycle_off_ || cycle_!=Cycle::none || calibration_printed_ || !pending_plan_.valid ||
           pending_plan_.delta.empty() || !calibration_cost_unresolved(m))return;
        cycle_plan_=pending_plan_;
        cycle_after_=active;
        cycle_progress_=cost_samples(m);
        cycle_=Cycle::restore;
        std::lock_guard<std::mutex> guard(measure_lock_);
        measured_.probe_cycle_bytes=uint64_t(cycle_plan_.delta.size())*stride_;
    }
    // One cycle transaction closed. A verified restore is followed by the re-apply; a verified re-apply ends the pair and begins
    // another only while a cost series is unresolved AND the pair just finished added a cost sample (otherwise nothing more can come
    // from cycling, and the progress watchdog reports what is missing). Any mismatch or abort stops the cycle for good: no retry.
    void advance_cycle(HistoryObservation obs,const OwnerSnapshot& active,const Measured& m) {
        cycle_flight_=false;
        if(obs!=HistoryObservation::COMMITTED) {
            ++evidence_.probe_cycle_aborts;
            record_no_change(cycle_==Cycle::restore?"probe_cycle_restore_aborted":"probe_cycle_reapply_aborted");
            stop_cycle();return;
        }
        if(cycle_==Cycle::restore) {
            if(active.owner!=cycle_before_.owner || active.runtime!=cycle_before_.runtime ||
               active.epoch!=cycle_after_.epoch+1) {
                record_no_change("probe_cycle_restore_verification_failed");stop_cycle();return;
            }
            cycle_current_=active;
            cycle_=Cycle::reapply;
            return;
        }
        if(active.owner!=cycle_after_.owner || active.runtime!=cycle_after_.runtime ||
           active.epoch!=cycle_current_.epoch+1) {
            record_no_change("probe_cycle_reapply_verification_failed");stop_cycle();return;
        }
        cycle_after_=active;
        ++evidence_.probe_cycles;
        const uint64_t now_samples=cost_samples(m);
        if(!calibration_cost_unresolved(m) || calibration_printed_) {cycle_=Cycle::none;return;}
        if(now_samples<=cycle_progress_) {stop_cycle();return;}
        cycle_progress_=now_samples;
        cycle_=Cycle::restore;
    }
    // Restore a whole earlier ACTIVE generation through the same Controller protocol, not a best-effort inverse delta: the active
    // generation must be exactly `expect` (epoch, digest, owners) with `runtime` as its ready slots; `target` is the owner map to stage.
    // Used by the effect gate's revert (cycle=false: behaviour unchanged) and by the calibrating probe cycle (cycle=true).
    bool submit_owner_restore(void* map,r3::epoch::Controller& controller,uint64_t now_ns,const OwnerSnapshot& expect,
                              const std::vector<int32_t>& target,const std::vector<uint8_t>& runtime,bool cycle) {
        OwnerSnapshot active;
        if(!capture_owners(map,&active) ||
           active.epoch!=expect.epoch ||
           active.digest!=expect.digest ||
           active.owner!=expect.owner ||
           active.runtime!=runtime ||
           !r3::epoch::stage_same_map_generation(map)) {
            if(cycle) {stop_cycle();record_no_change("probe_cycle_active_mismatch");return true;}
            revert_failed_=true;revert_requested_=false;
            record_no_change("effect_revert_active_mismatch");return true;
        }
        const uint32_t dest=1u-controller.control().active_slot;
        auto* owners=moe_shm::generation_map(map,dest);
        for(size_t i=0;i<target.size();++i) {
            if(target[i]<-1 ||
               target[i]>=int32_t(active.helpers)) {
                if(cycle) {stop_cycle();record_no_change("probe_cycle_invalid_owner");}
                else {revert_failed_=true;revert_requested_=false;record_no_change("effect_revert_invalid_owner");}
                return controller.reject_staging(r3::epoch::FaultCode::INVALID_MAP);
            }
            owners[i]=target[i]<0?moe_shm::kOwnerLocal:uint8_t(target[i]);
        }
        auto* gh=moe_shm::generation_header(map,dest);
        gh->digest=moe_shm::generation_digest(map,dest);
        if(!gh->digest || gh->digest==active.digest ||
           !controller.propose(gh->digest)) {
            if(cycle) {stop_cycle();record_no_change("probe_cycle_proposal_refused");}
            else {revert_failed_=true;revert_requested_=false;record_no_change("effect_revert_proposal_refused");}
            return controller.reject_staging(r3::epoch::FaultCode::DEVICE);
        }
        inflight_=true;
        txn_=controller.control().transaction_id;
        if(cycle) {cycle_flight_=true;return true;}
        revert_requested_=false;reverting_=true;
        ++evidence_.proposed;
        ++evidence_.effect_revert_attempts;
        due_ns_=add_saturating(now_ns,settings_.cadence_ns);
        return true;
    }
    // Calibrating only: the quiet-window effect statistics, read from the published service windows and written nowhere else. A window
    // that spans a transaction (in flight, or a probe cycle half done) is not quiet, so the anchor is dropped for it. Nothing here
    // reaches the owner map, the controller or the placement counters.
    void observe_calibration_effect(bool disturbed,uint64_t now_ns) {
        if(!settings_.enabled || !settings_.calibrating || settings_.effect_gate || calibration_printed_)return;
        ServiceSnapshot service{};
        if(disturbed || !service_ || !service_->snapshot(&service)) {effect_.clear_quiet();return;}
        effect_.quiet(service,now_ns);
        std::lock_guard<std::mutex> guard(measure_lock_);
        measured_.effect=effect_.observed();
    }
    bool submit(void* map,r3::epoch::Controller& controller,uint64_t now_ns) {
        observe_calibration_effect(!controller.can_propose() || inflight_ || cycle_!=Cycle::none,now_ns);
        if(!settings_.enabled || !controller.can_propose() || inflight_)return true;
        if(cycle_==Cycle::none)apply_adoption();
        if(settings_.effect_gate && !revert_failed_) {
            ServiceSnapshot service{};
            const bool service_ok=service_ && service_->snapshot(&service);
            if(effect_.waiting()) {
                // Every tail lane carrying work requires a peer reference.
                // A missing reference is not evidence of regression.
                const bool no_peer=service_ok &&
                    (service.unjudgeable_tail_lane[0] ||
                     service.unjudgeable_tail_lane[1]);
                const bool timed_out=effect_post_started_ns_ &&
                    now_ns>=effect_post_deadline_ns_;
                if(no_peer)effect_unjudgeable("effect_post_no_peer_reference");
                else if(timed_out)effect_unjudgeable("effect_post_signal_timeout");
                else if(service_ok) {
                    // Post-commit publication may be temporarily missing.
                    // Anchor at its first valid sample, but retain the
                    // original closed-transaction deadline.
                    if(!effect_.post_committed())effect_.committed(service);
                    const auto verdict=effect_.judge(service);
                    if(verdict==EffectVerdict::INVALID)
                        effect_unjudgeable("effect_post_signal_invalid");
                    else if(verdict!=EffectVerdict::WAITING) {
                        effect_post_started_ns_=0;
                        effect_post_deadline_ns_=0;
                        ++evidence_.effect_windows_judged;
                        evidence_.effect_noise_floor=effect_.noise_floor();
                        evidence_.effect_last_ratio=effect_.last_ratio();
                        if(verdict==EffectVerdict::WORSE) {
                            for(const auto& m:pending_plan_.delta) {
                                auto& entry=negatives_[{m.expert,uint32_t(m.to)}];
                                entry={now_ns,add_saturating(now_ns,
                                       settings_.effect_revert_ttl_ns),kMeasuredWorseReason};
                                ++evidence_.learned_ineligible;
                            }
                            ++terminal_generation_;
                            revert_requested_=true;
                        } else if(verdict==EffectVerdict::KEPT) {
                            ++evidence_.effect_kept;
                            pending_plan_={};
                        } else {
                            ++evidence_.effect_undecided;
                            pending_plan_={};
                        }
                    }
                } else record_no_change("effect_signal_unavailable");
                // WAITING gates only proposals, never heat or drift polling.
            } else if(!revert_requested_ && service_ok) {
                effect_.quiet(service,now_ns);
                evidence_.effect_noise_floor=effect_.noise_floor();
            } else if(!service_ok) record_no_change("effect_signal_unavailable");
            {
                std::lock_guard<std::mutex> guard(measure_lock_);
                measured_.effect=effect_.observed();
            }
            if(revert_requested_)
                return submit_owner_restore(map,controller,now_ns,revert_after_,revert_before_.owner,revert_before_.runtime,false);
        }
        if(settings_.calibrating && cycle_!=Cycle::none) {
            // A restore never starts once the record is out; a started pair always finishes on the re-applied placement.
            if(calibration_printed_ && cycle_==Cycle::restore)stop_cycle();
            else if(cycle_==Cycle::restore)
                return submit_owner_restore(map,controller,now_ns,cycle_after_,cycle_before_.owner,cycle_before_.runtime,true);
            else
                return submit_owner_restore(map,controller,now_ns,cycle_current_,cycle_after_.owner,cycle_after_.runtime,true);
        }
        // No shared-map walk on every 2 ms control-plane tick while the CPU
        // job is pending, before cadence, or during a post-abort cooldown.
        {
            std::lock_guard<std::mutex> guard(lock_);
            if(!ready_ && (queued_ || now_ns<due_ns_ ||
                           now_ns<cooldown_until_ns_))return true;
        }
        prune_expired(now_ns);
        OwnerSnapshot active;
        if(!capture_owners(map,&active)) {record_no_change("active_snapshot");return true;}
        if(active.owner.size()!=protected_.size() || active.helpers!=budgets_.size())
            {record_no_change("shape_mismatch");return true;}
        if(!seeded_) {
            if(!history_.reset(active,controller.control().transaction_id))return false;
            heat_=heat::Heat(active.layers,active.experts,
                             settings_.controls.half_life_observations);
            seeded_=true;
        }
        Result result;
        bool got=false;
        {
            std::lock_guard<std::mutex> guard(lock_);
            if(ready_) {result=std::move(result_);ready_=false;got=true;}
        }
        bool probe_wanted=false;
        if(got && settings_.calibrating) {
            const auto missing=calibration_missing_planner(measured());
            probe_wanted=!calibration_printed_ && probe_ready(missing) && probe_needed(missing);
            // A probe size that yields no plan is too small to move a group: ramp up, never past the byte budget.
            if(probe_wanted && result.evaluated && result.plan.valid &&
               (result.reason=="no_improvement_or_margin" ||
                (!result.plan.no_change && !probe_acceptable(result.plan,active.helpers))))
                ramp_.grow();
        }
        if(got) {
            if(result.unwatermarked)evidence_.unwatermarked_heat=true;
            if(result.evaluated)++evidence_.evaluated;
            if(settings_.calibrating && result.reason.empty() && !probe_wanted)record_no_change("probe_idle");
            else if(!result.reason.empty())record_no_change(result.reason);
            else if(result.owners.epoch!=active.epoch ||
                    result.owners.digest!=active.digest ||
                    result.owners.owner!=active.owner)record_no_change("stale_owner_snapshot");
            else if(!result.plan.valid || result.plan.no_change ||
                    !heat::delta_matches(result.plan,active.owner) ||
                    result.plan.delta.empty())record_no_change("invalid_delta");
            else if(settings_.calibrating && !probe_acceptable(result.plan,active.helpers))
                record_no_change("probe_no_tail_gain");
            else if(const char* reject=proposal_rejection(
                        result.terminal_generation,terminal_generation_,
                        result.valid_until_ns,clock_.now_ns(),cooldown_until_ns_,
                        result.plan,negatives_))
                record_no_change(reject);
            else if(settings_.effect_gate && revert_failed_)
                record_no_change("effect_revert_blocked");
            else if(settings_.effect_gate &&
                    !effect_.ready(clock_.now_ns(),settings_.controls.max_heat_age_ns))
                record_no_change("effect_not_calibrated");
            else {
                // Pre-proposal ACTIVE revalidation; one Controller proposal,
                // never direct publication. The full candidate map is staged.
                if(settings_.effect_gate &&
                   !effect_.begin(clock_.now_ns(),settings_.controls.max_heat_age_ns)) {
                    record_no_change("effect_pre_window_stale");return true;
                }
                if(!r3::epoch::stage_same_map_generation(map)) {
                    if(settings_.effect_gate)effect_.abort();
                    return controller.reject_staging(r3::epoch::FaultCode::INVALID_MAP);
                }
                const uint32_t dest_slot=1u-controller.control().active_slot;
                auto* owners=moe_shm::generation_map(map,dest_slot);
                for(const auto& m:result.plan.delta) {
                    if(m.expert>=active.owner.size() || m.to<0 ||
                       m.to>=int32_t(active.helpers) ||
                       active.owner[m.expert]!=m.from ||
                       protected_[m.expert] || !active.runtime[m.expert]) {
                        if(settings_.effect_gate)effect_.abort();
                        return controller.reject_staging(r3::epoch::FaultCode::INVALID_MAP);
                    }
                    owners[m.expert]=uint8_t(m.to);
                }
                auto* gh=moe_shm::generation_header(map,dest_slot);
                gh->digest=moe_shm::generation_digest(map,dest_slot);
                if(!gh->digest || gh->digest==active.digest ||
                   !controller.propose(gh->digest)) {
                    if(settings_.effect_gate)effect_.abort();
                    return controller.reject_staging(r3::epoch::FaultCode::DEVICE);
                }
                if(settings_.effect_gate)revert_before_=active;
                if(settings_.calibrating)cycle_before_=active;
                pending_plan_=std::move(result.plan);
                txn_=controller.control().transaction_id;
                inflight_=true;
                ++evidence_.proposed;
                due_ns_=add_saturating(now_ns,settings_.cadence_ns);
                return true;
            }
        }
        if(now_ns<due_ns_ || now_ns<cooldown_until_ns_)return true;
        {
            std::lock_guard<std::mutex> guard(lock_);
            if(queued_ || ready_)return true;
            job_.owners=std::move(active);
            job_.last_move=history_.times();
            job_.excluded=negatives_;
            job_.terminal_generation=terminal_generation_;
            job_.controls=settings_.calibrating?ramp_.controls(settings_.controls):settings_.controls;
            job_.now_ns=now_ns;
            job_.cooldown_until_ns=cooldown_until_ns_;
            queued_=true;
        }
        due_ns_=add_saturating(now_ns,settings_.cadence_ns);
        cv_.notify_one();
        return true;
    }
    void observe(const r3::epoch::Controller& controller,void* map,uint64_t now_ns) {
        if(!inflight_ || controller.control().transaction_id!=txn_ ||
           !controller.can_propose())return; // REOPENED + CLEANED or no result
        const auto& c=controller.control();
        if(c.journal_index>=2)return;
        const auto& j=controller.journal().entry[c.journal_index];
        if(j.transaction_id!=txn_ || !j.finish_ns)return;
        OwnerSnapshot active;
        if(!capture_owners(map,&active))return;
        const auto obs=history_.observe_closed(j,active,now_ns);
        const bool transaction_was_revert=reverting_;
        const bool cycle_txn=cycle_flight_; // a calibrate probe-cycle transaction: cost series only
        if(obs==HistoryObservation::COMMITTED) {
            const bool was_revert=reverting_;
            if(cycle_txn) {
                // verified by advance_cycle once the cost series include this transaction
            } else if(reverting_) {
                if(active.owner!=revert_before_.owner ||
                   active.runtime!=revert_before_.runtime ||
                   active.epoch!=revert_after_.epoch+1) {
                    revert_failed_=true;
                    record_no_change("effect_revert_verification_failed");
                } else ++evidence_.effect_reverted;
                reverting_=false;
            } else if(settings_.effect_gate) {
                revert_after_=active;
                effect_post_started_ns_=now_ns;
                effect_post_deadline_ns_=add_saturating(now_ns,effect_post_wait_ns());
                ServiceSnapshot service{};
                if(!service_ || !service_->snapshot(&service))
                    record_no_change("effect_commit_signal_unavailable");
                else effect_.committed(service);
            }
            if(cycle_txn) {
                std::lock_guard<std::mutex> guard(measure_lock_);
                ++measured_.probe_cycle_samples;
            } else {
            ++evidence_.committed;
            {
                std::lock_guard<std::mutex> guard(measure_lock_);
                ++measured_.committed_transactions;
                if(!was_revert && pending_plan_.valid && active.helpers &&
                   std::any_of(pending_plan_.delta.begin(),pending_plan_.delta.end(),
                       [&](const auto& move) {
                           const int32_t tail=int32_t(active.helpers-1);
                           return move.from==tail || move.to==tail;
                       }))
                    ++measured_.tail_committed_transactions;
            }
            for(const auto& m:pending_plan_.delta)
                evidence_.bytes_moved=add_saturating(evidence_.bytes_moved,stride_);
            if(!was_revert)
                evidence_.predicted_saving+=pending_plan_.baseline-pending_plan_.predicted;
            }
        } else if(obs==HistoryObservation::ABORTED && cycle_txn) {
            // The cycle's own abort: no placement counter, no learned ineligibility (those belong to the forward move); only the cooldown.
            cooldown_until_ns_=add_saturating(now_ns,settings_.abort_cooldown_ns);
        } else if(obs==HistoryObservation::ABORTED) {
            const bool was_revert=reverting_;
            if(reverting_) {
                reverting_=false;revert_failed_=true;
                ++evidence_.effect_revert_aborts;
                record_no_change("effect_revert_aborted_no_retry");
            } else if(settings_.effect_gate)effect_.abort();
            ++evidence_.aborted;
            cooldown_until_ns_=add_saturating(now_ns,settings_.abort_cooldown_ns);
            if(!was_revert) {
                const uint32_t reason=j.cleanup_fault?j.cleanup_fault:j.fault;
                for(const auto& m:pending_plan_.delta) {
                    auto& entry=negatives_[{m.expert,uint32_t(m.to)}];
                    entry={now_ns,add_saturating(now_ns,
                           settings_.learned_eligibility_ttl_ns),reason};
                    ++evidence_.learned_ineligible;
                }
            } // preserve measured-worse TTL/reason if rollback itself aborts
        } else return; // evidence remains inflight on unverified journal
        if(j.finish_ns>=j.start_ns) {
            const uint64_t elapsed=j.finish_ns-j.start_ns;
            {
                std::lock_guard<std::mutex> guard(measure_lock_);
                if(obs==HistoryObservation::ABORTED)measured_.abort_ns.add(double(elapsed));
                else {
                    measured_.transaction_ns.add(double(elapsed));
                    if(!transaction_was_revert && !cycle_txn && pending_plan_.valid)
                        measured_.tail.commit(pending_plan_.baseline,pending_plan_.predicted);
                    // The moved group: the probe's plan, or (a cycle transaction) the one group the cycle repeats.
                    const auto& moved=cycle_txn?cycle_plan_.delta:pending_plan_.delta;
                    measured_.copy.add(uint64_t(moved.size())*stride_,elapsed);
                    if (!transaction_was_revert) {
                        // READY timing is published by each actual receiving helper,
                        // preserved through CLEANED. Do not substitute the transaction
                        // wall time for an unavailable per-helper DMA measurement.
                        std::vector<uint64_t> expected(active.helpers,0);
                        // The receiving helper is the move's destination; in a cycle's restore it is the move's source.
                        const bool restoring=cycle_txn && cycle_==Cycle::restore;
                        for (const auto& move:moved) {
                            const int32_t receiver=restoring?move.from:move.to;
                            if (receiver>=0 && size_t(receiver)<expected.size())
                                expected[size_t(receiver)]+=stride_;
                        }
                        bool complete=true, any=false;
                        double slowest=0;
                        for (size_t h=0;h<expected.size();++h) {
                            if (!expected[h]) continue;
                            any=true;
                            const auto ack=controller.helper_measurement(uint32_t(h));
                            if (ack.transaction!=txn_ || ack.copy_bytes!=expected[h] ||
                                !ack.copy_ns) {complete=false;break;}
                            const double bps=double(expected[h])*1000000000.0/double(ack.copy_ns);
                            if (!slowest || bps<slowest) slowest=bps;
                        }
                        if (complete && any) measured_.slowest_helper_copy_bps.add(slowest);
                        if (active.helpers) {
                            const auto tail=controller.helper_measurement(active.helpers-1);
                            // Workload series (lane service and per-row time) come from real moves only; a cycle feeds lane loss.
                            if (!cycle_txn && tail.transaction==txn_ && tail.service_ns && tail.service_wall_ns)
                                measured_.tail_lane_service_ns_per_s.add(
                                    double(tail.service_ns)*1000000000.0/
                                    double(tail.service_wall_ns));
                            if (!cycle_txn && tail.transaction==txn_ && tail.service_ns && tail.service_rows)
                                measured_.tail_lane_row_ns.add(
                                    double(tail.service_ns)/double(tail.service_rows));
                            const auto closed=controller.helper_ack(active.helpers-1);
                            if (closed.transaction_id==txn_ &&
                                closed.phase==uint32_t(moe_shm::AckPhase::CLEANED) &&
                                closed.reserved[1]==1)
                                measured_.lane_lost_ns.add(double(closed.reserved[0]));
                        }
                    }
                }
            }
            ++evidence_.transition_samples;
            evidence_.transition_ns_total=add_saturating(evidence_.transition_ns_total,elapsed);
            evidence_.transition_ns_max=std::max(evidence_.transition_ns_max,elapsed);
        }
        if(settings_.calibrating && !transaction_was_revert && !cycle_txn && obs==HistoryObservation::COMMITTED &&
           probe_needed(calibration_missing_planner(measured())))
            ramp_.grow(); // the probe committed but its size did not yield every measurement
        if(settings_.calibrating) {
            const Measured now=measured();
            if(cycle_txn)advance_cycle(obs,active,now);
            else if(obs==HistoryObservation::COMMITTED && !transaction_was_revert)maybe_begin_cycle(active,now);
        }
        ++terminal_generation_; // invalidate results queued before any closed txn
        prune_expired(now_ns);
        inflight_=false;
        if(!settings_.effect_gate || !effect_.waiting())pending_plan_={};
    }
    void report(const void* map,uint32_t helper,uint64_t now_ns) const {
        moe_shm::PlacementControl c{};
        if(!moe_shm::placement_snapshot(map,&c))return;
        std::fprintf(stderr,
            "policy effect_gate=%u effect_window_samples=%llu effect_min_quiet_windows=%llu effect_noise_multiplier=%.6f effect_revert_ttl_ns=%llu windows_judged=%llu kept=%llu reverted=%llu undecided=%llu noise_floor=%.9f last_signal_ratio=%.9f revert_attempts=%llu revert_aborts=%llu revert_blocked=%u\n",
            unsigned(settings_.effect_gate),
            (unsigned long long)settings_.effect_window_samples,
            (unsigned long long)settings_.effect_min_quiet_windows,
            settings_.effect_noise_multiplier,
            (unsigned long long)settings_.effect_revert_ttl_ns,
            (unsigned long long)evidence_.effect_windows_judged,
            (unsigned long long)evidence_.effect_kept,
            (unsigned long long)evidence_.effect_reverted,
            (unsigned long long)evidence_.effect_undecided,
            evidence_.effect_noise_floor,evidence_.effect_last_ratio,
            (unsigned long long)evidence_.effect_revert_attempts,
            (unsigned long long)evidence_.effect_revert_aborts,
            unsigned(revert_failed_));
        std::fprintf(stderr,
            "policy placement helper=%u evaluated=%llu no_change=%llu proposed=%llu committed=%llu aborted=%llu learned_ineligible=%llu cache_active=%zu inflight=%u bytes_moved=%llu predicted_saving=%.6f transition_samples=%llu transition_ns_total=%llu transition_ns_max=%llu unwatermarked_heat=%u no_live_feed=%u active_epoch=%llu active_digest=%016llx\n",
            helper,(unsigned long long)evidence_.evaluated,
            (unsigned long long)evidence_.no_change,
            (unsigned long long)evidence_.proposed,
            (unsigned long long)evidence_.committed,
            (unsigned long long)evidence_.aborted,
            (unsigned long long)evidence_.learned_ineligible,
            negative_count(now_ns),unsigned(inflight_),
            (unsigned long long)evidence_.bytes_moved,
            evidence_.predicted_saving,
            (unsigned long long)evidence_.transition_samples,
            (unsigned long long)evidence_.transition_ns_total,
            (unsigned long long)evidence_.transition_ns_max,
            unsigned(evidence_.unwatermarked_heat),unsigned(no_live_feed(now_ns)),
            (unsigned long long)c.active_epoch,
            (unsigned long long)c.active_digest);
        {
            const Measured m=measured();
            std::fprintf(stderr,
                "policy measure transactions=%llu txn_p50_ns=%.0f txn_p95_ns=%.0f txn_max_ns=%.0f copy_bytes_per_ns=%.6f "
                "aborts=%llu abort_p95_ns=%.0f delta_gaps=%llu delta_gap_p99_ns=%.0f delta_gap_max_ns=%.0f "
                "hot_set_k=%zu drift_half_life_observations=%llu drift_horizon_observations=%llu marginal_relative_error=%.6f\n",
                (unsigned long long)m.transaction_ns.total(),m.transaction_ns.quantile(0.5),
                m.transaction_ns.quantile(0.95),m.transaction_ns.max(),m.copy.bytes_per_ns(),
                (unsigned long long)m.abort_ns.total(),m.abort_ns.quantile(0.95),
                (unsigned long long)m.delta_gap_ns.total(),m.delta_gap_ns.quantile(0.99),
                m.delta_gap_ns.max(),m.hot_set_k,
                (unsigned long long)m.drift_half_life_observations,
                (unsigned long long)m.drift_horizon_observations,m.marginal_error);
        }
        for(const auto& [reason,count]:evidence_.reasons)
            std::fprintf(stderr,"policy no_change_reason=%s count=%llu\n",
                         reason.c_str(),(unsigned long long)count);
        // Synchronous evidence detail is capped by explicitly configured
        // max moves and the actual helper count, regardless of cache shape.
        using Entry=std::pair<std::pair<uint32_t,uint32_t>,Negative>;
        std::vector<Entry> newest;
        const size_t limit=std::min<size_t>(settings_.controls.max_moves,budgets_.size());
        for(const auto& item:negatives_) {
            if(now_ns>=item.second.until_ns || !limit)continue;
            newest.push_back(item);
            std::sort(newest.begin(),newest.end(),[](const Entry& a,const Entry& b) {
                return a.second.observed_ns>b.second.observed_ns ||
                    (a.second.observed_ns==b.second.observed_ns && a.first<b.first);
            });
            if(newest.size()>limit)newest.pop_back();
        }
        std::fprintf(stderr,"policy cache_details=%zu cache_detail_limit=%zu\n",
                     newest.size(),limit);
        for(const auto& [pair,entry]:newest)
            std::fprintf(stderr,"policy learned expert=%u destination=%u reason=%u reason_name=%s observed_ns=%llu expires_ns=%llu\n",
                         pair.first,pair.second,entry.reason,
                         entry.reason==kMeasuredWorseReason?"measured-worse":"controller-abort",
                         (unsigned long long)entry.observed_ns,
                         (unsigned long long)entry.until_ns);
    }
};
} // namespace r3::policy

#pragma once
// RHP16: the measurements the live policy's settings are derived from. Pure data structures, no clock and no thread:
// the driver feeds them at the moments it already observes (a transaction closing, a heat delta arriving) and reads
// them for evidence. Nothing here chooses a number; a derivation consumes these.
#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <numeric>
#include <vector>

namespace r3::policy {

// The last `capacity` samples with exact nearest-rank quantiles of what is retained.
class Series {
public:
    explicit Series(size_t capacity = 256) : capacity_(capacity ? capacity : 1) {}
    void add(double x) {
        if (!std::isfinite(x)) return;
        if (values_.size() == capacity_) values_.pop_front();
        values_.push_back(x);
        ++total_;
    }
    size_t count() const { return values_.size(); }
    uint64_t total() const { return total_; }   // every sample ever added, retained or not
    size_t positive_count() const {
        return size_t(std::count_if(values_.begin(), values_.end(),
                                    [](double x) { return x>0.0; }));
    }
    double max() const { return values_.empty() ? 0.0 : *std::max_element(values_.begin(), values_.end()); }
    // Population standard deviation of the retained signed observations.
    double stddev() const {
        if (values_.size() < 2) return 0.0;
        const double mean = std::accumulate(values_.begin(), values_.end(), 0.0) / double(values_.size());
        double sum = 0.0;
        for (double x : values_) sum += (x - mean) * (x - mean);
        return std::sqrt(sum / double(values_.size()));
    }
    // Nearest-rank quantile, q in [0, 1]; 0 when there is no sample.
    double quantile(double q) const {
        if (values_.empty() || !(q >= 0.0) || q > 1.0) return 0.0;
        std::vector<double> sorted(values_.begin(), values_.end());
        std::sort(sorted.begin(), sorted.end());
        const size_t rank = q == 0.0 ? 1 : size_t(std::ceil(q * double(sorted.size())));
        return sorted[std::min(rank, sorted.size()) - 1];
    }
    // The smallest sample count at which the nearest-rank quantile q reads below the maximum, computed from q and the retention:
    // 1/(1-q) rounded by the same rank rule quantile() uses, never typed. 0 when no retained count can resolve it.
    static size_t resolution(double q, size_t capacity) {
        if (!(q > 0.0 && q < 1.0)) return 0;
        for (size_t n = 1; n <= capacity; ++n)
            if (size_t(std::ceil(q * double(n))) < n) return n;
        return 0;
    }
    size_t resolution(double q) const { return resolution(q, capacity_); }
    // True when the retained samples are enough for the quantile to be an order statistic of the data and not its maximum.
    bool resolves(double q) const {
        const size_t need = resolution(q);
        return need && values_.size() >= need;
    }
private:
    size_t capacity_;
    uint64_t total_ = 0;
    std::deque<double> values_;
};

// Bytes moved over wall time, summed: the host-to-VRAM copy bandwidth the transactions actually achieved.
struct Throughput {
    uint64_t bytes = 0, ns = 0;
    void add(uint64_t b, uint64_t elapsed_ns) {
        if (!elapsed_ns) return;
        bytes += b; ns += elapsed_ns;
    }
    double bytes_per_ns() const { return ns ? double(bytes) / double(ns) : 0.0; }
};

// Share of the k hottest experts of `a` that are also among the k hottest of `b`. Ties go to the lower index, so
// the answer is a function of the two vectors alone. 1 means the same set; 0 means disjoint.
inline double topk_overlap(const std::vector<double>& a, const std::vector<double>& b, size_t k) {
    if (a.size() != b.size() || !k || k > a.size()) return 0.0;
    auto top = [&](const std::vector<double>& v) {
        std::vector<size_t> idx(v.size());
        std::iota(idx.begin(), idx.end(), size_t(0));
        std::partial_sort(idx.begin(), idx.begin() + std::ptrdiff_t(k), idx.end(), [&](size_t x, size_t y) {
            return v[x] != v[y] ? v[x] > v[y] : x < y; });
        idx.resize(k);
        std::sort(idx.begin(), idx.end());
        return idx;
    };
    const std::vector<size_t> ta = top(a), tb = top(b);
    std::vector<size_t> common;
    std::set_intersection(ta.begin(), ta.end(), tb.begin(), tb.end(), std::back_inserter(common));
    return double(common.size()) / double(k);
}

// Relative standard error of an expert's share of the heat, from its own count: the multinomial estimate
// sqrt((1 - p) / count) with p = count / total. 0 for no information (zero count or total).
inline double relative_share_error(double count, double total) {
    if (!(count > 0.0) || !(total >= count)) return 0.0;
    return std::sqrt((1.0 - count / total) / count);
}

// The relative sampling error of the marginal expert, the k-th hottest: the one whose placement the policy is
// least sure of. 0 when there are fewer than k experts or no heat.
inline double marginal_relative_error(const std::vector<double>& counts, size_t k) {
    if (!k || k > counts.size()) return 0.0;
    std::vector<double> sorted = counts;
    std::nth_element(sorted.begin(), sorted.begin() + std::ptrdiff_t(k - 1), sorted.end(), std::greater<double>());
    const double total = std::accumulate(counts.begin(), counts.end(), 0.0);
    return relative_share_error(sorted[k - 1], total);
}

// How fast the hot set drifts, in the unit the heat decays in (observations). The input is the route counts of ONE source
// update interval, never the accumulated heat: the accumulated heat is decayed by the half-life this measurement exists
// to inform, so measuring drift on it would measure the setting, not the workload. Keeps up to `capacity` intervals and
// compares the k hottest experts of the newest against each older one. Two intervals of the same traffic do not match
// perfectly (sampling noise), so the half-life is taken relative to the overlap at the nearest lag: the lag at which the
// overlap has fallen to half of what two adjacent intervals share.
class DriftTracker {
public:
    struct Point { uint64_t lag_observations = 0; double overlap = 0; };
    DriftTracker(size_t k, size_t capacity = 16) : k_(k), capacity_(capacity ? capacity : 1) {}
    // `interval_counts` is the route count of the interval that just ended, `observation_count` the monotone
    // observation counter of the source at its end. A counter that does not advance is not a new interval; one that goes
    // back (a source restart) or a different shape resets the tracker.
    // In adaptive mode, retain an observation-spaced history instead of the
    // last N evaluations. Once full, thin the history in pairs and double the
    // observation spacing; the horizon then grows with the observed workload
    // rather than shrinking when evaluation cadence is shortened. With no
    // initial spacing hint the legacy bounded-ring behavior is unchanged (used
    // by standalone replay). The current update is always available as the
    // newest point, even between retained observation boundaries.
    void add(const std::vector<double>& interval_counts, uint64_t observation_count,
             uint64_t initial_spacing_observations = 0) {
        if (last_observation_ && (observation_count < last_observation_ ||
            (!intervals_.empty() && interval_counts.size() != current_.counts.size()))) {
            intervals_.clear();
            spacing_observations_ = 0;
            sampled_observation_ = 0;
        } else if (last_observation_ && observation_count == last_observation_) {
            return;
        }
        last_observation_ = observation_count;
        current_ = {interval_counts, observation_count};
        if (!initial_spacing_observations) {
            if (intervals_.size() == capacity_) intervals_.pop_front();
            intervals_.push_back(current_);
            return;
        }
        if (!spacing_observations_) spacing_observations_ = initial_spacing_observations;
        // The newest update is available for overlap comparison but must
        // NOT replace the last spaced sample: doing so would make successive
        // retained samples arbitrarily close when the next boundary arrives.
        if (!intervals_.empty() && sampled_observation_ &&
            observation_count - sampled_observation_ < spacing_observations_) return;
        if (intervals_.size() == capacity_) {
            std::deque<Interval> thinned;
            for (size_t i = 0; i < intervals_.size(); i += 2)
                thinned.push_back(std::move(intervals_[i]));
            intervals_ = std::move(thinned);
            spacing_observations_ = spacing_observations_ > UINT64_MAX / 2 ?
                UINT64_MAX : spacing_observations_ * 2;
        }
        intervals_.push_back(current_);
        sampled_observation_ = observation_count;
    }
    uint64_t spacing_observations() const { return spacing_observations_; }
    size_t intervals() const { return intervals_.size(); }
    size_t capacity() const { return capacity_; }
    // Overlap of the newest interval's hot set with each older one's, oldest first.
    std::vector<Point> curve() const {
        std::vector<Point> out;
        if (intervals_.empty()) return out;
        const Interval& now = current_;
        for (const auto& old : intervals_)
            if(old.observations < now.observations)
                out.push_back({now.observations - old.observations,
                               topk_overlap(old.counts, now.counts, k_)});
        return out;
    }
    // How far back the retained intervals reach, in observations: a half-life of 0 means "not seen within this".
    uint64_t horizon_observations() const {
        const std::vector<Point> c = curve();
        return c.empty() ? 0 : c.front().lag_observations;
    }
    // The lag at which the overlap has first fallen to half of the nearest lag's overlap (linear between the two lags
    // around the crossing), in observations; 0 when it never fell that far within the horizon.
    uint64_t half_life_observations() const {
        const std::vector<Point> c = curve();
        if (c.empty()) return 0;
        const double target = 0.5 * c.back().overlap;
        for (size_t i = c.size(); i-- > 0;) {        // nearest lag first, widening
            if (c[i].overlap > target) continue;
            if (i + 1 >= c.size()) return c[i].lag_observations;   // the nearest lag itself is at the target (it shares nothing)
            const Point near = c[i + 1], far = c[i];   // far.overlap <= target < near.overlap
            const double t = (near.overlap - target) / (near.overlap - far.overlap);
            return near.lag_observations + uint64_t(t * double(far.lag_observations - near.lag_observations));
        }
        return 0;
    }
    size_t k() const { return k_; }
    // The sampling error of the marginal (k-th hottest) expert over the retained intervals within one drift half-life of the
    // newest, and the observations those intervals hold: both from the same pooled counts, nothing extrapolated. Absent (zeros)
    // when the half-life itself is not observed in the retained window, since the window it is measured over is then unknown.
    struct Marginal { double error = 0; uint64_t observations = 0; };
    Marginal marginal() const {
        const uint64_t window = half_life_observations();
        if (!window || intervals_.empty()) return {};
        std::vector<double> pooled(current_.counts.size(), 0.0);
        const auto add = [&](const Interval& in) {
            for (size_t i = 0; i < pooled.size(); ++i) pooled[i] += in.counts[i];
        };
        for (const Interval& in : intervals_)
            if (in.observations != current_.observations && current_.observations - in.observations <= window) add(in);
        add(current_);
        const double total = std::accumulate(pooled.begin(), pooled.end(), 0.0);
        const double error = marginal_relative_error(pooled, k_);
        if (!std::isfinite(total) || total < 1.0 || !(error > 0.0)) return {};
        return {error, uint64_t(std::llround(total))};
    }
private:
    struct Interval { std::vector<double> counts; uint64_t observations = 0; };
    size_t k_, capacity_;
    std::deque<Interval> intervals_;
    Interval current_{};
    uint64_t last_observation_ = 0, sampled_observation_ = 0;
    uint64_t spacing_observations_ = 0;
};

// Tail-share gain is measured only from plans that actually commit.
// Between-window changes reflect real workload shifts, not sampling noise.
struct TailSamples {
    Series gain_ppm{64};
    void commit(double baseline,double predicted) {
        if (std::isfinite(baseline) && std::isfinite(predicted) &&
            baseline>predicted && predicted>=0 && baseline>0)
            gain_ppm.add((baseline-predicted)/baseline*1000000.0);
    }
};

// Independent counters from completed quiet windows (never copies of gate
// configuration). The rate counts sampled lane routed rows, i.e. the same
// observations the effect gate's window consumes.
struct EffectSamples {
    Series quiet_delta_ns{256};
    // Signed quiet-window mean differences normalized by their standard-error
    // scale, restoring per-row dispersion: equal n => delta * sqrt(n/2).
    Series normalized_noise_ns{256};
    uint64_t quiet_comparisons=0;
    double sampled_rows_per_s=0;
    double row_noise_ns() const { return normalized_noise_ns.stddev(); }
};

// RMS fractional differences of adjacent, non-overlapping published tail
// service windows. Preserves request bursts and serial correlation that
// disappear if window noise is estimated from an i.i.d. per-row sigma.
struct WindowNoisePoint {
    uint64_t rows=0, noise_ppm=0, comparisons=0;
};
class WindowNoiseTracker {
public:
    struct Counts { uint64_t samples=0, rows=0, time_ns=0;
                    uint64_t reference_rows=0, reference_time_ns=0; };
private:
    struct Chunk { uint64_t rows=0, time_ns=0, reference_rows=0, reference_time_ns=0; };
    static constexpr size_t kRetainedTicks=131072; // bounded CPU tick history
    std::array<std::deque<Chunk>,2> intervals_{};
    std::array<Chunk,2> pending_{}; // tail and peer may advance on different CPU ticks
    std::array<Counts,2> previous_{};
    bool have_previous_=false;
    bool relative_=false;

public:
    explicit WindowNoiseTracker(bool relative=false):relative_(relative){}
    // A missing/stale publication invalidates the continuity of the series.
    void reset() {
        for(auto& lane:intervals_)lane.clear();
        pending_={};
        have_previous_=false;
    }
    void add(const std::array<Counts,2>& now) {
        if(!have_previous_) {previous_=now;have_previous_=true;return;}
        for(size_t lane=0;lane<2;++lane) {
            const auto& a=now[lane], b=previous_[lane];
            if(a.rows<b.rows || a.time_ns<b.time_ns || a.samples<b.samples ||
               a.reference_rows<b.reference_rows || a.reference_time_ns<b.reference_time_ns) {
                reset();previous_=now;have_previous_=true;return;
            }
            const uint64_t rows=a.rows-b.rows, time=a.time_ns-b.time_ns;
            const uint64_t ref_rows=a.reference_rows-b.reference_rows;
            const uint64_t ref_time=a.reference_time_ns-b.reference_time_ns;
            Chunk chunk{rows,time,ref_rows,ref_time};
            if(relative_) {
                // Different helpers publish at separate CPU ticks. A tick
                // with tail rows but no peer rows (or vice versa) is *not*
                // a discontinuity. Buffer the contiguous time interval
                // until both sides have work; never fabricate a zero-row
                // denominator or throw away the previous quiet windows.
                auto& pending=pending_[lane];
                if(UINT64_MAX-pending.rows<rows ||
                   UINT64_MAX-pending.time_ns<time ||
                   UINT64_MAX-pending.reference_rows<ref_rows ||
                   UINT64_MAX-pending.reference_time_ns<ref_time) {
                    reset();previous_=now;have_previous_=true;return;
                }
                pending.rows+=rows;pending.time_ns+=time;
                pending.reference_rows+=ref_rows;
                pending.reference_time_ns+=ref_time;
                if(!pending.rows || !pending.time_ns ||
                   !pending.reference_rows || !pending.reference_time_ns)continue;
                chunk=pending;
                pending={};
            } else if(!rows || !time)continue;
            auto& q=intervals_[lane];
            if(q.size()==kRetainedTicks)q.pop_front();
            q.push_back(chunk);

        }
        previous_=now;
    }
    std::vector<WindowNoisePoint> ladder() const {
        std::vector<WindowNoisePoint> out;
        uint64_t largest_tick_rows=0,total_rows=0;
        for(const auto& q:intervals_) {
            uint64_t rows=0;
            for(const auto& x:q) {
                largest_tick_rows=std::max(largest_tick_rows,x.rows);
                if(UINT64_MAX-rows<x.rows) {rows=UINT64_MAX;break;}
                rows+=x.rows;
            }
            total_rows=std::max(total_rows,rows);
        }
        // Four disjoint windows yield three comparisons. Never extrapolate
        // noise beyond lengths actually observed in this bounded series.
        for(uint64_t length=largest_tick_rows;length && length<=total_rows/4;) {
            uint64_t max_noise=0, comparisons=0;
            for(const auto& q:intervals_) {
                uint64_t rows=0;
                long double time=0, ref_rows=0, ref_time=0, previous_rate=0, squares=0;
                size_t count=0;
                for(const auto& tick:q) {
                    rows+=tick.rows;time+=tick.time_ns;
                    ref_rows+=tick.reference_rows;ref_time+=tick.reference_time_ns;
                    if(rows<length)continue;
                    if(relative_ && (!ref_rows || !ref_time))break;
                    const long double rate=(time/rows) /
                        (relative_ ? ref_time/ref_rows : 1.0L);
                    if(previous_rate>0) {
                        const long double delta=rate/previous_rate-1.0L;
                        squares+=delta*delta;++count;
                    }
                    previous_rate=rate;rows=0;time=0;ref_rows=0;ref_time=0;
                }
                if(count<3)continue;
                const long double ppm=std::ceil(std::sqrt(squares/count)*1000000.0L);
                if(!std::isfinite(double(ppm)) || ppm>double((uint64_t(1)<<53)-1))continue;
                max_noise=std::max(max_noise,uint64_t(ppm));
                comparisons+=count;
            }
            if(comparisons>=3)out.push_back({length,max_noise,comparisons});
            if(length>UINT64_MAX/2)break;
            length*=2;
        }
        return out;
    }
};

// Everything the driver measures for the derivations, in one place so the evidence line and the tests read it alike.
struct Measured {
    Series transaction_ns{64};   // wall time of committed transactions (start to finish of the journal)
    Series abort_ns{64};         // wall time from start to quiescent of aborted ones
    Series delta_gap_ns{256};    // gap between consecutive heat deltas the driver consumed
    TailSamples tail;
    EffectSamples effect;
    std::vector<WindowNoisePoint> effect_window_noise_ladder;
    uint64_t effect_cadence_ns=0; // lab policy cadence only sets the measurement coverage requirement
    uint64_t effect_required_quiet_windows=0; // convergence gate, never a measurement
    uint64_t committed_transactions=0; // verified committed transactions, even zero duration
    uint64_t tail_committed_transactions=0; // non-revert commits involving the tail
    uint64_t accepted_heat_deltas=0; // only deltas successfully consumed by the planner
    bool accepted_unwatermarked_heat=false; // sticky across heat baseline resets
    void accepted_heat_delta(bool complete_observations) {
        ++accepted_heat_deltas;
        if (!complete_observations) accepted_unwatermarked_heat=true;
    }
    Series tail_lane_service_ns_per_s{64}; // sampled tail-helper large-lane GPU service / wall second
    Series tail_lane_row_ns{64}; // tail large-lane service ns / routed rows in the same interval
    Series lane_lost_ns{64}; // observed tail lane unavailable from quiesce ACK to reopen
    Series slowest_helper_copy_bps{64}; // minimum achieved READY ACK copy rate across receiving helpers
    Throughput copy;             // bytes of experts moved by committed transactions over their wall time
    uint64_t drift_half_life_observations = 0, drift_horizon_observations = 0;
    double drift_overlap_nearest = 0, drift_overlap_farthest = 0;   // hot-set overlap of the newest interval with the adjacent / the oldest retained one
    double marginal_error = 0;
    size_t hot_set_k = 0, drift_intervals = 0, drift_capacity = 0;
    // marginal_observations is the population marginal_error is computed from: the observations of the retained intervals within one
    // drift half-life (DriftTracker::marginal), both from the same pooled counts. source_observations is the raw cumulative source
    // counter at the newest accepted delta: provenance and progress only, never the sample size of an error.
    uint64_t marginal_observations = 0, source_observations = 0;
    double observation_rate_per_s = 0;
    // The window the drift-derived quantities belong to: reset_drift() starts a new generation, ring thinning does not;
    // rate_basis_observations is the source count at the first delta of the interval the rate was measured over.
    uint64_t drift_generation = 0, rate_basis_observations = 0;
    // Probe-cycle transactions (calibrate only): restore and re-apply of one move group. They feed the cost series and nothing else;
    // the count and the bytes of the one group are reported with the cost values they produced.
    uint64_t probe_cycle_samples = 0, probe_cycle_bytes = 0;
};

}  // namespace r3::policy

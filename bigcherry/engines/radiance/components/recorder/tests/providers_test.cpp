#include "providers.h"
#include "session.h"
#include "sched/scheduler.h"
#include "recorder.h"

#include <atomic>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace bc::recorder;

namespace {
void check(bool yes, const char* why) {
    if (!yes) throw std::runtime_error(why);
}
bool has(const std::string& s, const std::string& n) {
    return s.find(n) != std::string::npos;
}
} // namespace

int main(int argc, char** argv) {
    try {
        using T = rad::IdleTiers::Stats;
        using M = rad::SchedMetrics;
        std::atomic<bool> on{true};
        std::atomic<int64_t> current{4};
        std::atomic<int64_t> steps{10};
        std::atomic<int> reads{0};
        HostTierProvider host([&] {
            ++reads;
            T t;
            t.to_host = current.load();
            t.paced = 3;
            t.issued[0] = 1;
            t.issued[1] = 2;
            t.issued[2] = 3;
            t.issued[3] = 4;
            t.issued[4] = 5;
            t.host_bytes = 4096;
            return t;
        }, [&] { return on.load(); }
#ifdef BC_TIER_ATTRIBUTION
        , [] { return (int64_t)7; },
        [] {
            std::vector<uint64_t> b(rad::StepHistogram::kBins, 0);
            b[900] = 2;
            return b;
        }
#endif
        );
        SchedulerStepsProvider sched([&] {
            M m;
            m.steps = steps.load();
            m.steps_prefill = 3;
            m.steps_decode = m.steps - 3;
            m.step_ns = 150000;
            m.step_ns_decode = 95000;
            m.queue_depth = 2;
            m.running = 1;
            return m;
        });
        Registry r(17, 2, "ModelA");
        r.register_provider(host);
        r.register_provider(sched);
        r.freeze();
        const auto first = r.capture();
        check(has(first, "\"host_on\":true"), "host on");
        check(has(first, "\"paced_ticks\":3"), "paced ticks");
#ifdef BC_TIER_ATTRIBUTION
        check(has(first, "\"paced\":3"), "paced alias");
#endif
        check(has(first, "\"issued_prefill_entries\":2"), "issued prefill");
        check(has(first, "\"issued_flush_entries\":5"), "issued flush");
        check(has(first, "\"steps_decode\":7"), "decode published");
        check(has(first, "\"queue_depth\":2"), "queue gauge");
#ifdef BC_TIER_ATTRIBUTION
        check(has(first, "\"store_full\":7"), "store full");
        check(has(first, "\"data_version\":2"), "tier provider data v2");
        check(has(first, "\"max_items\":1900"), "fixed histogram bound declared");
        check(has(first, "\"restore_landed_hist\":["), "fixed histogram wire array");
        check(has(first, "\"issued_entries\":15"), "issued entries total");
#endif
        check(first.size() <= r.worst_case_serialized_size(), "bound");
        on = false;
        const auto off = r.capture();
        check(has(off, "\"host_on\":false"), "host off");
        check(has(off, "\"to_host\":0"), "zero off");
        check(has(off, "\"paced_ticks\":0"), "zero paced off");
#ifdef BC_TIER_ATTRIBUTION
        check(has(off, "\"paced\":0"), "zero paced alias off");
#endif
        check(has(off, "\"issued_prefill_entries\":0"), "zero issued off");
        check(reads.load() == 2, "tier read regardless of enabled state");
        on = true;
        current = -1;
        const auto bad = r.capture();
        check(has(bad, "\"status\":\"error\""), "negative native counter rejected");
        check(has(bad, "\"steps\":10"), "other provider survives");
        current = 7;
        if (argc > 1 && std::string(argv[1]) == "--emit") {
            std::cout << first << '\n' << off << '\n' << bad << '\n';
            return 0;
        }
        // Exercise the same component wiring Engine::serve uses, without a device.
        struct TierSource {
            T totals;
            bool enabled = true;
            T stats() const { return totals; }
            bool host_on() const { return enabled; }
        };
        struct Rank { TierSource tiers; };
        struct Published {
            M totals;
            M observed_metrics() const { return totals; }
#ifdef BC_TIER_ATTRIBUTION
            std::vector<uint64_t> restore_landed_bins() const {
                std::vector<uint64_t> bins(rad::StepHistogram::kBins, 0);
                bins[900] = 2;
                return bins;
            }
#endif
        } published;
        std::vector<std::unique_ptr<Rank>> ranks;
        ranks.push_back(std::make_unique<Rank>());
        ranks[0]->tiers.totals.to_host = 23;
        published.totals.steps = 31;
        published.totals.prefix_ckpt_lru = 7;
        Session serving("A model/one", ranks, published);
        check(serving.registry() != nullptr, "serving registry ready");
        const auto wired = serving.registry()->capture();
        check(has(wired, "\"model_instance\":\"m_A_model_one\""), "served identity sanitised");
        check(has(wired, "\"to_host\":23"), "rank zero bound by component");
        check(has(wired, "\"steps\":31"), "published scheduler bound by component");
#ifdef BC_TIER_ATTRIBUTION
        check(has(wired, "\"store_full\":7"), "component binds experimental store full");
        check(has(wired, "\"data_version\":2"), "component selects experimental provider v2");
        check(has(wired, "\"restore_landed_hist\":["), "component binds experimental bins");
#else
        check(has(wired, "\"data_version\":1"), "component keeps base provider v1");
#endif
        published.totals.steps = 32;
        ranks[0]->tiers.enabled = false;
        const auto next = serving.registry()->capture();
        check(has(next, "\"steps\":32"), "component reads current published totals");
        check(has(next, "\"host_on\":false"), "disabled tier still registered");
        check(has(next, "\"to_host\":0"), "disabled tier values preserved");
        std::vector<std::unique_ptr<Rank>> empty;
        Session another("", empty, published);
        check(another.registry() != nullptr, "empty rank set remains observable");
        const auto empty_capture = another.registry()->capture();
        check(has(empty_capture, "\"model_instance\":\"m_2\""), "empty identity uses lifecycle generation");
        check(has(empty_capture, "\"engine_instance\":2"), "new serving lifecycle identity");
        check(has(empty_capture, "\"host_on\":false"), "empty ranks disable tier observation");
        std::atomic<bool> ok{true};
        std::thread stepping([&] {
            for (int n = 0; n < 12000; ++n) steps.store(n + 10);
        });
        std::vector<std::thread> readers;
        for (int t = 0; t < 4; ++t) readers.emplace_back([&] {
            for (int n = 0; n < 150; ++n) {
                const auto capture = r.capture();
                if (capture.size() > r.worst_case_serialized_size() ||
                    !has(capture, "\"complete\":true")) ok = false;
            }
        });
        stepping.join();
        for (auto& reader : readers) reader.join();
        check(ok, "concurrent capture alongside advancing published source");
        std::cout << "host on/off, issued by kind, scheduler copy, concurrent capture PASS\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}

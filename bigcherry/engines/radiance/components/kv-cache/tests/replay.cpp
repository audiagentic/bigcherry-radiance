/* Offline KV cache replay for the RSC67 Recorder. */
#include "replay.h"

#include <fstream>
#include <iostream>

using namespace bc::kv_cache::test;

namespace {
void usage() {
    std::cout << "usage: bc_kv_cache_replay TRACE [--method NAME] [--host-entries N] [--vram-entries N]\n"
                 "                          [--snapshot-slots N] [--copy-limit N] [--prefill-governor SPEC]\n"
                 "Repeat --method to compare multiple policies with the same trace and pool sizes.\n";
}

void print(const ReplayTrace& trace, const std::string& method, const ReplayResult& r, bool baseline) {
    std::cout << method << ' ' << r.resumed << ' ' << r.prefilled << ' ' << r.whole << '/' << r.returns
              << ' ' << r.waits << ' ' << r.delayed << ' '
              << r.cache.to_host * trace.header.block_tokens << ' ' << r.cache.promoted * trace.header.block_tokens
              << ' ' << r.unfinished << '\n';
    if (!baseline) return;
    int64_t earliest = 0, latest = 0;
    for (const auto& [id, difference] : r.first_step_differences) {
        earliest = std::min(earliest, difference);
        latest = std::max(latest, difference);
    }
    std::cout << "First-token predictions are up to " << -earliest << " steps early and " << latest
              << " steps late across "
              << r.first_step_differences.size() << " matched requests, "
              << r.missing_first_steps << " missing predictions.\n";
    const auto difference = r.resumed - r.recorded;
    const bool within_limit = std::abs(difference) <= r.recorded / 20;
    std::cout << "Recorded resumes " << r.recorded << ", replay delta " << difference << " tokens. ";
    if (!within_limit || trace.dropped || !trace.stopped.empty() || r.cache.broken || r.unfinished ||
        r.missing_first_steps) {
        std::cout << "Replay is not usable for a decision.\n";
    } else {
        std::cout << "Replay is within the 5% reference limit.\n";
    }
    std::vector<std::pair<int64_t, int64_t>> ordered(r.differences.begin(), r.differences.end());
    std::sort(ordered.begin(), ordered.end(), [](const auto& a, const auto& b) {
        return std::abs(a.second) != std::abs(b.second) ? std::abs(a.second) > std::abs(b.second) : a.first < b.first;
    });
    std::cout << "Largest request resume deltas (id:tokens):";
    for (size_t i = 0; i < std::min<size_t>(10, ordered.size()) && ordered[i].second; ++i)
        std::cout << ' ' << ordered[i].first << ':' << ordered[i].second;
    std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        usage();
        return 0;
    }
    if (argc < 2) {
        usage();
        return 2;
    }
    try {
        std::ifstream input(argv[1]);
        if (!input) throw std::runtime_error("cannot open trace");
        const ReplayTrace trace = read_replay_trace(input);
        ReplayOptions options;
        std::vector<std::string> methods;
        for (int i = 2; i < argc; ++i) {
            const std::string_view key = argv[i];
            if (++i == argc) throw std::runtime_error("missing option value");
            if (key == "--method") methods.emplace_back(argv[i]);
            else if (key == "--host-entries") options.host_entries = trace_integer(argv[i]);
            else if (key == "--vram-entries") {
                options.vram_entries = trace_integer(argv[i]);
                if (options.vram_entries == 0) throw std::runtime_error("--vram-entries must be positive");
            } else if (key == "--snapshot-slots") options.snapshot_slots = trace_integer(argv[i]);
            else if (key == "--copy-limit") options.copy_limit = trace_integer(argv[i]);
            else if (key == "--prefill-governor") options.prefill_governor = argv[i];
            else throw std::runtime_error("unknown option " + std::string(key));
        }
        if (methods.empty()) methods.push_back(trace_method(trace.header));
        const bool recorded_sizes = options.vram_entries == 0 && options.host_entries < 0 &&
                                    options.snapshot_slots < 0 && options.copy_limit < 0;
        if (trace.dropped || !trace.stopped.empty())
            std::cout << "Partial trace: " << trace.dropped << " dropped events; stop reason "
                      << (trace.stopped.empty() ? "none" : trace.stopped) << ".\n";
        if (options.copy_limit < 0 && trace.header.copy_limit < 0)
            std::cout << "The trace has no copy limit; using " << kMaxCopy << " entries per step.\n";
        std::cout << "Prefill order " << replay_governor(trace.header, options).describe()
                  << "; admissions remain fixed to the trace.\n";
        std::cout << "Arrivals are fixed. The replay models neither idle-gap copies, expert memory loans nor stop-time saves.\n"
                  << "method reused_tokens prefilled_tokens whole_returns waits delayed to_host_tokens to_device_tokens unfinished\n";
        for (const auto& method : methods) {
            options.method = method;
            CacheReplay replay(trace, options);
            const auto result = replay.run();
            if (result.cache.broken) throw std::runtime_error(method + ": cache invariants failed");
            print(trace, method, result, recorded_sizes && method == trace_method(trace.header));
        }
    } catch (const std::exception& error) {
        std::cerr << "replay: " << error.what() << '\n';
        return 2;
    }
    return 0;
}

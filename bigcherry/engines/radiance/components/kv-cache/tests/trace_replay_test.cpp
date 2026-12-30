/* Record real carousel cache operations, then check that their trace replays exactly offline. */
#include "replay.h"
#include "trace_record.h"

#include <filesystem>
#include <fstream>
#include <iostream>

using namespace bc::kv_cache::test;

namespace {
void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

class TempDir {
public:
    TempDir() {
        auto name = (std::filesystem::temp_directory_path() / "bc-kv-replay-XXXXXX").string();
        if (!mkdtemp(name.data())) throw std::runtime_error("cannot create test directory");
        path = name;
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::filesystem::path path;
};

void exact_serial(const char* method, int64_t beside = kMaxCopy) {
    const int64_t step_tokens = beside < kMaxCopy ? 128 : 2048;
    TempDir temp;
    bc::kv_trace::Recorder::Options options;
    options.dir = temp.path.string();
    options.block_tokens = kBlock;
    options.max_bytes = options.queue_bytes = 1 << 20;
    options.header = {"block_tokens=16 entry_bytes=1024 vram_entries=64 host_mib=1",
                      "max_seqs=16 step_tokens=" + std::to_string(step_tokens) + " early_publish=0",
                      std::string("method=") + method + " window=auto",
                      "state=paged interval=64 quantum=16 resume=nearest snapshot_slots=0 copy_limit=256 copy_beside=" +
                          std::to_string(beside)};
    std::string error;
    auto recorder = bc::kv_trace::Recorder::open(options, &error);
    check(recorder != nullptr, error);
    const std::string path = recorder->path();
    RigCapacity capacity;
    capacity.exact_capacity = true;
    capacity.copy_beside = beside;
    Carousel rig(method, 64, 1024, 4, 0, step_tokens, kMaxCopy, {}, 1, 1, false, 0, true, capacity);
    check(rig.ok() && rig.pool_blocks() == 64, "fixture cache geometry");
    int64_t reused = 0, step = 0;
    for (uint64_t id = 1; id <= 20; ++id) {
        const auto prompt = rig.prompt({true, (int)(id % 4), 24 + (int)(id / 4), 0});
        recorder->arrival(step, id, prompt, {});
        auto hit = rig.admit(id, prompt);
        check(hit.has_value(), "fixture admit");
        recorder->admission(step, id, hit->cached, hit->resumed);
        const auto size = (int64_t)prompt.size();
        for (auto computed = hit->resumed; computed < size;) {
            computed = std::min(size, computed + step_tokens);
            check(rig.grow(id, computed), "fixture grow");
            rig.tick(false, size - computed);
            ++step;
        }
        recorder->first_token(step, id);
        check(rig.publish(id, prompt, (int64_t)prompt.size(), hit->resumed), "fixture publish");
        recorder->release(step, id, nullptr, 0, (int)ReqState::Finished);
        rig.release(id);
        rig.tick(id != 20, 0);
        reused += hit->resumed;
        ++step;
    }
    recorder.reset();
    std::ifstream file(path);
    const auto trace = read_replay_trace(file);
    CacheReplay replay(trace, {});
    const auto result = replay.run();
    const auto original = rig.result();
    check(reused > 0 && original.to_host > 0 && original.promoted > 0, "fixture must reuse, offload and restore");
    check(trace.header.copy_beside == beside, "fixture must replay its beside-step copy budget");
    check(result.resumed == reused && result.recorded == reused, "exact resume");
    check(result.cache.to_host == original.to_host && result.cache.promoted == original.promoted, "exact tier copies");
    check(result.waits == original.waits, "exact waits");
    check(!result.cache.broken && !result.delayed && !result.unfinished, "fixture replay invariants");
    std::cout << method << " beside " << beside << ": " << result.resumed << " reused tokens, "
              << result.cache.to_host << " offloads, " << result.cache.promoted << " restores, "
              << result.waits << " waits\n";
}
void checkpoint_resume() {
    TempDir temp;
    bc::kv_trace::Recorder::Options options;
    options.dir = temp.path.string();
    options.block_tokens = kBlock;
    options.max_bytes = options.queue_bytes = 1 << 20;
    options.header = {"block_tokens=16 entry_bytes=1024 vram_entries=128 host_mib=1",
                      "max_seqs=4 step_tokens=2048 early_publish=1 method=copy-all window=auto",
                      "state=linear interval=32 quantum=16 resume=nearest snapshot_slots=4",
                      "checkpoint_policy=tip-only copy_limit=256"};
    std::string error;
    auto recorder = bc::kv_trace::Recorder::open(options, &error);
    check(recorder != nullptr, error);
    const auto path = recorder->path();
    std::vector<int32_t> prompt(5 * kBlock + 8, 7);
    recorder->arrival(0, 1, prompt, {});
    recorder->admission(0, 1, 0, 0);
    recorder->snapshot(0, 1, 2 * kBlock);
    recorder->first_token(1, 1);
    recorder->release(1, 1, nullptr, 0, (int)ReqState::Finished);
    std::fill(prompt.end() - 8, prompt.end(), 11);
    recorder->arrival(2, 2, prompt, {});
    recorder->admission(2, 2, 5 * kBlock, 2 * kBlock);
    recorder->first_token(3, 2);
    recorder->release(3, 2, nullptr, 0, (int)ReqState::Finished);
    recorder.reset();
    std::ifstream file(path);
    const auto trace = read_replay_trace(file);
    check(trace.header.checkpoint_policy == "tip-only" && trace.header.copy_limit == 256, "recorded snapshot controls");
    const auto reference = CacheReplay(trace, {}).run();
    check(reference.resumed == 2 * kBlock && reference.resumed == reference.recorded,
          "stateful replay resumes at the snapshot below the attention hit");
    ReplayOptions no_snapshots;
    no_snapshots.snapshot_slots = 0;
    const auto without = CacheReplay(trace, no_snapshots).run();
    check(!reference.unfinished && !without.unfinished && without.resumed == 0,
          "a replay without snapshots must recompute the state");
}

void trace_controls() {
    std::istringstream newer("H 2\n");
    bool refused = false;
    try {
        (void)read_replay_trace(newer);
    } catch (const std::runtime_error& error) {
        refused = std::string_view(error.what()).find("unknown trace version") != std::string_view::npos;
    }
    check(refused, "unknown versions must be refused");

    TempDir temp;
    bc::kv_trace::Recorder::Options options;
    options.dir = temp.path.string();
    options.block_tokens = kBlock;
    options.max_bytes = 1 << 20;
    options.queue_bytes = 1;
    options.header = {"block_tokens=16 entry_bytes=1024 vram_entries=128 host_mib=0",
                      "max_seqs=1 step_tokens=2048 early_publish=0 method=copy-all window=auto",
                      "state=paged interval=0 quantum=16 resume=nearest snapshot_slots=0 copy_limit=0"};
    std::string error;
    auto recorder = bc::kv_trace::Recorder::open(options, &error);
    check(recorder != nullptr, error);
    const auto path = recorder->path();
    recorder->arrival(0, 1, {1, 2, 3}, {});
    recorder.reset();
    std::ifstream file(path);
    const auto trace = read_replay_trace(file);
    check(trace.dropped == 1 && trace.header.copy_limit == 0, "dropped record and explicit zero copy budget");
    const auto result = CacheReplay(trace, {}).run();
    check(!result.cache.broken && result.resumed == 0 && result.recorded == 0, "replay a trace with dropped events");
}

void shared_and_preempted(int64_t limit) {
    TempDir temp;
    bc::kv_trace::Recorder::Options options;
    options.dir = temp.path.string();
    options.block_tokens = kBlock;
    options.max_bytes = limit;
    options.queue_bytes = 1 << 20;
    options.header = {"block_tokens=16 entry_bytes=1024 vram_entries=128 host_mib=1",
                      "max_seqs=4 step_tokens=2048 early_publish=1 method=copy-all window=auto",
                      "state=paged interval=64 quantum=16 resume=nearest snapshot_slots=0"};
    std::string error;
    auto recorder = bc::kv_trace::Recorder::open(options, &error);
    check(recorder != nullptr, error);
    const std::string path = recorder->path();
    for (int64_t id = 1; id <= 4; ++id) {
        std::vector<int32_t> prompt(5 * kBlock, 7);
        std::fill(prompt.begin() + 2 * kBlock, prompt.end(), (int32_t)(10 + id));
        recorder->arrival(0, id, prompt, {});
        recorder->admission(0, id, 0, 0);
    }
    recorder->admission(0, 2, 0, 0);  // preempted before its first token
    for (int64_t id = 1; id <= 4; ++id) {
        recorder->first_token(1, id);
        recorder->release(1, id, nullptr, 0, (int)ReqState::Finished);
    }
    recorder.reset();
    std::ifstream file(path);
    const auto trace = read_replay_trace(file);
    check(trace.header.copy_limit == -1 && trace.header.checkpoint_policy == "default",
          "older trace headers should omit the optional controls");
    ReplayOptions replay_options;
    replay_options.check_each_release = true;
    CacheReplay replay(trace, replay_options);
    const auto result = replay.run();
    check(!result.cache.broken, "shared prompts broke cache invariants");
    if (limit <= 1024) {
        check(trace.stopped == "size" && result.unfinished > 0, "size-limited trace must retain its stop reason");
    } else {
        check(trace.stopped.empty() && !result.unfinished && !result.delayed, "four requests must complete");
        check(trace.parents.size() == 15, "the common system prompt must share its two blocks");
        check(result.cache.samples == 5, "check the four releases and the final cache");
    }
}

void remaining_prefill_order() {
    std::istringstream file(
        "H 1 block_tokens=16 entry_bytes=1024 vram_entries=4096 host_mib=0 max_seqs=2 step_tokens=2048\n"
        "H 1 method=overlap window=auto state=paged interval=0 quantum=16 resume=nearest snapshot_slots=0 "
        "early_publish=1 prefill_governor=kind=budget;factor=1.5;long_tokens=16384;order=remaining;age_ms=120000\n"
        "A 0 0 1 38912 0 2432\n"
        "L 0 0 1 0 0\n"
        "A 1 2 2 5 0 0\n"
        "L 1 2 2 0 0\n"
        "T 2 3 2\n"
        "F 3 23 2 5 3 0 0\n"
        "T 3 23 1\n"
        "F 3 23 1 38912 3 2432 0\n");
    const auto trace = read_replay_trace(file);
    const auto remaining = CacheReplay(trace, {}).run();
    check(!remaining.unfinished && remaining.first_step_differences.at(2) == 0,
          "the short prompt should run immediately under remaining order");
    check(3 + remaining.first_step_differences.at(2) < 23 + remaining.first_step_differences.at(1),
          "remaining order completes the short prefill first");

    ReplayOptions options;
    options.prefill_governor = "";
    const auto arrival = CacheReplay(trace, options).run();
    check(!arrival.unfinished && 3 + arrival.first_step_differences.at(2) > 23 + arrival.first_step_differences.at(1),
          "arrival order consumes the earlier long prefill first");
}

}  // namespace

int main() {
    try {
        exact_serial("copy-all");
        exact_serial("overlap");
        exact_serial("overlap", 4);
        checkpoint_resume();
        trace_controls();
        remaining_prefill_order();
        shared_and_preempted(1 << 20);
        shared_and_preempted(1024);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}

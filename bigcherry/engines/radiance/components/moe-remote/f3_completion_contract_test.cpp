/* Host contract only: no native graph, HIP kernel, AQL or device store drain.
 * The only shared kernel seam is its publish-limit eligibility predicate. */
#include "lane_publish_contract.h"
#include "moe_remote_shm.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>

using namespace r3::moe_shm;
static unsigned checks = 0;
static void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}
template<class F> static void await(F f) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (!f()) {
        if (std::chrono::steady_clock::now() >= end) {
            std::fputs("FAIL: bounded host synchronization\n", stderr); std::exit(1);
        }
        std::this_thread::yield();
    }
}
struct Segment {
    Layout layout{};
    void* writer = MAP_FAILED;
    void* reader = MAP_FAILED;
    Segment() {
        constexpr LayoutShape shape{128, 2, 3, 8, 128, 64};
        check(v26::layout_for(shape, 2, {1,1}, &layout) == Refusal::None, "counted layout");
        const std::string name = "/r3-f3-completion-" + std::to_string(getpid());
        const int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        check(fd >= 0, "exclusive POSIX segment");
        check(shm_unlink(name.c_str()) == 0, "unlink owned name after open");
        check(ftruncate(fd, layout.bytes) == 0, "size segment");
        writer = mmap(nullptr, layout.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        reader = mmap(nullptr, layout.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        check(writer != MAP_FAILED && reader != MAP_FAILED && writer != reader, "two shared mappings");
        check(v26::init(writer, layout.bytes, shape, 2, {1,1}, 73) == Refusal::None, "initialize wire");
    }
    ~Segment() { munmap(writer, layout.bytes); munmap(reader, layout.bytes); }
};
static void completion() {
    Segment s;
    auto* w = static_cast<Header*>(s.writer);
    auto* r = static_cast<Header*>(s.reader);
    auto& lane = w->lane[0];
    constexpr uint32_t seq = 19;
    constexpr uint64_t closure = 9;
    auto* q = lane_request(s.writer, 0, seq);
    q->sequence = seq; q->placement_epoch = 7; q->generation_slot = 1;
    lane.request_sequence = seq; lane.done_sequence = seq - 1;
    lane.consumed_sequence = seq; lane.consumed_epoch = 7; lane.consumed_slot = 1;
    lane.drain_ack = closure;
    lane.done_epoch = 7; lane.done_slot = 1;
    check(!lane_quiesced(r, 0, closure, true), "past done is pending");
    lane.done_sequence = seq + 1;
    check(!lane_quiesced(r, 0, closure, true), "future done cannot satisfy exact join");
    lane.done_sequence = seq - 1;
    // Check the exact predicate called by lane_publish_done, including its inclusive boundary.
    check(!r3::lane_publish::permitted(seq, seq - 1), "parked prequeued sequence is ineligible");
    check(r3::lane_publish::permitted(seq, seq), "last real request remains eligible");
    check(r3::lane_publish::permitted(seq, UINT32_MAX), "unparked limit");
    const auto offset = w->regions[v26::index(Region::ResultPlanes)].offset;
    auto* result_w = ptr<uint16_t>(s.writer, offset);
    auto* result_r = ptr<uint16_t>(s.reader, offset);
    *result_w = 0;
    std::atomic<unsigned> phase{0};
    const char* mutation = std::getenv("F3_MUTATE");
    const bool early = mutation && std::strcmp(mutation, "release-before-result") == 0;
    check(!mutation || early, "recognized negative control");
    std::thread producer([&] {
        // Test-only negative control: force a released but unfinished payload.
        // This does not claim to mutate or execute the device release primitive.
        if (early) store(&lane.done_sequence, seq);
        phase.store(1, std::memory_order_release);
        await([&] { return phase.load(std::memory_order_acquire) == 2; });
        *result_w = 0x3f80; // sentinel payload, not a fake native expert result
        if (!early) store(&lane.done_sequence, seq);
    });
    await([&] { return phase.load(std::memory_order_acquire) == 1; });
    const bool unpublished = load(&r->lane[0].done_sequence) != seq;
    const bool untouched = *result_r == 0;
    phase.store(2, std::memory_order_release);
    await([&] { return load(&r->lane[0].done_sequence) == seq; });
    // Read before thread join: the done acquire is the payload hand-off.
    const uint16_t visible = unpublished ? *result_r : 0;
    producer.join();
    check(unpublished && untouched, "no completion before payload write");
    check(visible == 0x3f80, "payload visible after done acquire");
    check(publish_done_identity(s.writer, 0), "publish completed request identity");
    check(lane_quiesced(r, 0, closure, true), "exact identity and closure are quiescent");
    lane.consumed_sequence = seq - 1;
    check(!lane_quiesced(r, 0, closure, true), "old consumption holds drain open");
    lane.consumed_sequence = seq;
    lane.consumed_slot = 0;
    check(!lane_quiesced(r, 0, closure, true), "wrong consumed generation refused");
    lane.consumed_slot = 1;
    lane.consumed_epoch = 6;
    check(!lane_quiesced(r, 0, closure, true), "wrong consumed epoch refused");
    lane.consumed_epoch = 7;
    lane.drain_ack = closure - 1;
    check(!lane_quiesced(r, 0, closure, true), "stale closure refused");
    lane.drain_ack = closure;
    q->sequence = seq + kLaneSlots;
    check(!publish_done_identity(s.writer, 0), "recycled ring entry cannot certify older completion");
    q->sequence = seq; q->placement_epoch = 0;
    check(!publish_done_identity(s.writer, 0), "zero completed epoch refused");
    q->placement_epoch = 7; q->generation_slot = v26::kGenerationSlots;
    check(!publish_done_identity(s.writer, 0), "wide completed generation refused");
}
int main() {
    completion();
    std::printf("PASS completion contract (1 case; %u checks)\n", checks);
}

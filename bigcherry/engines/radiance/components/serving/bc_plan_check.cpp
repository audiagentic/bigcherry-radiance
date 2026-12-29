/* bc_plan_check.cpp -- see bc_plan_check.h (BigCherry managed patch rad0011, RSC08 A3). */
#include "bc_plan_check.h"

#include "admission.h"
#include "bc_serving_engine.h"
#include "serving_codec.h"
#include "strict_json.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace bc_plan {
namespace {
namespace v2 = bc::serving::v2;
Mode g_mode = Mode::none;
std::string g_out;
std::string g_rank_out;
v2::EnginePlan g_expected;
std::vector<std::string> g_bdfs;

int report(const v2::ConfigError& e) {
    if (e.room_refusal)
        std::fprintf(stderr, "BC_SERVING_ADMISSION_REFUSAL=%s\n",
                     v2::room_refusal_json(*e.room_refusal).c_str());
    std::fputs(v2::render_human("radiance", e).c_str(), stderr);
    std::fflush(stderr);
    return v2::exit_code_of(e);
}

int usage(const std::string& flag, const std::string& message) {
    return report(v2::make_error(v2::ConfigErrorCode::invalid_value, flag, message, "--plan-memory FILE alone"));
}
}  // namespace

namespace {
long long g_available_at_start_kb = 0;
}  // namespace

long long mem_available_kb_now() {
    std::ifstream meminfo("/proc/meminfo");
    for (std::string line; std::getline(meminfo, line);)
        if (line.rfind("MemAvailable:", 0) == 0) return std::atoll(line.c_str() + 13);
    return 0;
}

long long mem_available_kb_at_start() { return g_available_at_start_kb; }

void arm(const v2::EnginePlan& expected) {
    g_expected = expected;
    g_bdfs = bc_serving_engine_bdfs();
    g_mode = Mode::check;
}

int take_flags(int* argc, char*** argv) {
    g_mode = Mode::none;   // each call starts from nothing, so the card-free test can run many scenarios in one process
    g_available_at_start_kb = mem_available_kb_now();
    g_out.clear();
    g_rank_out.clear();
    g_expected = v2::EnginePlan{};
    g_bdfs.clear();
    int w = 1;
    for (int i = 1; i < *argc; ++i) {
        const char* a = (*argv)[i];
        if (std::strcmp(a, "--plan-memory-ranks") == 0) {
            if (!g_rank_out.empty()) return usage(a, "given twice");
            if (i + 1 >= *argc || !*(*argv)[i + 1]) return usage(a, "needs a value");
            g_rank_out = (*argv)[++i];
            continue;
        }
        if (std::strcmp(a, "--plan-memory") != 0) {
            (*argv)[w++] = (*argv)[i];
            continue;
        }
        if (!g_out.empty()) return usage(a, std::string(a) + " given twice");
        if (i + 1 >= *argc || !*(*argv)[i + 1]) return usage(a, std::string(a) + " needs a value");
        g_out = (*argv)[++i];
    }
    (*argv)[w] = nullptr;
    *argc = w;
    if (!g_rank_out.empty() && g_out.empty()) return usage("--plan-memory-ranks", "requires --plan-memory");
    if (!g_out.empty()) {
        g_mode = Mode::measure;
        return 0;
    }
    // a start from a measured manifest: its plan is the one to admit (rad0070 holds it; nothing else supplies one)
    v2::EnginePlan expected;
    if (bc_serving_expected_plan(&expected)) arm(expected);
    return 0;
}

Mode mode() { return g_mode; }
const std::string& measure_out() { return g_out; }
const std::string& rank_measure_out() { return g_rank_out; }

int report_host_room_if_short(std::string_view resource, int64_t headroom_bytes,
                             const std::vector<std::pair<std::string, int64_t>>& components) {
    if (g_mode != Mode::check) return 0;
    const long long kb = mem_available_kb_now();
    if (kb <= 0 || kb > (9007199254740991LL / 1024)) return 0;
    if (v2::Status e = v2::check_host_room(resource, kb * 1024, headroom_bytes, components))
        if (e->room_refusal) return report(*e);
    return 0;
}

int report_zero_pool_unproved(size_t rank, int64_t have_bytes, int64_t need_bytes) {
    const std::string card = rank < g_bdfs.size() ? g_bdfs[rank] : std::to_string(rank);
    const std::string why = need_bytes < 0
        ? "card " + card + ": with a host drafter or copyless residents experts stay in host memory"
        : "card " + card + " has " + std::to_string(have_bytes) + " bytes for weights, holding all its experts needs " +
              std::to_string(need_bytes) + ", " + std::to_string(need_bytes - have_bytes) + " short";
    return report(v2::make_error(v2::ConfigErrorCode::plan_mismatch, "spec.resources.host.pool_mib",
                                 "zero host pool: " + why, "measure again, or state host-pool-mib"));
}

int report_exact_pool_shortfall(int64_t available_bytes, int64_t required_bytes) {
    if (g_mode != Mode::check || available_bytes < 0 || required_bytes <= available_bytes) return 0;
    if (v2::Status e = v2::check_host_room("host_pool", available_bytes, 0,
                                          {{"host_pool", required_bytes}}))
        if (e->room_refusal) return report(*e);
    return 0;
}

bool rank_ledger(const RankRoom& r, RankLedger* out) {
    constexpr int64_t wire_max = 9007199254740991LL; /* I-JSON integer limit */
    constexpr int64_t mib = int64_t(1) << 20;
    for (int64_t n : {r.free, r.drift, r.headroom, r.host_reserve, r.held_out, r.claim, r.arena, r.staging, r.queue_bytes,
                      r.queue_scratch, r.prefetch, r.host_pinned, r.stage, r.n_queues, r.statics, r.weights_mib, r.kv_mib})
        if (n < 0 || n > wire_max) return false;
    const __int128 beside = (__int128)r.arena + r.staging + (__int128)r.n_queues * r.queue_bytes + r.queue_scratch +
                            r.prefetch + r.host_pinned + r.stage;
    const __int128 fixed = beside + r.statics;
    const __int128 required = beside + (__int128)mib * ((__int128)r.weights_mib + r.kv_mib);
    if (required <= 0 || required > wire_max || fixed > required) return false;
    const int64_t reserve = r.claim > 0 ? 0 : std::max(r.headroom, r.host_reserve);
    const __int128 whole = r.claim > 0 ? (__int128)r.claim : (__int128)r.free + r.held_out;
    const __int128 usable = std::min<__int128>(r.free, whole - r.drift - reserve);
    out->fixed = (int64_t)fixed;
    out->required = (int64_t)required;
    out->reserve = reserve;
    out->usable = (int64_t)usable;
    out->margin = (int64_t)(usable - required);
    return true;
}

size_t limiting_rank(const std::vector<RankRoom>& rooms, const std::vector<RankLedger>& ledgers) {
    size_t at = 0;
    for (size_t i = 1; i < ledgers.size(); ++i)
        if (ledgers[i].margin < ledgers[at].margin ||
            (ledgers[i].margin == ledgers[at].margin && rooms[i].bdf < rooms[at].bdf))
            at = i;
    return at;
}

std::string rank_ledger_report(const std::vector<RankRoom>& rooms, const std::vector<RankLedger>& ledgers) {
    auto mib = [](int64_t bytes) { return (double)bytes / (1 << 20); };
    std::ostringstream out;
    out << std::fixed << std::setprecision(2);
    for (size_t i = 0; i < rooms.size(); ++i) {
        const RankRoom& r = rooms[i];
        const RankLedger& l = ledgers[i];
        out << "radiance: rank ledger: rank " << i << " " << r.bdf << ": free " << mib(r.free) << " MiB, drift "
            << mib(r.drift) << ", reserve " << mib(l.reserve) << ", usable " << mib(l.usable) << "; required "
            << mib(l.required) << " = arena " << mib(r.arena) << " + staging " << mib(r.staging) << " + queues "
            << mib(r.n_queues * r.queue_bytes) << " + queue scratch " << mib(r.queue_scratch) << " + prefetch "
            << mib(r.prefetch) << " + unified host " << mib(r.host_pinned) << " + prefill stage " << mib(r.stage)
            << " + weights " << r.weights_mib << " + kv " << r.kv_mib << "; margin " << mib(l.margin) << " MiB ("
            << l.margin << " bytes)\n";
    }
    const size_t at = limiting_rank(rooms, ledgers);
    out << "radiance: rank ledger: limiting rank " << at << " " << rooms[at].bdf << ": usable margin "
        << mib(ledgers[at].margin) << " MiB (" << ledgers[at].margin << " bytes)\n";
    return out.str();
}

int check(const v2::EnginePlan& live) {
    std::string binding_bdf;
    if (g_bdfs.size() == 1) {
        binding_bdf = g_bdfs.front();
    } else if (g_bdfs.size() == live.vram.cards.size() && !g_bdfs.empty()) {
        size_t limiting = 0;
        for (size_t i = 1; i < live.vram.cards.size(); ++i)
            if (live.vram.cards[i].free < live.vram.cards[limiting].free) limiting = i;
        binding_bdf = g_bdfs[limiting];
    }
    if (v2::Status e = v2::check_engine_plan(g_expected, live, binding_bdf)) {
        // A live plan that differs because the host could not hold the planned consumers (a build or the page cache took the
        // memory the owner admitted against: the engine then places a pinned consumer elsewhere and it is missing from the
        // live plan) is a host-room refusal, not drift: same structured needed/available/shortfall, typed room exit, and the
        // stored plan stays valid. Only a mismatch is re-read this way; an admitted plan is never turned into a refusal.
        if (e->code == v2::ConfigErrorCode::plan_mismatch) {
            std::vector<std::pair<std::string, int64_t>> pinned;
            for (const v2::PlanHostConsumer& c : g_expected.host)
                if (c.residence == v2::Residence::kPinned) pinned.push_back({c.name, c.bytes});
            const long long kb = mem_available_kb_now();
            if (kb > 0 && kb <= (9007199254740991LL / 1024))
                if (v2::Status room = v2::check_host_room("host_pool", kb * 1024, 0, pinned))
                    if (room->room_refusal) return report(*room);
        }
        return report(*e);
    }
    if (live.vram.expert_floor != g_expected.vram.expert_floor || live.vram.kv_resolved != g_expected.vram.kv_resolved)
        std::fprintf(stderr, "radiance: plan check: expert floor %lld -> %lld bytes, KV pool %lld -> %lld bytes\n",
                     (long long)g_expected.vram.expert_floor, (long long)live.vram.expert_floor,
                     (long long)g_expected.vram.kv_resolved, (long long)live.vram.kv_resolved);
    const v2::AdmissionMargins m = v2::admission_margins(g_expected, live);
    std::fprintf(stderr,
                 "radiance: plan check: admitted: claimable %lld >= required %lld bytes (margin %lld); resolved KV %lld "
                 "bytes, %.2f times the cache's minimum of %lld\n",
                 (long long)m.claimable, (long long)m.required_total, (long long)(m.claimable - m.required_total),
                 (long long)m.kv_resolved,
                 m.kv_one_session > 0 ? (double)m.kv_resolved / (double)m.kv_one_session : 0.0,
                 (long long)m.kv_one_session);
    std::fflush(stderr);
    return 0;
}

}  // namespace bc_plan

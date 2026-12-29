/* trace_test.cpp -- the host KV tier's observable behaviour over seeded op sequences, compared line by line with the
 * recorded fixtures (tests/golden). It drives only the public interfaces of IdleTiers, PrefixCache and KVManager over
 * host memory, so the same source runs against the engine before and after a change to the tier's internals.
 *
 *   bc_kv_cache_trace_test [golden-dir]            compare
 *   bc_kv_cache_trace_test golden-dir --record     rewrite the fixtures
 *   bc_kv_cache_trace_test golden-dir --print      the full lines, to diff two builds where a digest differs
 *
 * The fixtures were recorded from the tier before it had cache methods: Radiance 2.4.1 with the managed patches
 * rad0076 and rad0078-rad0081, plus golden/pre-seam-dedup.diff and nothing else. That diff is the one change the
 * seam makes to what the tier does here: a key forgotten and published again while it waited got two copy jobs.
 * Slice 2 recorded them again for prefix closure, the one intended change: removing an entry for good removes its
 * subtree, and a drop the tiers make is settled after the reports and rebinds. The fixtures before it are kept in
 * golden-pre-closure. They include two fixes from the closure's review (each switched off in turn to show it): GPU
 * blocks a pending write-back still reads are kept until it reports, and a descendant held by a waiting request
 * protects its ancestor from eviction wherever it is held. Record from a later tree only where a change of behaviour
 * is intended.
 *
 * Six of them were recorded again for upstream 2.8.0, which changed what copy-all does in three ways: a trim that
 * demoted too few goes on to evict the entries a full host refused; a stalled write-back queue resumes for an entry
 * worth more than the coldest host entry and stalls only when nothing can make room; and room wanted behind entries a
 * save pins is kept for the next plan. With those three switched off the tree of 2026-12-23 matched every earlier line.
 *
 * After every op the invariants (invariants.h) are checked; any violation fails the test.
 *
 * One line per op: what was done, what it returned (jobs, counts, entries the tier dropped), the tier's counters and a
 * digest of every key's state. The ops include transfers left outstanding while other ops run, whole batches that fail
 * (a failed rank), an arena smaller and larger than what is published, and a loan with stragglers. */
#include "invariants.h"
#include "mem/kv.h"
#include "mem/kvtier.h"
#include "mem/pools.h"
#include "mem/prefix.h"
#include "sched/mem_iface.h"
#include "rad_internal.h"

#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace rad;

namespace {
constexpr int32_t G_FULL = 1;
constexpr int kBlock = 16, kFamilies = 6, kMaxLen = 176;

struct Random {
    uint64_t x;
    uint64_t next() { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return x; }
    uint64_t below(uint64_t n) { return n ? next() % n : 0; }
};

/* A family is one conversation; a longer prompt of it extends a shorter one. */
std::vector<int32_t> prompt_of(int family, int len) {
    std::vector<int32_t> v;
    for (int i = 0; i < len; ++i) v.push_back(1000 * (family + 1) + i);
    return v;
}

std::vector<KVGroupInfo> groups() {
    KVGroupInfo k;
    k.name = "full";
    k.decl.kind = RAD_KV_FULL;
    k.decl.dtype = RAD_BF16;
    k.decl.n_head_kv = 2;
    k.decl.head_dim = 8;
    k.block_size = kBlock;
    k.layers = {0, 1};
    return {KVGroupInfo{}, k};
}

struct Scenario {
    const char* name;
    uint64_t seed;
    int slots;      /* host tier size in entries */
    int under;      /* blocks a long-lived sequence holds at the bottom of the pool (of 512): the rest is what is left */
    bool comes_and_goes;   /* that sequence ends and returns, leaving entries stranded above a loan's mark */
    int ops;
    const char* method = "copy-all";   /* method recorded by the golden fixtures */
};

class Run {
public:
    explicit Run(const Scenario& s) : sc_(s), r_{s.seed} {}

    bool build(const char* size = nullptr) {
        cfg_.vram_weights_mib = 1;
        cfg_.vram_kv_mib = 1;
        cfg_.gpu_headroom_mib = 1;
        cfg_.host_pool_mib = 0;
        cfg_.max_seqs = 16;
        cfg_.checkpoint_interval = 64;
        cfg_.checkpoint_slots = 0;
        cfg_.prefix_cache = true;
        if (pools_.configure(cfg_, 0, &rad_malloc_allocator(), &rad_malloc_allocator()) < 0) return false;
        if (kv_.configure(groups(), cfg_, pools_.kv()) < 0) return false;
        if (pc_.configure(cfg_, &kv_, cfg_.checkpoint_interval) < 0) return false;
        IdleTiers::Config c;
        c.host_cap_bytes = sc_.slots * 1024;
        c.entry_bytes = 1024;
        c.block_tokens = kBlock;
        bc::kv_cache::Window window;
        if (size && !window.parse(size)) return false;
        c.method = window.method(sc_.method);
        if (tiers_.configure(c) < 0 || !tiers_.host_on()) return false;
        if (size) pc_.configure_window(tiers_, window, kv_.total_blocks(G_FULL) * kBlock);
        pc_.set_tiers(&tiers_);
        tiers_.set_drop_sink([this](const BlockHash& h) {
            note_ += " lost=" + name(h);
            pc_.drop_offdevice(h);
        });
        for (int f = 0; f < kFamilies; ++f) {
            const std::vector<int32_t> t = prompt_of(f, kMaxLen);
            BlockHash parent;
            for (int b = 0; (b + 1) * kBlock <= kMaxLen; ++b) {
                const BlockHash up = parent;
                parent = chain_block_hash(parent, t.data() + b * kBlock, kBlock, nullptr, 0, b * kBlock);
                keys_.push_back(parent);
                if (b > 0) parents_[{parent.lo, parent.hi}] = up;
                names_[{parent.lo, parent.hi}] = std::to_string(f) + "." + std::to_string(b);
            }
        }
        total_ = kv_.total_blocks(G_FULL);
        if (tiers_.exclusive()) pc_.note_reserve(G_FULL, 12);   /* an overlap smaller than most hosts here */
        if (sc_.under > 0) {
            if (kv_.add_sequence(kHolder) != RAD_OK || kv_.ensure(kHolder, (int64_t)kBlock * sc_.under) != RAD_OK)
                return false;
            holding_ = true;
        }
        return true;
    }

    std::string name(const BlockHash& h) const {
        const auto it = names_.find({h.lo, h.hi});
        return it == names_.end() ? "?" : it->second;
    }

    std::string jobs(const std::vector<TierJob>& v) const {
        static const char* kind[] = {"wb", "up", "drop"};
        std::string s = " [";
        for (const TierJob& j : v) {
            s += std::string(kind[(int)j.kind]) + ":" + name(j.key) + "@" + std::to_string(j.host_slot);
            for (int32_t b : j.blocks) s += "/" + std::to_string(b);
            s += " ";
        }
        return s + "]";
    }

    /* What every public query says about every key, and the counters. */
    std::string state() const {
        uint64_t d = 1469598103934665603ull;
        for (const BlockHash& h : keys_) {
            const unsigned bits = (unsigned)tiers_.tier_of(h) | (tiers_.resident_off_device(h) << 2) |
                                  (tiers_.droppable(h) << 3) | (tiers_.no_copy_coming(h) << 4) |
                                  (tiers_.doomed(h) << 5);
            d = (d ^ bits) * 1099511628211ull;
        }
        const IdleTiers::Stats s = tiers_.stats();
        char out[320];
        std::snprintf(out, sizeof out,
                      " | host=%lld drop=%lld up=%lld hd=%lld fail=%lld held=%lld hit=%lld slots=%lld wait=%d "
                      "starved=%d n=%lld res=%lld pool=%lld ev=%lld pdrop=%lld %016llx",
                      (long long)s.to_host, (long long)s.dropped, (long long)s.promoted, (long long)s.host_drops,
                      (long long)s.failures, (long long)s.held_back, (long long)s.host_hits,
                      (long long)const_cast<IdleTiers&>(tiers_).arena().used_slots(), (int)tiers_.writeback_waiting(),
                      (int)tiers_.starved(), (long long)pc_.size(), (long long)pc_.resident(),
                      (long long)kv_.pool_bytes_used(G_FULL), (long long)pc_.stats().evictions,
                      (long long)pc_.stats().drops, (unsigned long long)d);
        return out;
    }

    /* The engine's restore: the binding's plan (room made, chain cut), promote, reserve, cut where the pool ran out,
     * report each job, rebind what landed. */
    std::string restore(const std::vector<int32_t>& tokens, bool whole_only) {
        Request q;
        q.id = 1 + r_.below(4);
        q.prompt = tokens;
        PCBinding<PrefixCache> binding(&pc_);
        RestoreResult res{};
        std::string flushed;
        /* The engine's bounded flush: land what is out, then copy and land what waits. */
        binding.flush_fn = [this, &flushed]() {
            bool landed = false;
            for (int round = 0; round < 64; ++round) {
                if (flying_.empty()) {
                    std::vector<TierJob> batch;
                    pc_.plan_writeback(8, &batch);
                    if (batch.empty()) break;
                    flying_.push_back(std::move(batch));
                }
                flushed += " flush" + jobs(flying_.front()) + " ";
                report_batch(flying_.front(), 0, &flushed);
                flying_.pop_front();
                landed = true;
            }
            if (landed) ++seen_["flush"];
            return landed;
        };
        const std::vector<BlockHash> want = binding.restore_plan(q, 0, whole_only, &res);
        std::vector<TierJob> planned;
        for (const BlockHash& h : want) {
            TierJob j;
            if (!tiers_.plan_promote(h, &j)) break;
            planned.push_back(std::move(j));
        }
        std::vector<int32_t> ids;
        const int64_t m = kv_.reserve_blocks(G_FULL, (int64_t)planned.size(), &ids);
        if (res == RestoreResult::Cut) ++seen_["restore cut"];
        if (res == RestoreResult::Declined) ++seen_["restore declined"];
        std::string out = "plan=" + std::to_string((int)res) + " want=" + std::to_string(want.size()) + " got=" +
                          std::to_string(m) + flushed + jobs(planned);
        for (size_t i = 0; i < planned.size(); ++i) {
            TierJob& j = planned[i];
            const bool reserved = (int64_t)i < m;
            j.started = reserved;
            j.blocks.clear();
            if (reserved) j.blocks.push_back(ids[i]);
            const bool ok = reserved && r_.below(8) != 0;
            if (!ok) {
                for (int32_t b : j.blocks) kv_.release_block(G_FULL, b);
                j.blocks.clear();
                ++seen_[reserved ? "restore failed" : "restore not started"];
            }
            tiers_.report(j, ok, rad_mono_ns());
            if (!ok) continue;
            if (pc_.rebind(j.key, j.blocks) != RAD_OK) {
                kv_.release_block(G_FULL, j.blocks[0]);
                tiers_.forget(j.key);
                out += " refused=" + name(j.key);
            } else {
                ++seen_["restored"];
            }
        }
        /* As the engine does, after the rebinds: what a failed promotion took with it leaves the index. */
        const int64_t settled = pc_.settle();
        if (settled) out += " settled=" + std::to_string(settled);
        return out;
    }

    std::string publish() {
        const int family = (int)r_.below(kFamilies), len = kBlock + (int)r_.below(kMaxLen - kBlock + 1);
        std::string out = "publish " + std::to_string(family) + "x" + std::to_string(len);
        if (live_.size() >= 8) return out + " skipped";
        const std::vector<int32_t> tokens = prompt_of(family, len);
        if (r_.below(2)) out += " " + restore(tokens, false);
        const uint64_t id = next_id_++;
        if (kv_.add_sequence(id) != RAD_OK) return out + " add-refused";
        std::vector<std::vector<int32_t>> found;
        /* Half recompute from the start: the cache takes the new blocks for entries it only had off the card. */
        const bool reuse = r_.below(4) != 0;
        const CacheHit hit = pc_.lookup(tokens, {}, &found);
        out += " hit=" + std::to_string(hit.n_attn_tokens);
        const bool adopted = reuse && hit.n_attn_tokens > 0;
        if (adopted && kv_.adopt(id, G_FULL, found[0], hit.n_attn_tokens) != RAD_OK)
            return out + " adopt-failed";
        if (adopted) pc_.note_adopted(tokens, {}, 0, hit.n_attn_tokens);
        int st = kv_.ensure(id, len);
        if (st == RAD_E_FULL) {
            const int64_t a = pc_.trim(8), b = pc_.evict_lru(8);
            out += " room=" + std::to_string(a) + "+" + std::to_string(b);
            st = kv_.ensure(id, len);
        }
        if (st != RAD_OK) {
            kv_.free_sequence(id);
            return out + " full";
        }
        const int ins = pc_.insert(id, tokens, {}, {kv_.block_table(id, G_FULL)}, len, {}, -1,
                                   adopted ? hit.n_attn_tokens : 0);
        live_.push_back(id);
        return out + " insert=" + std::to_string(ins);
    }

    void report_batch(std::vector<TierJob>& batch, int outcome, std::string* out) {
        for (TierJob& j : batch) {
            const bool ok = outcome == 0 || (outcome == 1 && r_.below(4) != 0);
            if (tiers_.doomed(j.key)) ++seen_["doomed report"];
            tiers_.report(j, ok);
            ++seen_[ok ? "copied" : "copy failed"];
            *out += ok ? "+" : "-";
        }
    }

    std::string step() {
        const uint64_t k = r_.below(100);
        if (k < 24) return publish();
        if (k < 34) {
            if (live_.empty()) return "free none";
            const size_t i = (size_t)r_.below(live_.size());
            const uint64_t id = live_[i];
            kv_.free_sequence(id);
            live_.erase(live_.begin() + (ptrdiff_t)i);
            return "free " + std::to_string(id);
        }
        if (k < 46) { /* the engine plans a batch and goes on stepping */
            if (flying_.size() >= 3) return "copy window-full";
            std::vector<TierJob> batch;
            pc_.plan_writeback(1 + (int64_t)r_.below(8), &batch);
            std::string out = "copy" + jobs(batch);
            if (!batch.empty()) flying_.push_back(std::move(batch));
            return out;
        }
        if (k < 57) {
            if (flying_.empty()) return "land none";
            /* 0 landed, 1 some jobs failed, 2 the whole batch failed (a rank's copy did not land) */
            const int outcome = r_.below(10) == 0 ? 2 : r_.below(8) == 0 ? 1 : 0;
            if (outcome == 2) ++seen_["batch failed"];
            std::string out = "land " + std::to_string(outcome) + " ";
            report_batch(flying_.front(), outcome, &out);
            flying_.pop_front();
            return out;
        }
        if (k < 62) {
            std::vector<TierJob> room;
            tiers_.plan(1 + (int)r_.below(4), &room);
            std::string out = "room" + jobs(room);
            for (TierJob& j : room) {
                tiers_.report(j, true);
                ++seen_["host drop"];
            }
            pc_.settle();
            return out;
        }
        if (k < 69) {
            const int64_t goal = r_.below(2) ? 0 : (int64_t)(total_ - (int64_t)r_.below(total_ - sc_.under + 1)) * kBlock;
            const int64_t before = pc_.stats().evictions;
            const int64_t n = pc_.drop_clean(goal);
            if (pc_.stats().evictions > before) ++seen_["straggler"];
            return "loan " + std::to_string(goal) + " -> " + std::to_string(n);
        }
        if (k < 74) {
            const int64_t n = (int64_t)r_.below(16);
            return "trim " + std::to_string(n) + " -> " + std::to_string(pc_.trim(n));
        }
        if (k < 78) {
            const int64_t n = (int64_t)r_.below(6);
            return "evict " + std::to_string(n) + " -> " + std::to_string(pc_.evict_lru(n));
        }
        if (k < 89) {
            const int family = (int)r_.below(kFamilies), len = kBlock + (int)r_.below(kMaxLen - kBlock + 1);
            const bool whole = r_.below(4) == 0;
            return "restore " + std::to_string(family) + "x" + std::to_string(len) + (whole ? " whole " : " ") +
                   restore(prompt_of(family, len), whole);
        }
        if (k < 95) {
            const uint64_t req = 1 + r_.below(4);
            if (r_.below(2)) {
                pc_.hold(req, prompt_of((int)r_.below(kFamilies), kMaxLen), {});
                return "hold " + std::to_string(req);
            }
            pc_.release(req);
            return "release " + std::to_string(req);
        }
        if (k < 99) {
            if (sc_.comes_and_goes) return toggle_holder();
            pc_.begin_step();
            return "step";
        }
        /* Everything unused for a nanosecond: the oldest one or two. */
        const int64_t n = pc_.expire(rad_mono_ns(), 1);
        if (n) ++seen_["expired"];
        return "expire -> " + std::to_string(n);
    }

    std::string toggle_holder() {
        if (holding_) {
            kv_.free_sequence(kHolder);
            holding_ = false;
            return "holder ends";
        }
        if (kv_.add_sequence(kHolder) != RAD_OK) return "holder refused";
        if (kv_.ensure(kHolder, (int64_t)kBlock * sc_.under) != RAD_OK) {
            kv_.free_sequence(kHolder);
            return "holder does not fit";
        }
        holding_ = true;
        return "holder returns";
    }

    std::vector<std::string> trace() {
        std::vector<std::string> lines;
        for (int op = 0; op < sc_.ops; ++op) {
            note_.clear();
            std::string what = step();
            lines.push_back(std::to_string(op) + " " + what + note_ + state());
            check(op);
        }
        return lines;
    }

    /* invariants.h after every op. The first violation of each kind is printed with its op. */
    void check(int op) {
        std::vector<TierJob> out;
        for (const auto& batch : flying_) out.insert(out.end(), batch.begin(), batch.end());
        const InvariantReport r = CacheMethodTestAccess::check(tiers_, pc_, out, [this](const BlockHash& h, BlockHash* p) {
            const auto it = parents_.find({h.lo, h.hi});
            if (it == parents_.end()) return false;
            *p = it->second;
            return true;
        });
        for (const auto& [kind, n] : r.broken) {
            if (broken_[kind] == 0)
                std::fprintf(stderr, "%s op %d: %s\n", sc_.name, op, r.first.c_str());
            broken_[kind] += n;
        }
    }
    /* Violations per kind over the whole trace. */
    std::map<std::string, int64_t> broken_;

    std::map<std::string, int64_t> seen_;
    const IdleTiers& tiers() const { return tiers_; }

private:
    static constexpr uint64_t kHolder = 1u << 30;
    Scenario sc_;
    Random r_;
    Config cfg_;
    Pools pools_;
    KVManager kv_;
    PrefixCache pc_;
    IdleTiers tiers_;
    std::vector<BlockHash> keys_;
    std::map<std::pair<uint64_t, uint64_t>, std::string> names_;
    std::map<std::pair<uint64_t, uint64_t>, BlockHash> parents_;
    std::vector<uint64_t> live_;
    std::deque<std::vector<TierJob>> flying_;
    std::string note_;
    bool holding_ = false;
    uint64_t next_id_ = 1;
    int64_t total_ = 0;
};

const Scenario kScenarios[] = {
    {"roomy", 0x510e527fade682d1ull, 128, 0, false, 900},
    {"mid", 0xbb67ae8584caa73bull, 24, 0, false, 900},
    {"small-host", 0xa54ff53a5f1d36f1ull, 5, 0, false, 900},
    {"tight-pool", 0x3c6ef372fe94f82bull, 24, 440, false, 900},
    {"tight-pool-ample-host", 0x6a09e667f3bcc908ull, 128, 460, false, 900},
    {"full-pool", 0xcbbb9d5dc1059ed8ull, 128, 492, false, 2000},
    {"full-pool-small-host", 0x629a292a367cd507ull, 6, 488, false, 2000},
    {"loan-tiny-host", 0x5be0cd19137e2179ull, 3, 430, true, 2000},
    {"loan-small-host", 0x9b05688c2b3e6c1full, 12, 400, true, 2000},
    {"loan-ample-host", 0x1f83d9abfb41bd6bull, 128, 400, true, 2000},
};
/* One digest of every kChunk lines, each over all the lines before it too. */
constexpr size_t kChunk = 20;

std::vector<std::string> digests(const std::vector<std::string>& lines) {
    std::vector<std::string> out;
    uint64_t d = 1469598103934665603ull;
    for (size_t i = 0; i < lines.size(); ++i) {
        for (const char c : lines[i]) d = (d ^ (unsigned char)c) * 1099511628211ull;
        if ((i + 1) % kChunk == 0 || i + 1 == lines.size()) {
            char hex[17];
            std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long)d);
            out.push_back(hex);
        }
    }
    return out;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string dir = argc > 1 ? argv[1] : BC_KV_CACHE_GOLDEN;
    const bool record = argc > 2 && std::strcmp(argv[2], "--record") == 0;
    const bool print = argc > 2 && std::strcmp(argv[2], "--print") == 0;
    int bad = 0;
    std::map<std::string, int64_t> seen, broken;
    for (const Scenario& sc : kScenarios) {
        Run run(sc);
        if (!run.build()) {
            std::fprintf(stderr, "%s: setup failed\n", sc.name);
            return 2;
        }
        const std::vector<std::string> lines = run.trace();
        for (const auto& [k, v] : run.seen_) seen[k] += v;
        for (const auto& [k, v] : run.broken_) broken[k] += v;
        if (run.tiers().stats().held_back > 0) seen["held back"] += run.tiers().stats().held_back;
        if (print) {
            for (const std::string& l : lines) std::printf("%s %s\n", sc.name, l.c_str());
            continue;
        }
        const std::vector<std::string> now = digests(lines);
        if (!record) {
            auto all = sc;
            all.method = "overlap";
            Run alias(all);
            if (!alias.build("all") || digests(alias.trace()) != now || !alias.broken_.empty()) {
                std::fprintf(stderr, "%s: all differs from copy-all\n", sc.name);
                ++bad;
            }
        }
        const std::string path = dir + "/" + sc.name + ".digests";
        if (record) {
            std::ofstream out(path);
            for (const std::string& d : now) out << d << '\n';
            if (!out) return 2;
            continue;
        }
        std::ifstream in(path);
        std::string want;
        size_t i = 0;
        for (; i < now.size() && std::getline(in, want); ++i)
            if (want != now[i]) break;
        if (i != now.size() || std::getline(in, want)) {
            std::fprintf(stderr, "%s: differs in ops %zu..%zu (compare --print output of both builds)\n", sc.name,
                         i * kChunk, i * kChunk + kChunk - 1);
            ++bad;
        }
    }
    /* The same sequences under the overlap method: no fixtures, the invariants after every op. */
    if (!record && !print)
        for (Scenario sc : kScenarios) {
            sc.method = "";   /* exercise the engine default */
            Run run(sc);
            if (!run.build()) {
                std::fprintf(stderr, "%s: setup failed\n", sc.name);
                return 2;
            }
            const auto baseline = digests(run.trace());
            sc.method = "overlap";   /* explicit overlap must match the default */
            for (const char* name : {"auto", "reserve"}) {
                Run sized(sc);
                if (!sized.build(name) || digests(sized.trace()) != baseline || !sized.broken_.empty()) {
                    std::fprintf(stderr, "%s: %s differs from overlap\n", sc.name, name);
                    ++bad;
                }
            }
            for (const auto& [k, v] : run.broken_) broken[k] += v;
            const IdleTiers::Stats st = run.tiers().stats();
            seen["overlap copied"] += st.to_host;
            seen["overlap host drop"] += st.host_drops;
            seen["overlap restored"] += st.promoted;
        }
    /* A trace that never reaches a transition proves nothing about it. */
    for (const char* k : {"copied", "copy failed", "batch failed", "doomed report", "host drop", "held back",
                          "restored", "restore failed", "restore cut", "restore declined", "flush", "straggler",
                          "expired", "overlap copied", "overlap host drop", "overlap restored"}) {
        if ((record || print) && std::strncmp(k, "overlap", 7) == 0) continue;
        std::printf("%s=%lld ", k, (long long)seen[k]);
        if (seen[k] <= 0) {
            std::fprintf(stderr, "\nno '%s' in any scenario\n", k);
            ++bad;
        }
    }
    std::printf("\ninvariants:");
    for (const char* k : {"slots", "jobs", "index", "front", "closure", "quarantine", "leaves"}) {
        std::printf(" %s=%lld", k, (long long)broken[k]);
        if (broken[k] > 0) ++bad;
    }
    std::printf("\n%s\n", bad ? "FAIL" : record ? "recorded" : "OK");
    return bad ? 1 : 0;
}

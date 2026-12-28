/* xprefetch.h -- next-layer expert prefetch at decode: what the host half (xprefetch.cpp) and the
 * kernels (xprefetch.hip) share.
 *
 * Under expert-tiered placement, a routed layer's GEMMs read off-card experts from the pinned host
 * pool across the link. A layer's router input predicts the next routed layer's choice well, so at
 * each routed layer the prefetch applies the next layer's router to this layer's router input,
 * copies the likeliest pinned-pool experts onto the card with the DMA engine, and points the next
 * layer's weight tables at the copies just before its GEMMs.
 *
 * Results never change: a copy holds the bytes of the pool slot it came from, and an entry is
 * redirected only where it still names that slot (compare-and-swap; a heat-engine move wins) and
 * only once the copy has landed. Late copies go unused; nothing waits for them.
 *
 * A weight two ops read is in a table of each (MoeQ declares the routed gate_up as moe_gemm_q and
 * as the fused moe_gemm_q_gated over the same run), so the map keeps an entry per table and each is
 * redirected on its own: an op refreshes only its own table, at its issue, so the other may hold an
 * older address or, never issued, none yet (xp_unit_slot).
 *
 * Pieces, per routed layer l predicting l+1:
 *   - at l's router input (Ctx::xp_predict): on its own stream, riding behind the compute dispatch
 *     that reads the input, xp_logits applies l+1's router and xp_plan writes the chosen copies to
 *     a mailbox in pinned host memory;
 *   - after l's routed down GEMM (Ctx::xp_mark): a ride on the compute stream that the DMA list
 *     polls, so the copies cross the link under l+1's attention, not under l's streamed experts;
 *   - a host thread hands each mailbox to the prefetch DMA queue: wait for the mark, copy, then
 *     write the request number to the group's done word;
 *   - before l+1's routed GEMMs (Ctx::xp_step, compute stream): restore the previous layer's
 *     entries (its GEMMs are earlier in the stream) and redirect l+1's if the done word matches.
 * The ring holds kXpGroups layers of kXpSlots copies; a group is reused three layers later, after
 * the step that restored its entries. */
#pragma once
#include <cstdint>

namespace rad {

constexpr int kXpSlots    = 2;    /* copies a layer: the link fits about two units between the marks */
constexpr int kXpGroups   = 3;
constexpr int kXpMaxRows  = 16;   /* decode passes; a wider pass makes no prediction */
constexpr int kXpMaxK     = 16;
constexpr int kXpMaxNe    = 512;
constexpr int kXpMaxPools = 4;
constexpr int kXpParts    = 4;    /* the weights one expert's unit is made of */
constexpr int kXpTabs     = 2;    /* the weight tables one weight may be read through */
constexpr int kXpEnts     = kXpParts * kXpTabs;   /* an expert's map entries, [part][table] */

constexpr int64_t  kXpWindow    = 2048;
constexpr double   kXpMinUse    = 0.30;
constexpr uint32_t kXpMinJudged = 512;
constexpr uint32_t kXpMinUsed   = 128;
static_assert(kXpMinUsed <= (uint32_t)(kXpMinUse * kXpMinJudged), "would rest a window the share test passes");
constexpr int64_t  kXpRest      = 8192;

/* BC_RSC61: what decides whether a pass predicts, apart from the kernels, so a host test runs the code the
 * engine runs: the pass count, the rest a poor payoff orders, and the gate for nothing to fetch. */
enum class XpVerdict { Keep, LowShare, FewUsed };
struct XpPayoff {
    int      last_layer = -1;      /* the last layer asked for: a lower one starts a pass */
    int64_t  passes = 0, rest_until = 0, rests = 0;
    int64_t  calls = 0;            /* routed layers asked while not resting, predicted or not */
    int64_t  made = 0;             /* predictions in this window */
    uint32_t snap_copied = 0, snap_routed = 0;
    bool     have_snap = false, judge = false;
    bool     any_off = true;       /* an expert this rank computes is off the card */
    /* What the card run must show: closings of the gate, those right after a pass that predicted, and passes
     * from the second closed one on that still had a restore or a request pending (none expected). */
    int      closed_run = 0;
    bool     predicted = false, closed_after_predict = false;
    int64_t  checked = 0;          /* second closed passes of a closing after a predicting pass: the check ran */
    int64_t  closings = 0, closings_after_predict = 0, pending_violations = 0;

    /* At each routed layer: whether to predict there. */
    bool gate(int layer, bool new_pass, bool pending) {
        if (new_pass) {
            ++passes;
            if (any_off) {
                closed_run = 0;
            } else if (++closed_run == 1) {
                ++closings;
                closed_after_predict = predicted;
                if (predicted) ++closings_after_predict;
            } else {
                if (closed_run == 2 && closed_after_predict) ++checked;
                if (pending) ++pending_violations;
            }
            predicted = false;
        }
        last_layer = layer;
        return any_off && passes >= rest_until;
    }
    /* After gate(), at a layer of a prefetch that is not resting; `predict` = a prediction was made for it. A layer
     * the gate closed counts as a prediction of which nothing was used, so the rest comes at the same pass. True
     * when the window is full. */
    bool asked(bool predict) {
        if (predict) {
            predicted = true;
            ++made;
        }
        return ++calls % kXpWindow == 0;
    }
    /* At a full window: whether the counters can have moved since the last one, so they are worth a copy. */
    bool take_copy() {
        const bool copy = made > 0;
        made = 0;
        return copy;
    }
    /* The counters of one window ago. The first window after a rest is not judged (its counters predate the
     * rest), so each rest is followed by one full fresh window. */
    XpVerdict judge_window(uint32_t copied, uint32_t routed, uint32_t* dc, uint32_t* dr) {
        *dc = copied - snap_copied;
        *dr = routed - snap_routed;
        snap_copied = copied;
        snap_routed = routed;
        const bool low_share = *dc >= kXpMinJudged && (double)*dr < kXpMinUse * (double)*dc;
        const bool few_used = *dr < kXpMinUsed;
        if (judge && (low_share || few_used)) {
            rest_until = passes + kXpRest;
            judge = false;
            ++rests;
            return low_share ? XpVerdict::LowShare : XpVerdict::FewUsed;
        }
        judge = true;
        return XpVerdict::Keep;
    }
};

/* One copied unit: its table entries, what they held and what they hold while patched, and where the
 * layer's routing counts say whether the step used it. */
struct XpRec {
    void**         ent[kXpEnts];
    void*          oldv[kXpEnts];
    void*          newv[kXpEnts];
    const int32_t* cnt;
    int32_t        place;
    int32_t        pad;
};
struct XpJob {
    uint64_t src, dst, bytes, tag;    /* tag: the request's number, written after the rest */
};
/* A group's mailbox, in pinned host memory: xp_plan writes the jobs, then `seq`. */
struct XpBox {
    XpJob             jobs[kXpSlots];
    int32_t           n;
    volatile uint32_t seq;
};
struct XpPools {
    uint64_t lo[kXpMaxPools], hi[kXpMaxPools], stride[kXpMaxPools];
    int32_t  n;
};
/* Restored records: [0] units copied, [1] of them the step routed; [2] units planned. */
struct XpStats {
    unsigned int copied, routed, planned, pad;
};

/* Device bytes the prefetch takes for `layers` routed layers with largest expert unit `unit` bytes:
 * the ring and its side buffers (exactly what Ctx::xp_open allocates), each rounded to the card's
 * 2 MiB allocation grain. */
inline int64_t xp_device_bytes(int64_t unit, int64_t layers) {
    constexpr int64_t kGrain = (int64_t)2 << 20;
    auto grains = [](int64_t b) { return (b + kGrain - 1) / kGrain * kGrain; };
    const int64_t ring  = (int64_t)kXpGroups * kXpSlots * unit;
    const int64_t small = (int64_t)sizeof(XpRec) * kXpGroups * kXpSlots + 4 * kXpGroups + (int64_t)sizeof(XpStats) +
                          4 * (int64_t)kXpGroups * kXpMaxRows * kXpMaxNe + layers * kXpMaxNe * kXpEnts * 8 +
                          layers * kXpMaxNe * 4;
    return grains(ring) + grains(small);
}

#if defined(__HIPCC__)
#define RAD_XP_HD __host__ __device__
#else
#define RAD_XP_HD
#endif

/* Whether `v` lies in the pool slot of `st` bytes at `base`. */
RAD_XP_HD inline bool xp_in_slot(uint64_t v, uint64_t base, uint64_t st) {
    return v >= base && v - base < st;
}

/* The pool slot xp_plan copies an expert's unit from, read from what its map row `m` ([kXpParts]
 * [kXpTabs] entry addresses, null where none) points at now: the slot of the first of part 0's
 * entries that points into a pool and in which every other part with an entry has one. Returns the
 * pool's index, with the slot's start in *base, or -1: the expert is not served (m[0] null), or is
 * caught between two of the mover's patches (each table is patched at its own op's issue). One
 * table's entry outside the slot does not exclude the unit while another table's entry of the same
 * weight is in it: that op has not been issued since the weight moved, or ever (the unfused gate_up
 * while the fused op serves), and it refreshes its table before it reads it. The plan redirects
 * only the entries in the slot. With one table a weight this is the rule as it always was. */
RAD_XP_HD inline int xp_unit_slot(void** const* m, const XpPools& pools, uint64_t* base) {
    if (!m[0]) return -1;
    for (int a = 0; a < kXpTabs; ++a) {
        if (!m[a]) continue;
        const uint64_t p = (uint64_t)*(void* volatile*)m[a];
        int pi = -1;
        for (int i = 0; i < pools.n; ++i)
            if (p >= pools.lo[i] && p < pools.hi[i]) { pi = i; break; }
        if (pi < 0) continue;
        const uint64_t st = pools.stride[pi], b = pools.lo[pi] + ((p - pools.lo[pi]) / st) * st;
        bool ok = true;
        for (int q = 1; q < kXpParts && ok; ++q) {
            bool any = false, in = false;
            for (int c = 0; c < kXpTabs; ++c) {
                void** e = m[q * kXpTabs + c];
                if (!e) continue;
                any = true;
                if (xp_in_slot((uint64_t)*(void* volatile*)e, b, st)) in = true;
            }
            ok = !any || in;
        }
        if (ok) {
            *base = b;
            return pi;
        }
    }
    return -1;
}

#undef RAD_XP_HD

}  /* namespace rad */

extern "C" int rad_xp_logits_launch(const uint16_t* h, const uint16_t* w, float* logits, uint32_t rows,
                                    uint32_t n_embd, uint32_t ne, void* stream);
extern "C" int rad_xp_plan_launch(const float* logits, uint32_t rows, uint32_t ne, uint32_t k,
                                  void** const* map, const int32_t* place, const int32_t* cnt,
                                  rad::XpPools pools, uint64_t ring, uint64_t ring_stride, rad::XpRec* rec,
                                  int32_t* nrec, rad::XpBox* box, uint32_t seq, rad::XpStats* stats,
                                  int sig, const float* bias, void* stream);
extern "C" int rad_xp_logits_f32_launch(const uint16_t* h, const float* w, float* logits, uint32_t rows,
                                        uint32_t n_embd, uint32_t ne, void* stream);
extern "C" int rad_xp_step_launch(const rad::XpRec* rrec, const int32_t* rn, const rad::XpRec* prec,
                                  const int32_t* pn, const uint32_t* done, uint32_t seq, void* stream);

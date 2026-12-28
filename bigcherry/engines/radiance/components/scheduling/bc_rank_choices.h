#pragma once

#include "sched/advance.h"
#include <vector>

namespace rad {

// The scheduler commits rank zero's decisions. Publish them before any rank
// advances its private context, including the history pass that reads tok_buf.
class RankChoices {
    struct Frame {
        int32_t* ids = nullptr;
        int64_t capacity = 0;
        int pitch = 0;
        RadEvent ready = nullptr;
        std::vector<RadEvent> done;
        StepSlot* slots = nullptr;
        bool pending = false;
        ~Frame() {
            for (auto ev : done) if (ev) rad_event_destroy(ev);
            if (ready) rad_event_destroy(ready);
            if (slots) rad_dev_free(slots, RAD_MEM_HOST_PINNED);
            if (ids) rad_dev_free(ids, RAD_MEM_HOST_PINNED);
        }

        int inspect(int count, bool wrap) {
            if (!pending) return RAD_OK;
            for (auto ev : done) {
                const int q = rad_event_query(ev);
                if (q < 0) return q;
                if (!q) {
                    if (!wrap) return RAD_OK;
                    RAD_TRY(rad_event_sync(ev));
                }
            }
            if (slots) {
                for (size_t r = 1; r < done.size(); ++r) {
                    for (int j = 0; j < count; ++j) {
                        const auto& a = slots[j];
                        const auto& b = slots[r * count + j];
                        if (a.ctx != b.ctx || a.head != b.head || a.n_acc != b.n_acc ||
                            a.acc != b.acc || a.tok[0] != b.tok[0]) {
                            RAD_ERR("rank %zu disagrees with rank 0 after acceptance at slot %d "
                                    "(ctx %d/%d, accepted %d/%d, token %d/%d)", r, j,
                                    a.ctx, b.ctx, a.acc, b.acc, a.tok[0], b.tok[0]);
                            return RAD_E_STATE;
                        }
                    }
                }
            }
            pending = false;
            return RAD_OK;
        }
    };
    // Two steps can be in flight. Keep accept frames separate so a long
    // serial draft cannot consume the next step's readback slot.
    Frame accepts[3], drafts[2 * (RAD_SCHED_MAX_SPEC + 1)];
    size_t na = 0, nd = 0;
    Frame* frame = nullptr;

public:
    int before(AdvanceArgs& a, int sampled, size_t rank, size_t ranks, int count, RadStream s) {
        const bool accept = a.mode == ADV_ACCEPT;
        if (rank == 0) {
            frame = nullptr;
            if (accept) for (auto& f : accepts) RAD_TRY(f.inspect(count, false));
            if (accept && sampled > 0) frame = &accepts[na++ % 3];
            if (a.mode == ADV_BTAKE || a.mode == ADV_TAKE || a.mode == ADV_ROUND)
                frame = &drafts[nd++ % (2 * (RAD_SCHED_MAX_SPEC + 1))];
        }
        if (!frame) return RAD_OK;
        Frame& f = *frame;
        const int rows = accept ? sampled : a.n_seq;
        const int width = a.mode == ADV_BTAKE ? a.round : 1;
        const int pitch = accept ? 1 : a.src_pitch;
        if (rows <= 0) {
            frame = nullptr;
            return RAD_OK;
        }
        if (width <= 0 || pitch < width) return RAD_E_STATE;
        if (rank == 0) {
            RAD_TRY(f.inspect(count, true));
            f.pitch = pitch;
            if (!f.ready) {
                RAD_TRY(rad_event_create(&f.ready));
                f.done.resize(ranks);
                if (accept) {
                    f.slots = static_cast<StepSlot*>(rad_dev_alloc(
                        sizeof(StepSlot) * count * ranks, RAD_MEM_HOST_PINNED));
                    if (!f.slots) return RAD_E_NOMEM;
                }
            }
            const int64_t bytes = ((int64_t)(rows - 1) * pitch + width) * sizeof(int32_t);
            const int64_t need = a.par ? 2 * bytes : bytes;
            if (need > f.capacity) {
                if (f.ids) rad_dev_free(f.ids, RAD_MEM_HOST_PINNED);
                f.ids = static_cast<int32_t*>(rad_dev_alloc(need, RAD_MEM_HOST_PINNED));
                if (!f.ids) return RAD_E_NOMEM;
                f.capacity = need;
            }
            RAD_TRY(rad_memcpy_async(f.ids, a.src, bytes, s));
            if (a.par) RAD_TRY(rad_memcpy_async(f.ids + bytes / sizeof(int32_t), a.par, bytes, s));
            RAD_TRY(rad_event_record(f.ready, s));
        } else {
            RAD_TRY(rad_event_wait(s, f.ready));
            if (accept) {
                // ADV_HIST also consumes these picks after ADV_ACCEPT.
                RAD_TRY(rad_memcpy_async(const_cast<int32_t*>(a.src), f.ids,
                                         (int64_t)rows * sizeof(int32_t), s));
            } else {
                a.src = f.ids;
                a.src_pitch = f.pitch;
                if (a.par) a.par = f.ids + (int64_t)(rows - 1) * f.pitch + width;
            }
        }
        if (!f.done[rank]) RAD_TRY(rad_event_create(&f.done[rank]));
        return RAD_OK;
    }

    int after(const AdvanceArgs& a, size_t rank, int count, RadStream s) {
        if (!frame) return RAD_OK;
        if (frame->slots)
            RAD_TRY(rad_memcpy_async(frame->slots + rank * count, a.st,
                                     sizeof(StepSlot) * count, s));
        RAD_TRY(rad_event_record(frame->done[rank], s));
        if (rank + 1 == frame->done.size()) frame->pending = true;
        return RAD_OK;
    }
};
} // namespace rad

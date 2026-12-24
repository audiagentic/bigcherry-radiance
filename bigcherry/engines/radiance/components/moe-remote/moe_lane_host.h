#pragma once

// Host-side lane types and helpers: hip_ok, RadTensor builders, Buffer, StoredWeight, WeightPlan (pure move of moe_remote_gpu.h, RCS02).
#include "moe_lane_common.h"
#include "moe_row_params.h"

namespace r3_moe_gpu {

inline bool hip_ok(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::fprintf(stderr, "r3_moe_worker: %s: %s\n", what, hipGetErrorString(e));
    return false;
}

inline RadTensor tensor(void* data, uint32_t dtype, std::initializer_list<int64_t> dims) {
    RadTensor t{};
    t.data = data; t.dtype = dtype; t.rank = (uint32_t)dims.size();
    size_t i = 0;
    for (int64_t d : dims) t.shape[i++] = d;
    int64_t stride = 1;
    for (int j = (int)t.rank - 1; j >= 0; --j) {
        t.stride[j] = stride;
        stride *= t.shape[j];
    }
    return t;
}
inline RadTensor absent() { return RadTensor{}; }

struct Buffer {
    void* p = nullptr;
    size_t bytes = 0;
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (p) (void)hipFree(p); }
    bool clear() {
        if (p && !hip_ok(hipFree(p), "hipFree compare work buffer")) return false;
        p = nullptr; bytes = 0;
        return true;
    }
    bool ensure(size_t need) {
        if (need <= bytes) return true;
        if (p) { if (!hip_ok(hipFree(p), "hipFree grow buffer")) return false; p = nullptr; bytes = 0; }
        if (!need) need = 16;
        const hipError_t rc = hipMalloc(&p, need);
        if (rc != hipSuccess) {
            std::fprintf(stderr, "r3_moe_worker: hipMalloc work buffer: %s (requested %zu bytes)\n",
                         hipGetErrorString(rc), need);
            return false;
        }
        bytes = need;
        return true;
    }
};

struct HostBounce {
    void* p = nullptr;
    size_t bytes = 0;
    ~HostBounce() { if (p) (void)hipHostFree(p); }
    bool ensure(size_t need) {
        if (need <= bytes) return true;
        if (p) { (void)hipHostFree(p); p = nullptr; bytes = 0; }
        if (!hip_ok(hipHostMalloc(&p, need, hipHostMallocPortable), "hipHostMalloc load bounce")) return false;
        bytes = need;
        return true;
    }
};

struct StoredWeight {
    void* code = nullptr;
    void* scale = nullptr;
    uint32_t code_dtype = 0;
    uint32_t scale_dtype = 0;
    int64_t code_bytes = 0;
    int64_t scale_bytes = 0;
};

struct Expert {   /* one full-width stored form (RAD49) */
    StoredWeight gu;
    StoredWeight dn;
    bool live = false;
};

struct LayerTables {   /* [expert-slot parity] */
    void* gu_code[2]{};
    void* gu_scale[2]{};
    void* dn_code[2]{};
    void* dn_scale[2]{};
    uint32_t gu_code_dtype = 0, gu_scale_dtype = 0;
    uint32_t dn_code_dtype = 0, dn_scale_dtype = 0;
};

struct LaneWork {
    hipStream_t stream = nullptr;
    hipEvent_t sample_start = nullptr;
    hipEvent_t sample_stop = nullptr;
    hipEvent_t done_event = nullptr;   /* ends a large request: query_lane reads it */
    /* Sampled requests: experts by routed rows - 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65+ (RAD06 tile sizing). */
    uint64_t run_hist[8] = {};
    uint32_t sample_sequence = 0;
    bool sample_pending = false;
    uint32_t cap_rows = 0;
    Buffer d_counts;    // per-expert row counts of a sampled request, copied from the native pass's routing counts
    Buffer d_rowmask;   // one byte a row: the rows this request's routes name (sparse activation copy, RAD23)
    Buffer d_act, d_aq, d_as, d_stats, scratch;   // d_act/d_aq/d_as: the compare path's staged activation
    Buffer d_chunk_cnt;       /* uint32[kCombineChunks]: the large-lane reduce's per-chunk row counts (RAD42) */
    Buffer d_publish_limit;   /* uint32: newest sequence lane_publish_done may publish (RAD20 park); UINT32_MAX otherwise */

    // Compare/sweep has no pre-queued serving requests. Once its lane streams
    // drain, discard every per-lane device allocation before the next capture.
    bool release_allocations() {
        Buffer* buffers[] = {&d_counts, &d_rowmask, &d_act, &d_aq, &d_as, &d_stats, &scratch,
            &d_chunk_cnt, &d_publish_limit};
        bool ok = true;
        for (Buffer* b : buffers) if (!b->clear()) ok = false;
        cap_rows = 0;
        sample_pending = false;
        return ok;
    }
};

struct WeightPlan {
    std::vector<int> native_sel;
    std::vector<RadTensor> native_planes;
    std::vector<int> native_scale_sel;           // IQR: the scale operand's planes (native_sel/native_planes hold the weight operand's)
    std::vector<RadTensor> native_scale_planes;
    RadLayout code{};
    RadLayout scale{};
    std::vector<RadParam> params;
    std::array<int, 2> code_sel{};
    std::array<int, 2> scale_sel{};
    std::array<RadTensor, 2> code_planes{};
    std::array<RadTensor, 2> scale_planes{};
};


}  // namespace r3_moe_gpu

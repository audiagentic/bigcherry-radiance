#pragma once

// Lane front end: activation prep, the native routing sort and the native dynamic front.
#include "moe_lane_common.h"
#if R3MOE_NATIVE_PREQUEUE
#include "lane_publish_contract.h"
#include "lane_reload.h"
#endif

namespace r3_moe_gpu {

/* Copy the request's activations from the engine's mapped host memory, 16 bytes a thread (a byte-a-thread copy of 5 MB took
 * ~0.35-0.8 ms over PCIe). Rows past q->rows or an invalid request zero-fill as before;
 * the host checks the sources are 16-byte aligned. */
__global__ void lane_prepare_activation_v(
    r3::moe_shm::Request* q, const uint4* src_q, const uint4* src_s,
    uint4* dst_q, uint4* dst_s,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers,
    uint64_t* stats, LaneShape shape) {
    using namespace r3::moe_shm;
    const bool valid = lane_request_valid(q, rank, sequence, max_rows, layers, shape);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        q->status = valid ? 0 : -EINVAL;
        q->trace[3] = wall_clock64();   /* R3_MOE_WORKER_TRACE: this device's clock */
        if (valid) {
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 0, 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 1,
                      (unsigned long long)q->rows);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 2,
                      (unsigned long long)q->route_count);
        }
    }
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t q_per_row = shape.hidden / 16;                              // 16-byte pieces of a row of codes
    const uint32_t s_per_row = (shape.hidden / shape.act_group) * 4 / 16;    // and of a row of scales (set_shape checks whole pieces)
    if (i < (uint64_t)max_rows * q_per_row) {
        const uint32_t row = (uint32_t)(i / q_per_row);
        dst_q[i] = valid && row < q->rows ? src_q[i] : make_uint4(0, 0, 0, 0);
    }
    if (i < (uint64_t)max_rows * s_per_row) {
        const uint32_t row = (uint32_t)(i / s_per_row);
        dst_s[i] = valid && row < q->rows ? src_s[i] : make_uint4(0, 0, 0, 0);
    }
}

#if R3MOE_NATIVE_PREQUEUE

/* The routing sort the block's moe_scatter does, for a caller that wrote the block's ids itself (MoeQ::step with ext_scatter): a stable
 * counting sort of the T = rows * top_k slots by expert, ids outside [0, experts) dropped. Writes sorted (-1 past the live count),
 * offsets (experts + 1) and counts, and needs one workgroup of 256 threads, T <= kNativeSortSlots and experts <= kNativeSortExperts.
 * The caller has written ids and passes a barrier first. */
constexpr uint32_t kNativeSortSlots = 256, kNativeSortExperts = 512;
__device__ __forceinline__ void native_sort_routes(const int32_t* ids, int32_t* sorted, int32_t* offsets, int32_t* counts,
                                                   uint32_t slots, uint32_t experts) {
    __shared__ int32_t sl_e[kNativeSortSlots], sl_rank[kNativeSortSlots], sl_cnt[kNativeSortExperts], sl_scan[256];
    const uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < experts; e += blockDim.x) sl_cnt[e] = 0;
    for (uint32_t i = tid; i < slots; i += blockDim.x) {
        const int32_t e = ids[i];
        sl_e[i] = (e >= 0 && uint32_t(e) < experts) ? e : -1;
    }
    __syncthreads();
    for (uint32_t i = tid; i < slots; i += blockDim.x) {
        const int32_t e = sl_e[i];
        if (e < 0) continue;
        int32_t r = 0;
        for (uint32_t j = 0; j < i; ++j) r += sl_e[j] == e;
        sl_rank[i] = r;
        atomicAdd(&sl_cnt[e], 1);
    }
    __syncthreads();
    /* Exclusive prefix over the experts: each thread sums its two (experts <= 512), then an inclusive scan of the 256 pair sums. */
    const int32_t c0 = 2 * tid < experts ? sl_cnt[2 * tid] : 0, c1 = 2 * tid + 1 < experts ? sl_cnt[2 * tid + 1] : 0;
    sl_scan[tid] = c0 + c1;
    for (uint32_t d = 1; d < 256; d <<= 1) {
        __syncthreads();
        const int32_t v = tid >= d ? sl_scan[tid - d] : 0;
        __syncthreads();
        sl_scan[tid] += v;
    }
    __syncthreads();
    const int32_t o0 = sl_scan[tid] - c0 - c1, o1 = o0 + c0;
    if (2 * tid < experts) { offsets[2 * tid] = o0; counts[2 * tid] = c0; sl_cnt[2 * tid] = o0; }
    if (2 * tid + 1 < experts) { offsets[2 * tid + 1] = o1; counts[2 * tid + 1] = c1; sl_cnt[2 * tid + 1] = o1; }
    const uint32_t live = uint32_t(sl_scan[255]);
    if (tid == 0) offsets[experts] = int32_t(live);
    __syncthreads();
    for (uint32_t i = tid; i < slots; i += blockDim.x) {
        const int32_t e = sl_e[i];
        if (e >= 0) sorted[sl_cnt[e] + sl_rank[i]] = int32_t(i);
        if (i >= live) sorted[i] = -1;
    }
}

__global__ void native_sort_kernel(const int32_t* ids, int32_t* sorted, int32_t* offsets, int32_t* counts, uint32_t slots, uint32_t experts) {
    native_sort_routes(ids, sorted, offsets, counts, slots, experts);
}

// Stage a queued native IQ8R small-lane request and its selected layer table.
// Route, layer and generation are read after publication on the device.
__global__ void native_dynamic_front(
    r3::moe_shm::Request* q, const uint32_t* published,
    const r3::moe_shm::Route* routes, const uint4* src_q, const uint4* src_s,
    uint4* dst_q, uint4* dst_s, int32_t* ids, float* weights,
    void*** dst, void* const* src, const uint8_t* live,
    uint32_t entries, uint32_t layers, uint32_t slot, uint32_t lane,
    uint32_t seq, uint32_t rows, uint32_t bank, uint64_t epoch,
    uint64_t route_off, uint64_t activation_off, LaneShape shape,
    uint32_t* state, const uint32_t* publish_limit, const uint32_t* burst, uint32_t* fault, uint64_t* stats,
    int32_t* sorted, int32_t* offsets, int32_t* counts, uint32_t sort_experts, uint32_t generation, uint64_t* started) {
    using namespace r3::moe_shm;
    __shared__ uint32_t valid, selected, actual, released;
    if (threadIdx.x == 0) {
        /* RSC57: started[0] is stamped when a front begins, started[1] when it is released to work (lane_reload.h). */
        lane_store64_sys_rel(started, r3::lane_reload::stamp(generation, seq));
        while (lane_load_sys_acq(published) < seq && !lane_load_sys_acq(fault) &&
               !(lane_load_sys_acq(burst)&kBurstStop) &&
               r3::lane_publish::permitted(seq, lane_load_sys_acq(publish_limit)))
            __builtin_amdgcn_s_sleep(1);
        if (lane_load_sys_acq(published)<seq && !(lane_load_sys_acq(burst)&kBurstStop) &&
            r3::lane_publish::permitted(seq, lane_load_sys_acq(publish_limit)))
            lane_store_sys_rel(fault,1u);
        released = lane_load_sys_acq(published) >= seq && !lane_load_sys_acq(fault) &&
                   !(lane_load_sys_acq(burst)&kBurstStop) &&
                   r3::lane_publish::permitted(seq,lane_load_sys_acq(publish_limit));
        /* The request's start (R3_MOE_WORKER_TRACE), before the table update and the input staging, where the unqueued
         * path stamps it too, so helper_gpu_us covers the same work either way. */
        if (released) {
            lane_store64_sys_rel(started + 1, r3::lane_reload::stamp(generation, seq));
            q->trace[3] = wall_clock64();
        }
        valid = released && lane_request_valid(q, slot, seq, rows, layers, shape) &&
            q->lane == lane && q->generation_slot == bank &&
            q->placement_epoch == epoch && q->route_offset == route_off &&
            q->activation_offset == activation_off;
        selected = valid ? q->layer : 0;
        actual = valid ? q->rows : 0;
    }
    for (uint32_t i=threadIdx.x;i<rows*shape.top_k;i+=blockDim.x) {
        ids[i]=-1; weights[i]=0;
    }
    __syncthreads();
    /* The routes sit in the engine's mapped host memory: each read crosses the link (~1 us). One thread a route reads them all in
     * flight together (a serial walk cost ~0.7 us a route, ~6 us a row of 8); a duplicate (token, slot) is the one winner of the
     * compare-and-swap on its id cell, and any bad route flags the whole request invalid. */
    __shared__ uint32_t route_bad;
    if (threadIdx.x==0) route_bad=0;
    __syncthreads();
    if (valid) {
        const uint32_t nroutes=q->route_count;
        for (uint32_t i=threadIdx.x;i<nroutes;i+=blockDim.x) {
            const Route r=routes[i];
            if (uint32_t(r.token)>=actual || r.slot>=shape.top_k ||
                uint32_t(r.expert)>=shape.experts ||
                !live[selected*shape.experts+r.expert]) {atomicOr(&route_bad,1u);continue;}
            const uint32_t at=uint32_t(r.token)*shape.top_k+r.slot;
            if (atomicCAS(&ids[at],-1,int32_t(r.expert))!=-1) {atomicOr(&route_bad,1u);continue;}
            weights[at]=r.weight;
        }
    }
    __syncthreads();
    if (threadIdx.x==0 && valid) {
        if (route_bad) valid=0;
        if(released) q->status=valid?0:-EINVAL;
    }
    __syncthreads();
    if (!valid) {
        if(threadIdx.x==0 && released) q->status=-EINVAL;
        for(uint32_t i=threadIdx.x;i<rows*shape.top_k;i+=blockDim.x){ids[i]=-1;weights[i]=0;}
    }
    for (uint32_t i=threadIdx.x;i<entries;i+=blockDim.x)
        *dst[i]=src[selected*entries+i];
    /* The activation rows are read from mapped host memory: eight loads a thread in flight at once, then the stores, so a request
     * of eight rows pays about one link round trip, not eight in a row. */
    {
        const uint32_t nq=rows*(shape.hidden/16), live_q=valid?actual*(shape.hidden/16):0, st=blockDim.x;
        for (uint32_t base=threadIdx.x; base<nq; base+=8u*st) {
            uint4 v[8];
#pragma unroll
            for (uint32_t j=0;j<8;++j) {
                const uint32_t i=base+j*st;
                v[j]=i<live_q?src_q[i]:make_uint4(0,0,0,0);
            }
#pragma unroll
            for (uint32_t j=0;j<8;++j) {
                const uint32_t i=base+j*st;
                if (i<nq) dst_q[i]=v[j];
            }
        }
    }
    /* One f32 scale a group: a row's groups need not be a multiple of four, so the last words go one at a time. */
    const uint32_t scales=rows*(shape.hidden/shape.act_group), filled=valid?actual*(shape.hidden/shape.act_group):0;
    for(uint32_t i=threadIdx.x;i<scales/4;i+=blockDim.x) {
        uint4 v=4*i<filled?src_s[i]:make_uint4(0,0,0,0);
        if(4*i+1>=filled)v.y=0;
        if(4*i+2>=filled)v.z=0;
        if(4*i+3>=filled)v.w=0;
        dst_s[i]=v;
    }
    for(uint32_t i=(scales&~3u)+threadIdx.x;i<scales;i+=blockDim.x)
        reinterpret_cast<uint32_t*>(dst_s)[i]=i<filled?reinterpret_cast<const uint32_t*>(src_s)[i]:0u;
    /* The state word carries the request's row count for the finish kernel (bits 2 and up), so the finish reads no mapped memory for it; the
     * stage-split stamps the native lane once wrote (two more mapped stores a request) are gone with it. */
    if(threadIdx.x==0) {
        *state=(valid?1u:released?2u:0u)|(valid?actual<<2:0u);
        if(valid){stats[0]++;stats[1]+=actual;stats[2]+=q->route_count;}
    }
    /* sort_experts: the block reads sorted, offsets and counts from here (MoeQ::step with ext_scatter), not from its own scatter. */
    if (sort_experts) {
        __syncthreads();
        native_sort_routes(ids, sorted, offsets, counts, rows * shape.top_k, sort_experts);
    }
}

#endif

/* Sparse activation copy (RAD23). A helper behind a narrow link (a card on PCIe 3.0 x4 reads the engine's mapped memory at ~3.5 GB/s) that
 * owns few routes needs few of the request's rows, yet the copy above moves them all: 2048 rows of hidden 2560 are ~5.5 MB, ~1.5 ms.
 * lane_mark_rows flags the rows the routes name (the mask is zeroed first); lane_prepare_activation_sparse then copies only flagged rows.
 * A row no route names is never read by the GEMMs, so it is left as it was (an invalid request still zero-fills). */
__global__ void lane_mark_rows(
    const r3::moe_shm::Route* route, const r3::moe_shm::Request* q, uint8_t* mask,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers, LaneShape shape) {
    using namespace r3::moe_shm;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (!lane_request_valid(q, rank, sequence, max_rows, layers, shape) || i >= q->route_count) return;
    const uint32_t t = route[i].token;
    if (t < q->rows) mask[t] = 1;
}

__global__ void lane_prepare_activation_sparse(
    r3::moe_shm::Request* q, const uint8_t* mask, const uint4* src_q, const uint4* src_s,
    uint4* dst_q, uint4* dst_s,
    uint32_t rank, uint32_t sequence, uint32_t max_rows, uint32_t layers,
    uint64_t* stats, LaneShape shape) {
    using namespace r3::moe_shm;
    const bool valid = lane_request_valid(q, rank, sequence, max_rows, layers, shape);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        q->status = valid ? 0 : -EINVAL;
        q->trace[3] = wall_clock64();
        if (valid) {
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 0, 1ull);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 1, (unsigned long long)q->rows);
            atomicAdd(reinterpret_cast<unsigned long long*>(stats) + 2, (unsigned long long)q->route_count);
        }
    }
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t q_per_row = shape.hidden / 16;
    const uint32_t s_per_row = (shape.hidden / shape.act_group) * 4 / 16;
    if (i < (uint64_t)max_rows * q_per_row) {
        const uint32_t row = (uint32_t)(i / q_per_row);
        if (!valid) dst_q[i] = make_uint4(0, 0, 0, 0);
        else if (row < q->rows && mask[row]) dst_q[i] = src_q[i];
    }
    if (i < (uint64_t)max_rows * s_per_row) {
        const uint32_t row = (uint32_t)(i / s_per_row);
        if (!valid) dst_s[i] = make_uint4(0, 0, 0, 0);
        else if (row < q->rows && mask[row]) dst_s[i] = src_s[i];
    }
}

/* The most routes one block scans in the fused native front (moe_remote_gpu.h sizes its route cap from it). */
constexpr uint32_t kFuseMaxRoutes = 256;

}  // namespace r3_moe_gpu

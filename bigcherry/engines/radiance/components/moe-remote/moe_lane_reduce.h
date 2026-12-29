#pragma once

// Lane chunk, native result copy and publish kernels.
#include "moe_lane_common.h"
#include "lane_publish_contract.h"

namespace r3_moe_gpu {

/* R3_MOE_WORKER_COMBINE, chunked (RAD42): where a large-lane reduce publishes its chunks. cnt: kCombineChunks counters in
 * this card's memory, zeroed before the kernel; seq_out: this helper's Header::chunks.seq[k] row (mapped host memory), or
 * null when the step is not chunked; seq: this request's sequence. */
struct LaneChunks {
    uint32_t* cnt;
    uint32_t* seq_out;
    uint32_t seq;
};

/* Every token block of the reduce, written row or not, counts itself into its chunk; the block that completes a chunk
 * publishes the request sequence for it with a system-scope release. Each thread has drained its own mapped-host stores
 * (s_waitcnt) before the barrier, so the chunk's rows are in host memory before its word is. */
__device__ inline void lane_chunk_publish(const LaneChunks& c, uint32_t token, uint32_t rows) {
    using namespace r3::moe_shm;
    if (!c.seq_out) return;
    __syncthreads();
    if (threadIdx.x != 0) return;
    __threadfence_system();
    const uint32_t chunk = token / kCombineChunkRows;
    const uint32_t in_chunk = min(rows - chunk * kCombineChunkRows, kCombineChunkRows);
    const uint32_t prev = __hip_atomic_fetch_add(&c.cnt[chunk], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (prev + 1u == in_chunk) {
        __threadfence_system();
        __hip_atomic_store(&c.seq_out[chunk], c.seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

/* Every mapped result writer has drained before this kernel can run. Publish completion with a
 * system-scope release; the engine-side join waits with a system-scope acquire. A pre-queued wait released at burst end
 * (RAD20) is above the lane's publish limit (device memory, set by the helper while it parks): it publishes nothing. */
/* R3_MOE_WORKER_TRACE (RAD40): one stage stamp of this request, on the helper's clock. */
__global__ void lane_stage_stamp(r3::moe_shm::Request* q, uint32_t i) {
    if (blockIdx.x || threadIdx.x) return;
    q->stage_trace[i] = wall_clock64();
}

/* A native large lane's result, one block a token: the rows its routes name (lane_mark_rows; the engine's merge reads no
 * other) from the program's output to mapped host memory, each counted into its combine chunk as the lane reduce does.
 * words: 16-byte words a row. */
__global__ void lane_native_rows(const uint4* src, const uint8_t* mask, uint4* dst, uint32_t rows, uint32_t words,
                                 LaneChunks chunks) {
    const uint32_t token = blockIdx.x;
    if (token >= rows) return;
    if (mask[token]) {
        for (uint32_t c = threadIdx.x; c < words; c += blockDim.x)
            dst[(uint64_t)token * words + c] = src[(uint64_t)token * words + c];
#if defined(__GFX12__)
        asm volatile("s_wait_storecnt 0x0" ::: "memory");
#else
        asm volatile("s_waitcnt_vscnt null, 0x0" ::: "memory");
#endif
    }
    lane_chunk_publish(chunks, token, rows);
}

#if R3MOE_NATIVE_PREQUEUE
// Canceled slots cannot write the result or publish completion.
__global__ void native_dynamic_finish(r3::moe_shm::Request* q, uint32_t* done,
    const uint32_t* state,const uint4* src,uint4* dst,uint32_t seq,uint32_t hidden) {
    const uint32_t st=*state, code=st&3u;
    if(code==0)return;
    if(code==1) {
        const uint32_t n=(st>>2)*(hidden/8);
        for(uint32_t i=threadIdx.x;i<n;i+=blockDim.x)dst[i]=src[i];
        __threadfence_system();
    }
    __syncthreads();
    if(threadIdx.x==0){q->trace[4]=wall_clock64();lane_store_sys_rel(done,seq);}
}
#endif

__global__ void lane_publish_done(r3::moe_shm::Request* q, uint32_t* done_sequence, uint32_t sequence,
                                  const uint32_t* publish_limit) {
    if (blockIdx.x || threadIdx.x || !r3::lane_publish::permitted(sequence, __atomic_load_n(publish_limit, __ATOMIC_RELAXED))) return;
    q->trace[4] = wall_clock64();   /* R3_MOE_WORKER_TRACE: this device's clock */
    /* No Request completion words: the GPU engine proves completion by the lane's done_sequence alone, and each mapped
     * store here would sit between the helper's work and the release the engine waits on. The lane's epoch/slot are for
     * the quiescence check (r3_moe_wait_drained), not for the per-layer wait. */
    /* Main's completion: one release of done_sequence and nothing else over the link. The lane's done epoch/slot are
     * written by the helper CPU when it acknowledges a drain (worker_lanes.h), not here on every request: hardware
     * bisect showed these two per-request stores cost most of slice C's decode overhead. */
    lane_store_sys_rel(done_sequence, sequence);
}

}  // namespace r3_moe_gpu

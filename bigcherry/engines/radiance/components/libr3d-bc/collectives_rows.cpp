// libr4d's host-mailbox collective rows (RCS29 collectives). They keep libr4d's NAMES (no _bc suffix) and every all_reduce band cut libr4d's rows make: ranks of different
// cards (--rank-devices: two gfx1100 ranks here, a gfx1201 rank on libr4d) must issue the same collective kernels, by name, over the same bands, and they meet at one
// rendezvous by arrival order. ar_twoshot_8rank_exact_host is registered for its cut (numel >= 8193) as much as for itself: without it the gfx1100 ranks make one
// all-reduce instance fewer than the gfx1201 rank and engine start times out (S13). test_collective_rows_in_libr3d_bc.py pins the whole contract.
// The ten rows no peer access is needed for, which every served multi-card layout on this host selects (there
// is no peer-to-peer link): the two-rank ar_gather_2rank_host, ar_oneshot_2rank_exact_host, ar_oneshot_2rank_wht6_host, ar_oneshot_2rank_wht6_lane_host, ar_rmsnorm_had_quant_iq8r_host,
// ar_hc_write_host and ar_gather_hc_write_host, and the three-rank ar_gather_3rank_host, ar_oneshot_3rank_exact_host and ar_twoshot_3rank_exact_host (the 27B tp3 layouts). libr4d derives each from its peer-to-peer row at load (r4d_rows.cpp host_twins: the same operation, kernel, launch, priority and
// tunables, device.p2p == 1 turned into == 0, `_host` appended to the name, the init replaced by the one that keeps every rank's exchange buffers in pinned host memory, and
// "over P2P IPC scratch" / "peer-accessible" reworded); this table spells the derived rows out, field for field. The launchers, the host inits (r4d_rad_ar_*host_init), fini and
// the fusion hook of ar_gather_hc_write_host (r4d_fuse_ar_gather_hc_write, fuse.cpp) are libr4d's: the units r4d_ar_entry, r4d_ar_gather_2rank,
// r4d_ar_oneshot_2rank_exact, r4d_ar_oneshot_2rank_wht6 and r4d_ar_ln_had_quant_i8 are built in this plugin (units/ar_*.hip) through the shim headers with the one
// store-counter rewrite of rewrites.txt (libr3's rule: the gfx12 s_wait_storecnt becomes s_waitcnt_vscnt) and BC_LIBR3_NATIVE, as libr3 builds them. The launch axes
// are libr4d's tAr / tArLane (ar_tunables.h), read through r4d_cfg_ar (r4d_cfg.cpp). Concurrent 0 (collectives are stateful) and chain 2 for ar_hc_write_host, ar_gather_hc_write_host and ar_oneshot_3rank_exact_host
// (libr4d's kChainedHostTwins) are libr4d's answers. The peer-to-peer rows, the 4-rank rows and the other 8-rank rows are not registered here.
// tools/tests/release/test_collective_rows_in_libr3d_bc.py compares this table with libr4d's derived twins after macro expansion, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"
#include "ar_tunables.h"

namespace {

const RadConstraint k_ar_gather_2rank_host[] = {
    RAD_CEQ("world_size", 2), RAD_CIN("dtype", "bf16 fp16 f16 fp32 f32 i8 u8 fp8_e4m3"), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_oneshot_2rank_exact_host[] = {
    RAD_CEQ("world_size", 2), RAD_CEQ("exact", 1), RAD_CIN("dtype", "bf16 fp16 f16 fp32 f32"), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_oneshot_2rank_wht6_host[] = {
    RAD_CEQ("world_size", 2), RAD_CEQ("exact", 0), RAD_CIN("dtype", "bf16 fp16"), RAD_CDIV("numel", 64), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_oneshot_2rank_wht6_lane_host[] = {
    RAD_CEQ("world_size", 2), RAD_CEQ("exact", 0), RAD_CIN("dtype", "bf16 fp16"), RAD_CDIV("numel", 64), RAD_CEQ("overlap", 1), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_rmsnorm_had_quant_iq8r_host[] = {
    RAD_CDIV("n", R4D_I8_GROUP_WIDE), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "bf16"), RAD_CEQ("world_size", 2), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_hc_write_host[] = {
    RAD_CGE("M", 1), RAD_CDIV("n", 8), RAD_CGE("hc", 2), RAD_CLE("hc", 8), RAD_CIN("dtype", "bf16"), RAD_CEQ("world_size", 2), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_gather_hc_write_host[] = {
    RAD_CGE("M", 1), RAD_CDIV("n", 8), RAD_CGE("hc", 2), RAD_CLE("hc", 8), RAD_CIN("dtype", "bf16"), RAD_CEQ("world_size", 2), RAD_CGE("top_k", 1), RAD_CLE("top_k", 64), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_gather_3rank_host[] = {
    RAD_CEQ("world_size", 3), RAD_CIN("dtype", "bf16 fp16 f16 fp32 f32 i8 u8 fp8_e4m3"), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_oneshot_3rank_exact_host[] = {
    RAD_CEQ("world_size", 3), RAD_CEQ("exact", 1), RAD_CIN("dtype", "bf16 fp16 f16 fp32 f32"), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_twoshot_3rank_exact_host[] = {
    RAD_CEQ("world_size", 3), RAD_CEQ("exact", 1), RAD_CIN("dtype", "bf16 fp16 f16 fp32 f32"), RAD_CGE("numel", 524288 + 1), RAD_CLE("numel", 268435456), RAD_CEQ("device.p2p", 0),
};

const RadConstraint k_ar_twoshot_8rank_exact_host[] = {
    RAD_CEQ("world_size", 8), RAD_CEQ("exact", 1), RAD_CIN("dtype", "bf16 fp16 f16 fp32 f32"), RAD_CDIV("numel", 64), RAD_CGE("numel", 8192 + 1), RAD_CLE("numel", 268435456), RAD_CEQ("device.p2p", 0),
};

const RadKernelInfo kRows[] = {
    {"ar_gather_2rank_host", "all_gather", "ar",
     "all-gather, one-shot push through a pinned host-memory mailbox, per-block flag handshake",
     "exactly 2 ranks, no peer access needed; y is [2 * numel] with rank r's input at r * numel; scratch sized by the full message; cudagraph-safe",
     "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the vocab-parallel sampler gathers survive intact",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT, k_ar_gather_2rank_host, (int)(sizeof(k_ar_gather_2rank_host) / sizeof(k_ar_gather_2rank_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_win_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_gather_2rank, nullptr, nullptr, nullptr, r4d_shape_all_gather, nullptr, nullptr, 0},
    {"ar_oneshot_2rank_exact_host", "all_reduce", "ar",
     "all-reduce (sum), one-shot push through a pinned host-memory mailbox",
     "exactly 2 ranks, no peer access needed; scratch sized by the full message; cudagraph-safe",
     "bf16 / fp16 / fp32 payload, fp32 accumulate, bit-identical across ranks",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT, k_ar_oneshot_2rank_exact_host, (int)(sizeof(k_ar_oneshot_2rank_exact_host) / sizeof(k_ar_oneshot_2rank_exact_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_win_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_oneshot_2rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce, nullptr, nullptr, 0},
    {"ar_oneshot_2rank_wht6_host", "all_reduce", "ar",
     "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy, exchanged through a pinned host-memory mailbox",
     "exactly 2 ranks, no peer access needed; groups of 64 elements; cudagraph-safe",
     "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT, k_ar_oneshot_2rank_wht6_host, (int)(sizeof(k_ar_oneshot_2rank_wht6_host) / sizeof(k_ar_oneshot_2rank_wht6_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_win_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, r4d_shape_all_reduce, nullptr, nullptr, 0},
    {"ar_oneshot_2rank_wht6_lane_host", "all_reduce", "ar",
     "all-reduce (sum) with a Walsh-Hadamard-rotated 6-bit wire payload -- lossy; narrow launch beside compute, exchanged through a pinned host-memory mailbox",
     "exactly 2 ranks, no peer access needed, overlap 1; groups of 64 elements; cudagraph-safe",
     "bf16 / fp16 payload, 6 bits + bf16 scale per group on the wire, fp32 accumulate",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT + 1, k_ar_oneshot_2rank_wht6_lane_host, (int)(sizeof(k_ar_oneshot_2rank_wht6_lane_host) / sizeof(k_ar_oneshot_2rank_wht6_lane_host[0])), tArLane, (int)(sizeof(tArLane) / sizeof((tArLane)[0])), nullptr, r4d_rad_ar_win_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_oneshot_2rank_wht6, nullptr, nullptr, nullptr, r4d_shape_all_reduce, nullptr, nullptr, 0},
    {"ar_rmsnorm_had_quant_iq8r_host", "ar_rmsnorm_had_quant_i8g", "quant",
     "ar_rmsnorm_had_quant_i8g at IQ8R's group: each 128-wide half of a 256-column group rotated on its own, one int8 scale for the pair, exchanged through a pinned host-memory mailbox",
     "exactly 2 ranks; n a multiple of 256 and group 256; otherwise as ar_rmsnorm_had_quant_i8g",
     "bf16 in, int8 out with an f32 scale per (row, 256 columns) and an optional bf16 out of the UNROTATED norm output; x and the residual are ar_rmsnorm_quant_fp8's bytes, and the codes rmsnorm_had_quant_iq8r's over the same norm output",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_ar_rmsnorm_had_quant_iq8r_host, (int)(sizeof(k_ar_rmsnorm_had_quant_iq8r_host) / sizeof(k_ar_rmsnorm_had_quant_iq8r_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_ln_win_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, nullptr, r4d_shape_ar_rmsnorm_had_quant_i8g, nullptr, nullptr, 0},
    {"ar_hc_write_host", "ar_hc_write", "norm",
     "the two-rank all-reduce and the gated residual's write that always follows it, in one kernel: h[s] += inj[s] * y over the reduced y, exchanged through a pinned host-memory mailbox",
     "exactly 2 ranks; n a multiple of 8 and y unpitched, because y is the message and a block pushes it as 16B words; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64",
     "bf16 throughout; the sum rounded to bf16 exactly as the standalone all-reduce of the SAME wire stores it and the write in hc_write's arithmetic over that bf16 value -- byte-identical to the pair it replaces",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_ar_hc_write_host, (int)(sizeof(k_ar_hc_write_host) / sizeof(k_ar_hc_write_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_ln_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_hc_write, nullptr, nullptr, nullptr, r4d_shape_ar_hc_write, nullptr, nullptr, 0},
    {"ar_gather_hc_write_host", "ar_gather_hc_write", "norm",
     "moe_gather folded in front of ar_hc_write: each block sums its words' tokens back from the routed experts' rows, keeps the result as its message, and then reduces and writes exactly as ar_hc_write does, exchanged through a pinned host-memory mailbox",
     "exactly 2 ranks; n a multiple of 8, y unpitched and y_expert's pitch a multiple of 8, because both move as 16B words; top_k <= 64; the stream pitch a multiple of 8; hc 2..8; either wire, chosen by `wire` -- the rotated 6-bit payload additionally needs M*n to be a multiple of 64 and builds its slot table in LDS, widening the grid until a block's table fits",
     "bf16 throughout; the gather's sums and narrows are moe_gather's (round-to-nearest-even, the shared arm's product rounded before the add), the reduction and the write ar_hc_write's on the same wire -- byte-identical to the three kernels it replaces",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_ar_gather_hc_write_host, (int)(sizeof(k_ar_gather_hc_write_host) / sizeof(k_ar_gather_hc_write_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_ln_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_gather_hc_write, r4d_rad_ar_gather_hc_write_scratch, nullptr, nullptr, r4d_shape_ar_gather_hc_write, nullptr, r4d_fuse_ar_gather_hc_write, 0},
    {"ar_gather_3rank_host", "all_gather", "ar",
     "all-gather, one-shot push through a pinned host-memory mailbox, the wide family's per-block handshake",
     "exactly 3 ranks, no peer access needed; y is [3 * numel] with rank r's input at r * numel, or row-interleaved [rows][3][row] when `row` is given; shares the wide family's flag/seq/scratch set; cudagraph-safe",
     "any payload -- the bytes are moved, never summed, so the (u32 id, f32 logit) pairs the vocab-parallel sampler gathers survive intact",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT, k_ar_gather_3rank_host, (int)(sizeof(k_ar_gather_3rank_host) / sizeof(k_ar_gather_3rank_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_gather_3rank, nullptr, nullptr, nullptr, r4d_shape_all_gather, nullptr, nullptr, 0},
    {"ar_oneshot_3rank_exact_host", "all_reduce", "ar",
     "all-reduce (sum), one-shot push through a pinned host-memory mailbox, per-block handshake",
     "exactly 3 ranks, no peer access needed; one scratch slot per (parity, source rank); in place; above 524288 elements ar_twoshot_3rank_exact outranks it; cudagraph-safe",
     "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_ONESHOT, k_ar_oneshot_3rank_exact_host, (int)(sizeof(k_ar_oneshot_3rank_exact_host) / sizeof(k_ar_oneshot_3rank_exact_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_win_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_oneshot_3rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce, nullptr, nullptr, 0},
    {"ar_twoshot_3rank_exact_host", "all_reduce", "ar",
     "all-reduce (sum), reduce-scatter + all-gather through a pinned host-memory mailbox, per-block pipelined handshake",
     "exactly 3 ranks, no peer access needed; messages above 524288 elements, two hops; shards as even as the word count allows (the first words % 3 take one more); shares the wide family's flag/seq/scratch set; in place; cudagraph-safe",
     "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks and to ar_oneshot_3rank_exact",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_TWOSHOT, k_ar_twoshot_3rank_exact_host, (int)(sizeof(k_ar_twoshot_3rank_exact_host) / sizeof(k_ar_twoshot_3rank_exact_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_twoshot_3rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce, nullptr, nullptr, 0},
    {"ar_twoshot_8rank_exact_host", "all_reduce", "ar",
     "all-reduce (sum), reduce-scatter + all-gather through a pinned host-memory mailbox, per-block pipelined handshake",
     "exactly 8 ranks, no peer access needed; messages above 8192 elements, two hops; shares the wide family's flag/seq/scratch set; message must shard evenly over the ranks; in place; cudagraph-safe",
     "bf16 / fp16 / fp32 payload, fp32 accumulate in ascending rank order, bit-identical across ranks",
     RAD_DOMAIN_DEVICE, R4D_PRIO_AR_TWOSHOT, k_ar_twoshot_8rank_exact_host, (int)(sizeof(k_ar_twoshot_8rank_exact_host) / sizeof(k_ar_twoshot_8rank_exact_host[0])), tAr, (int)(sizeof(tAr) / sizeof((tAr)[0])), nullptr, r4d_rad_ar_host_init, r4d_rad_ar_fini,
     r4d_rad_ar_twoshot_8rank_exact, nullptr, nullptr, nullptr, r4d_shape_all_reduce, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "ar_hc_write_host",
    "ar_gather_hc_write_host",
    "ar_oneshot_3rank_exact_host",
};

}  // namespace

int bc_collectives_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_collectives_row_at(int i) { return i >= 0 && i < bc_collectives_row_count() ? &kRows[i] : nullptr; }
int bc_collectives_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_collectives_chain(const RadKernelInfo* k) {
    if (!bc_collectives_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}
// Every row here is a collective (rad_kernel_collective): the registry answers it for these rows.
int bc_collectives_is_collective(const RadKernelInfo* k) { return bc_collectives_owns(k); }

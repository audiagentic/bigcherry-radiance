// The registered S09 rows are the recurrent GDN update and its two conv-fused forms,
// BF16 m16, W2A8 and prefetch. The m16 launcher calls m64.
// Each launcher comes from its own S09 unit.
// Priority, constraints, strings, operand shapes, layout hooks
// and the fusion hook (r4d_fuse_gdn_conv_recurrent_update, libr4d's own, from r4d_fuse.cpp) are libr4d's, field for field. The three tunable tables and the geometry
// legality callback r4d_tune_valid_gemm are libr4d's text (r4d_rows.cpp): the callback is compared with the pinned source by tools/tests/release/test_dense_gdn_rows_in_libr3d_bc.py,
// the tables key by key. Concurrent 1 is libr4d's answer for every row here (no stateful prefix matches); chain 2 for the rows libr4d's chain list names. The other rows of
// these families (the w4/w5/w8 quantised GEMMs, the bf16x12 and logits rows, the gdn tree variants, ...) stay in libr3 (docs/design/radiance-libr3-row-disposition.md).
#include <cstdint>
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "r4d_args.h"

// The recurrent unit checks this geometry even when the scan row is absent.
// Match r4d_gdn_args.h and keep the nullable output contract.
extern "C" void r4d_gdn_dims(int* head_k, int* head_v, int* chunk) {
    if (head_k) *head_k = 128;
    if (head_v) *head_v = 128;
    if (chunk) *chunk = 64;
}

namespace {

const int64_t kGemmWv[]  = { 1, 2, 4 };
const int64_t kGemmSk[]  = { 0, 1, 2, 4, 5, 8, 10, 16, 20, 32 };
const int64_t kGemmMb[]  = { 0, 1, 2, 3, 4 };
const int64_t kGemmNpw[] = { 1, 2, 4 };
const int64_t kGemmNt[]  = { 0, 1 };
const RadTunable tGemmSkinny[] = {
  { "wv",  kGemmWv,  (int)(sizeof(kGemmWv) / sizeof(kGemmWv[0])),  1, "waves per block; wv*sk*32 must stay inside the block bound" },
  { "sk",  kGemmSk,  (int)(sizeof(kGemmSk) / sizeof(kGemmSk[0])),  0, "split-K segment count, reduced in LDS. 0 = the shape's own ladder" },
  { "mb",  kGemmMb,  (int)(sizeof(kGemmMb) / sizeof(kGemmMb[0])),  0, "16-row tiles one block covers; grid.y is ceil(ceil(M/16)/mb). 0 = all of them" },
  { "npw", kGemmNpw, (int)(sizeof(kGemmNpw) / sizeof(kGemmNpw[0])), 1, "N tiles per wave; widens the block to hide a dequantise, at MT*npw accumulators" },
  { "nt",  kGemmNt,  (int)(sizeof(kGemmNt) / sizeof(kGemmNt[0])),  1, "non-temporal weight loads" },
};
const int64_t kPrefetchNb[] = { 64, 32, 128, 256, 16, 24, 48 };
const RadTunable tPrefetch[] = {
  { "nb", kPrefetchNb, (int)(sizeof(kPrefetchNb) / sizeof(kPrefetchNb[0])), 64, "workgroups of 256 lanes reading the weight" },
};

int r4d_tune_valid_gemm(const RadParam* p, int n_p, const RadParam* c, int n_c) {
    long long wv = 1, sk = 0;
    for (int i = 0; i < n_c; ++i) {
        if (c[i].kind != RAD_P_INT) continue;
        if      (!std::strcmp(c[i].key, "wv")) wv = c[i].ival;
        else if (!std::strcmp(c[i].key, "sk")) sk = c[i].ival;
    }
    if (sk <= 0) return 1;                       /* the law decides, legally */
    if (wv * sk * 32 > 1024) return 0;

    long long K = 0;
    const char* dt = nullptr;
    for (int i = 0; i < n_p; ++i) {
        if (p[i].kind == RAD_P_INT && !std::strcmp(p[i].key, "K")) K = p[i].ival;
        else if (p[i].kind == RAD_P_STR && !std::strcmp(p[i].key, "dtype")) dt = p[i].sval;
    }
    if (K <= 0) return 1;                        /* K is not pinned in this band: cannot say */
    const long long unit = !dt ? 128 : !std::strcmp(dt, "bf16") ? 16
                         : !std::strcmp(dt, "bf16x12") ? 32 : 128;
    return (K % (sk * unit)) == 0;
}

const RadConstraint k_gdn_recurrent_update_k128_v128_bf16_fp32state[] = {
    RAD_CEQ("head_k", 128), RAD_CEQ("head_v", 128),
};

const RadConstraint k_gdn_conv_recurrent_update_k128_v128_bf16[] = {
    RAD_CEQ("head_k", 128), RAD_CEQ("head_v", 128), RAD_CEQ("conv_width", 4), RAD_CGE("q_len", 1), RAD_CLE("q_len", 8),
};

const RadConstraint k_gdn_conv_recurrent_update_had_k128_v128_bf16[] = {
    RAD_CEQ("head_k", 128), RAD_CEQ("head_v", 128), RAD_CEQ("conv_width", 4), RAD_CGE("q_len", 1), RAD_CLE("q_len", 8),
};

const RadConstraint k_gemm_bf16_nt_m16[] = {
    RAD_CGE("M", 9), RAD_CLE("M", 16), RAD_CDIV("K", 256), RAD_CIN("dtype", "bf16"),
};

const RadConstraint k_gemm_w2a8_nt[] = {
    RAD_CDIV("K", 128), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_W2_GROUP), RAD_CIN("dtype", "w2a8"),
};

const RadConstraint k_prefetch[] = {
    RAD_CGE("bytes", 1),
};

const RadKernelInfo kRows[] = {
    {"gdn_recurrent_update_k128_v128_bf16_fp32state_bc", "gdn_recurrent_update", "gdn",
     "gdn decode recurrent update: gating, qk l2norm, delta-rule state update, gated rms norm and output [UNVALIDATED: DPP row_xmask rewrite never correctness-gated]",
     "head_k 128, head_v 128, paged state, one state written per candidate token",
     "bf16 q/k/v and out, fp32 a,b; the state cache is f32 or f16 and the operand says which",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_gdn_recurrent_update_k128_v128_bf16_fp32state, (int)(sizeof(k_gdn_recurrent_update_k128_v128_bf16_fp32state) / sizeof(k_gdn_recurrent_update_k128_v128_bf16_fp32state[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gdn_recurrent_update, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
    {"gdn_conv_recurrent_update_k128_v128_bf16_bc", "gdn_conv_recurrent_update", "gdn",
     "gdn decode: the recurrent update with gdn_conv_update folded into its prologue -- each workgroup convolves its key head's q and k and its value head's v into LDS, and the last workgroup of a key head to arrive rewrites that head's conv state",
     "head_k/head_v 128, conv width 4, a sequence's window at most 8 tokens, the fused row norm",
     "bf16 x / conv state / a,b / out, bf16 or f32 conv weights; the state cache is f32 or f16. Byte-identical to gdn_conv_update followed by gdn_recurrent_update",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_gdn_conv_recurrent_update_k128_v128_bf16, (int)(sizeof(k_gdn_conv_recurrent_update_k128_v128_bf16) / sizeof(k_gdn_conv_recurrent_update_k128_v128_bf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gdn_conv_recurrent_update, nullptr, nullptr, nullptr, nullptr, nullptr, r4d_fuse_gdn_conv_recurrent_update, 0},
    {"gdn_conv_recurrent_update_had_k128_v128_bf16_bc", "gdn_conv_recurrent_update_had", "gdn",
     "gdn_conv_recurrent_update_k128_v128_bf16 with had_quant_act_i8g's pass in its epilogue: the workgroup's (token, head) row of `o`, one 128-wide group, rotated in one wave and quantised to int8, saving that quantiser's launch per layer",
     "as gdn_conv_recurrent_update_k128_v128_bf16; int8 codes; group 128, or 256 (IQ8R: the second workgroup of a pair of value heads to arrive quantises both heads' rows under one scale)",
     "as gdn_conv_recurrent_update_k128_v128_bf16, the codes had_quant_act_i8g's over `o`. Byte-identical to that row followed by had_quant_act_i8g (r4d_selftest's gdn conv fold)",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_gdn_conv_recurrent_update_had_k128_v128_bf16, (int)(sizeof(k_gdn_conv_recurrent_update_had_k128_v128_bf16) / sizeof(k_gdn_conv_recurrent_update_had_k128_v128_bf16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_gdn_conv_recurrent_update_had, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0},
    {"gemm_bf16_nt_m16_bc", "gemm_nt", "gemm",
     "skinny GEMM C[M,N] = A[M,K] @ W[N,K]^T, split-K reduced in LDS",
     "9 <= M <= 16 (libr3d is faster below); K divisible by SK and K/SK by 256; N, K otherwise runtime",
     "bf16 A / W / C, fp32 accumulate, deterministic reduction",
     RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_M16, k_gemm_bf16_nt_m16, (int)(sizeof(k_gemm_bf16_nt_m16) / sizeof(k_gemm_bf16_nt_m16[0])), tGemmSkinny, (int)(sizeof(tGemmSkinny) / sizeof((tGemmSkinny)[0])), r4d_tune_valid_gemm, nullptr, nullptr,
     r4d_rad_gemm_bf16_m16, nullptr, nullptr, nullptr, r4d_shape_gemm_nt, nullptr, nullptr, 0},
    {"gemm_w2a8_nt_bc", "gemm_nt_q", "gemm",
     "skinny GEMM with a 2-bit weight and an 8-bit activation -- the DFlash2 draft head",
     "N a multiple of 16; K divisible by SK*128; weight pre-permuted into fragment order, one packed block per 128 K; activation and its group sums from quant_act_i8's asum form",
     "int8 A with an f32 per-row scale, UNSIGNED 2-bit W with an f16 scale and integer zero per 128 K, bf16 C, int32 accumulate per group",
     RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_SKINNY, k_gemm_w2a8_nt, (int)(sizeof(k_gemm_w2a8_nt) / sizeof(k_gemm_w2a8_nt[0])), tGemmSkinny, (int)(sizeof(tGemmSkinny) / sizeof((tGemmSkinny)[0])), r4d_tune_valid_gemm, nullptr, nullptr,
     r4d_rad_gemm_w2a8, nullptr, r4d_rad_layout_w2a8, r4d_rad_relayout_w2a8, nullptr, nullptr, nullptr, 0},
    {"prefetch_bc", "prefetch", "misc",
     "read a weight's leading bytes, 16 a lane over 64 workgroups, so the next kernel streaming the weight finds them in the 64 MB on-die cache; meant for a second lane beside a collective",
     "any weight, any stored form; `bytes` clamped to what the tensor states",
     "any",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_prefetch, (int)(sizeof(k_prefetch) / sizeof(k_prefetch[0])), tPrefetch, (int)(sizeof(tPrefetch) / sizeof((tPrefetch)[0])), nullptr, nullptr, nullptr,
     r4d_rad_prefetch, nullptr, r4d_rad_layout_any, nullptr, nullptr, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "gdn_conv_recurrent_update_k128_v128_bf16_bc",
    "gdn_conv_recurrent_update_had_k128_v128_bf16_bc",
    "gemm_bf16_nt_m16_bc",
    "gemm_w2a8_nt_bc",
    "prefetch_bc",
};

}  // namespace

int bc_dense_gdn_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_dense_gdn_row_at(int i) { return i >= 0 && i < bc_dense_gdn_row_count() ? &kRows[i] : nullptr; }
int bc_dense_gdn_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_dense_gdn_chain(const RadKernelInfo* k) {
    if (!bc_dense_gdn_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

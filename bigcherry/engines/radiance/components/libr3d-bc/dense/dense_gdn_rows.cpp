// GDN and prefetch use libr4d descriptors and callbacks. W2A8 comes from upstream libr3d.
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

const int64_t kPrefetchNb[] = { 64, 32, 128, 256, 16, 24, 48 };
const RadTunable tPrefetch[] = {
  { "nb", kPrefetchNb, (int)(sizeof(kPrefetchNb) / sizeof(kPrefetchNb[0])), 64, "workgroups of 256 lanes reading the weight" },
};

const RadConstraint k_gdn_recurrent_update_k128_v128_bf16_fp32state[] = {
    RAD_CEQ("head_k", 128), RAD_CEQ("head_v", 128),
};

const RadConstraint k_gdn_conv_recurrent_update_k128_v128_bf16[] = {
    RAD_CEQ("head_k", 128), RAD_CEQ("head_v", 128), RAD_CEQ("conv_width", 4), RAD_CGE("q_len", 1), RAD_CLE("q_len", 8),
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
    {"prefetch_bc", "prefetch", "misc",
     "read a weight's leading bytes, 16 a lane over 64 workgroups, so the next kernel streaming the weight finds them in the 64 MB on-die cache; meant for a second lane beside a collective",
     "any weight, any stored form; `bytes` clamped to what the tensor states",
     "any",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_prefetch, (int)(sizeof(k_prefetch) / sizeof(k_prefetch[0])), tPrefetch, (int)(sizeof(tPrefetch) / sizeof((tPrefetch)[0])), nullptr, nullptr, nullptr,
     r4d_rad_prefetch, nullptr, r4d_rad_layout_any, nullptr, nullptr, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "gdn_conv_recurrent_update_k128_v128_bf16_bc",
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

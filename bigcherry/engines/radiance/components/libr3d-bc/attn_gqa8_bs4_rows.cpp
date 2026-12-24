// Qwen4 gqa-8 page-4 int8 prefill, decode and gated Hadamard decode.
// Descriptors and fusion hooks are libr4d’s; the shared upstream unit is unchanged.
// Concurrent 1 for all, chain 2 only for plain decode.
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "attn_tunables.h"

namespace {





const RadConstraint k_prefill_i8[] = {
    /* Decode sizes are libr3d's decode row (GLM11 M1): this library is listed first, so this row would take them. */
    RAD_CGE("q_len", 9),
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};

const RadConstraint k_decode_ghq_i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4), RAD_CGE("causal", 0),
    RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};









const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa8_bs4_i8_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 8 queries per kv head, paged block 4, varlen",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, k_prefill_i8, (int)(sizeof(k_prefill_i8) / sizeof(k_prefill_i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_gqa8_bs4_i8, r4d_rad_attn_prefill_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_ghq_h256_gqa8_bs4_i8_bc", "attn_paged_gate_had_quant", "attn",
     "paged split-KV decode attention with the output gate and the rotated int8 quantiser in the merge",
     "attn_decode_gq_h256_gqa8_bs4_i8's geometry; gate_had_quant_i8g over the merged (token, head) rows: sigmoid only, group 128, the gate 16-byte aligned with a pitch of 8, the codes 8-byte aligned",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 gated out, int8 codes of its width-128 Hadamard with an f32 scale per 128 columns",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_decode_ghq_i8, (int)(sizeof(k_decode_ghq_i8) / sizeof(k_decode_ghq_i8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_ghq_h256_gqa8_bs4_i8, r4d_rad_attn_decode_h256_gqa8_bs4_i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant, 0},
};

}  // namespace

int bc_attn_gqa8_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_gqa8_row_at(int i) { return i >= 0 && i < bc_attn_gqa8_row_count() ? &kRows[i] : nullptr; }
int bc_attn_gqa8_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }

// RSC46: the packed 16/8 cache rows for H256 / page 4: two KV stores (any query count; libr3d-exp's GQA12 readers use them too) and prefill
// and decode at GQA8. The attention launchers are built from upstream's own XTX templates (kernel-shared/packed); the store launchers are libr4d's.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"

extern "C" int bc_packed_qkv_store_h128(const RadArgs*, RadStream);
extern "C" int bc_packed_prefill_g8(const RadArgs*, RadStream);
extern "C" int64_t bc_packed_prefill_g8_scratch(const RadArgs*);
extern "C" int bc_packed_decode_g8(const RadArgs*, RadStream);
extern "C" int64_t bc_packed_decode_g8_scratch(const RadArgs*);
extern "C" int bc_packed_decode_ghq_g8(const RadArgs*, RadStream);

namespace {
const RadConstraint packed_prefill_g8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"), RAD_CEQ("causal", 1),
};
const RadConstraint packed_decode_g8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"), RAD_CGE("causal", 0), RAD_CLE("q_len", 8),
};
const RadConstraint packed_decode_ghq_g8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 4),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"), RAD_CGE("causal", 0), RAD_CLE("q_len", 8), RAD_CEQ("group", 128), RAD_CIN("act", "sigmoid"),
};
const RadConstraint k_kv_store_b16i8[] = {
    RAD_CEQ("head_dim", 256), RAD_CEQ("block_size", 4), RAD_CIN("kv_dtype", "bf16_i8"),
};

const RadConstraint k_qk_norm_rope_gate_kv_store_b16i8[] = {
    RAD_CEQ("head_dim", 256), RAD_CEQ("block_size", 4), RAD_CIN("kv_dtype", "bf16_i8"), RAD_CIN("q_dtype", "bf16"),
};

const RadConstraint k_qkv_norm_rope_kv_store_h128_b16i8[] = {
    RAD_CEQ("head_dim", 128), RAD_CIN("dtype", "bf16"), RAD_CGE("block_size", 1), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa8_b16i8_bc", "attn_paged", "attn",
     "Native packed KV prefill", "H256/GQA8/page4", "bf16_i8",
     RAD_DOMAIN_DEVICE, 60, packed_prefill_g8, (int)(sizeof(packed_prefill_g8) / sizeof(packed_prefill_g8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_packed_prefill_g8, bc_packed_prefill_g8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr,
     nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h256_gqa8_b16i8_bc", "attn_paged", "attn",
     "Native packed KV decode", "H256/GQA8/page4", "bf16_i8",
     RAD_DOMAIN_DEVICE, 70, packed_decode_g8, (int)(sizeof(packed_decode_g8) / sizeof(packed_decode_g8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_packed_decode_g8, bc_packed_decode_g8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr,
     nullptr, 0},
    {"attn_decode_ghq_h256_gqa8_b16i8_bc", "attn_paged_gate_had_quant", "attn",
     "Native packed KV decode_ghq", "H256/GQA8/page4", "bf16_i8",
     RAD_DOMAIN_DEVICE, 70, packed_decode_ghq_g8, (int)(sizeof(packed_decode_ghq_g8) / sizeof(packed_decode_ghq_g8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_packed_decode_ghq_g8, bc_packed_decode_g8_scratch, nullptr, nullptr, nullptr, nullptr,
     r4d_fuse_attn_paged_gate_had_quant, 0},
    {"kv_store_b16i8_bc", "kv_store", "attn",
     "Resident packed KV store", "H256/page4", "bf16_i8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_kv_store_b16i8, (int)(sizeof(k_kv_store_b16i8) / sizeof(k_kv_store_b16i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_kv_store_b16i8, nullptr, nullptr, nullptr, r4d_shape_kv_store, nullptr, nullptr, 0},
    {"qk_norm_rope_gate_kv_store_b16i8_bc", "qk_norm_rope_gate_kv_store", "attn",
     "Resident packed KV store", "H256/page4", "bf16_i8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_qk_norm_rope_gate_kv_store_b16i8, (int)(sizeof(k_qk_norm_rope_gate_kv_store_b16i8) / sizeof(k_qk_norm_rope_gate_kv_store_b16i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, r4d_shape_qk_norm_rope_gate_kv_store, nullptr, r4d_fuse_qk_norm_rope_gate_kv_store, 0},
    /* GLM15: one launch for what is otherwise five (two norms, two rotaries, the cache write). */
    {"qkv_norm_rope_kv_store_h128_b16i8_bc", "qkv_norm_rope_kv_store", "attn",
     "q/k norms, rotary and packed 16/8 cache store in one launch", "H128, v_norm 0 or 1; v_from_k refused", "bf16 q/k/v, bf16_i8 cache",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, k_qkv_norm_rope_kv_store_h128_b16i8, (int)(sizeof(k_qkv_norm_rope_kv_store_h128_b16i8) / sizeof(k_qkv_norm_rope_kv_store_h128_b16i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_packed_qkv_store_h128, nullptr, nullptr, nullptr, r4d_shape_qkv_norm_rope_kv_store, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "attn_decode_h256_gqa8_b16i8_bc",
    "qk_norm_rope_gate_kv_store_b16i8_bc",
    "qkv_norm_rope_kv_store_h128_b16i8_bc",
};
}  // namespace

int bc_packed_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_packed_row_at(int i) { return i >= 0 && i < bc_packed_row_count() ? &kRows[i] : nullptr; }
int bc_packed_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_packed_chain(const RadKernelInfo* k) {
    if (!bc_packed_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

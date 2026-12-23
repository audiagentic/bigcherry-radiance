/* BC_KV_ROWS_SHARED */
/* The packed bf16_i8 KV rows, and the Qwen35 DFlash2 drafter's native E4M3 row over such a trunk. */
#if defined(BC_KV_DECLS)
static const RadConstraint c_attn_prefill_h256_gqa8_bs4_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_EQ("causal", 1),
};
static const RadConstraint c_attn_decode_h256_gqa8_bs4_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_GE("causal", 0), C_LE("q_len", 8),
};
static const RadConstraint c_attn_decode_ghq_h256_gqa8_bs4_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 8), C_EQ("block_size", 4),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_GE("causal", 0), C_LE("q_len", 8),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};

static const RadConstraint c_attn_prefill_h256_gqa6_bs4_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_EQ("causal", 1),
};
static const RadConstraint c_attn_decode_h256_gqa6_bs4_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_GE("causal", 0), C_LE("q_len", 10),
};
static const RadConstraint c_attn_decode_gq_h256_gqa6_bs4_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_GE("causal", 0), C_LE("q_len", 10),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint c_attn_decode_ghq_h256_gqa6_bs4_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 4),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_GE("causal", 0), C_LE("q_len", 10),
    C_EQ("group", 128), C_IN("act", "sigmoid"),
};
static const RadConstraint c_attn_prefill_h256_gqa6_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_EQ("causal", 1),
};
static const RadConstraint c_attn_decode_h256_gqa6_b16i8[] = {
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 6), C_EQ("block_size", 16),
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "bf16_i8"),
    C_GE("causal", 0), C_LE("q_len", 10),
};
static const RadConstraint c_kv_store_page16_b16i8[] = {
    C_EQ("head_dim", 256), C_EQ("block_size", 16), C_IN("kv_dtype", "bf16_i8"),
};
static const RadConstraint c_qk_norm_rope_gate_kv_store_page16_b16i8[] = {
    C_EQ("head_dim", 256), C_EQ("block_size", 16), C_IN("kv_dtype", "bf16_i8"), C_IN("q_dtype", "bf16"),
};
static const RadConstraint cDflashH128Gqa4Fp8[] = {
    C_GE("window", 0), C_EQ("head_dim", 128), C_EQ("gqa", 4), C_EQ("block_size", 16),
    C_GE("causal", 0), C_LE("q_len", 16), C_IN("q_dtype", "bf16"), C_IN("kv_dtype", "fp8_e4m3"),
};
#define BC_B16_QSA_BASE(dtype) \
    C_EQ("window", 0), C_EQ("head_dim", 256), C_EQ("gqa", 12), C_EQ("block_size", 4), \
    C_IN("q_dtype", "bf16"), C_IN("kv_dtype", dtype)
#define BC_B16_QSA_CONSTRAINTS(tag, dtype) \
    static const RadConstraint cB16Prefill##tag[] = { BC_B16_QSA_BASE(dtype), C_EQ("causal", 1) }; \
    static const RadConstraint cB16Decode##tag[] = { \
        BC_B16_QSA_BASE(dtype), C_GE("causal", 0), C_LE("q_len", 5), \
    }; \
    static const RadConstraint cB16Gate##tag[] = { \
        BC_B16_QSA_BASE(dtype), C_GE("causal", 0), C_LE("q_len", 5), \
        C_EQ("group", 128), C_IN("act", "sigmoid"), \
    }; \
    static const RadConstraint cB16Store##tag[] = { \
        C_EQ("head_dim", 256), C_EQ("block_size", 4), C_IN("kv_dtype", dtype), \
    }; \
    static const RadConstraint cB16FusedStore##tag[] = { \
        C_IN("q_dtype", "bf16"), C_EQ("head_dim", 256), C_EQ("block_size", 4), C_IN("kv_dtype", dtype), \
    };
BC_B16_QSA_CONSTRAINTS(B16I8, "bf16_i8")
#undef BC_B16_QSA_CONSTRAINTS
#undef BC_B16_QSA_BASE

/* BC_KV_DECL_APPEND */
#elif defined(BC_KV_ROWS)
{ "attn_prefill_h256_gqa8_bs4_b16i8", "attn_paged", "attn",
  "Resident packed KV prefill attention", "H256/GQA8/page4", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, ROW(c_attn_prefill_h256_gqa8_bs4_b16i8), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa8_bs4_b16i8,
  r4d_rad_attn_prefill_h256_gqa8_bs4_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa8_bs4_b16i8", "attn_paged", "attn",
  "Resident packed KV decode attention", "H256/GQA8/page4", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(c_attn_decode_h256_gqa8_bs4_b16i8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa8_bs4_b16i8,
  r4d_rad_attn_decode_h256_gqa8_bs4_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged },

{ "attn_decode_ghq_h256_gqa8_bs4_b16i8", "attn_paged_gate_had_quant", "attn",
  "Resident packed KV decode_ghq attention", "H256/GQA8/page4", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(c_attn_decode_ghq_h256_gqa8_bs4_b16i8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa8_bs4_b16i8,
  r4d_rad_attn_decode_h256_gqa8_bs4_b16i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa6_bs4_b16i8", "attn_paged", "attn",
  "Resident packed KV prefill attention", "H256/GQA6/page4", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, ROW(c_attn_prefill_h256_gqa6_bs4_b16i8), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa6_b16i8,
  r4d_rad_attn_prefill_h256_gqa6_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa6_bs4_b16i8", "attn_paged", "attn",
  "Resident packed KV decode attention", "H256/GQA6/page4", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(c_attn_decode_h256_gqa6_bs4_b16i8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa6_b16i8,
  r4d_rad_attn_decode_h256_gqa6_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged },

{ "attn_decode_gq_h256_gqa6_bs4_b16i8", "attn_paged_gate_quant", "attn",
  "Resident packed KV decode_gq attention", "H256/GQA6/page4", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(c_attn_decode_gq_h256_gqa6_bs4_b16i8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa6_b16i8,
  r4d_rad_attn_decode_h256_gqa6_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant },

{ "attn_decode_ghq_h256_gqa6_bs4_b16i8", "attn_paged_gate_had_quant", "attn",
  "Resident packed KV decode_ghq attention", "H256/GQA6/page4", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(c_attn_decode_ghq_h256_gqa6_bs4_b16i8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa6_b16i8,
  r4d_rad_attn_decode_h256_gqa6_b16i8_scratch, nullptr, nullptr, nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant },

{ "attn_prefill_h256_gqa6_b16i8", "attn_paged", "attn",
  "Resident packed KV prefill attention", "H256/GQA6/page16", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, ROW(c_attn_prefill_h256_gqa6_b16i8), NOTUNE,
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa6_page16_b16i8,
  r4d_rad_attn_prefill_h256_gqa6_page16_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT },

{ "attn_decode_h256_gqa6_b16i8", "attn_paged", "attn",
  "Resident packed KV decode attention", "H256/GQA6/page16", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(c_attn_decode_h256_gqa6_b16i8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa6_page16_b16i8,
  r4d_rad_attn_decode_h256_gqa6_page16_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged },

{ "kv_store_page16_b16i8", "kv_store", "attn",
  "Resident packed KV store", "H256/page16", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(c_kv_store_page16_b16i8), NOTUNE,
  nullptr, nullptr, r4d_rad_kv_store_b16i8, nullptr, nullptr, nullptr, r4d_shape_kv_store },

{ "qk_norm_rope_gate_kv_store_page16_b16i8", "qk_norm_rope_gate_kv_store", "attn",
  "Resident packed KV store", "H256/page16", "bf16_i8",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(c_qk_norm_rope_gate_kv_store_page16_b16i8), NOTUNE,
  nullptr, nullptr, r4d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, r4d_shape_qk_norm_rope_gate_kv_store, nullptr, r4d_fuse_qk_norm_rope_gate_kv_store },

{ "attn_decode_h128_gqa4_fp8kv", "attn_paged", "attn",
  "Native E4M3 windowed split-KV for the Qwen35 DFlash2 drafter",
  "H128/GQA4/page16, query length <= 16, window optional", "bf16 query, E4M3 K and V",
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(cDflashH128Gqa4Fp8), ROW(tAttnSplit), nullptr,
  nullptr, nullptr, r4d_rad_attn_decode_h128_gqa4_fp8, r4d_rad_attn_decode_h128_scratch,
  nullptr, nullptr, r4d_shape_attn_paged },

#define BC_B16_QSA_ROWS(tag, sym, description) \
{ "attn_prefill_h256_gqa12_" #sym, "attn_paged", "attn", \
  "Resident packed KV prefill with dynamic splits", "H256/GQA12/page4", description, \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, ROW(cB16Prefill##tag), NOTUNE, \
  nullptr, nullptr, r4d_rad_attn_prefill_h256_gqa12_##sym, r4d_rad_attn_prefill_h256_gqa12_##sym##_scratch, \
  nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT }, \
{ "attn_decode_h256_gqa12_" #sym, "attn_paged", "attn", \
  "Resident packed split-KV decode and verification", "H256/GQA12/page4, query length <= 5", description, \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(cB16Decode##tag), ROW(tAttnSplit), nullptr, \
  nullptr, nullptr, r4d_rad_attn_decode_h256_gqa12_##sym, r4d_rad_attn_decode_h256_gqa12_##sym##_scratch, \
  nullptr, nullptr, r4d_shape_attn_paged }, \
{ "attn_decode_gq_h256_gqa12_" #sym, "attn_paged_gate_quant", "attn", \
  "Resident packed split-KV decode with gated output quantisation", "H256/GQA12/page4", description, \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(cB16Gate##tag), ROW(tAttnSplit), nullptr, \
  nullptr, nullptr, r4d_rad_attn_decode_gq_h256_gqa12_##sym, \
  r4d_rad_attn_decode_h256_gqa12_##sym##_scratch, nullptr, nullptr, \
  r4d_shape_attn_paged_gate_quant, nullptr, r4d_fuse_attn_paged_gate_quant }, \
{ "attn_decode_ghq_h256_gqa12_" #sym, "attn_paged_gate_had_quant", "attn", \
  "Resident packed split-KV decode with gated rotated output quantisation", "H256/GQA12/page4", description, \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, ROW(cB16Gate##tag), ROW(tAttnSplit), nullptr, \
  nullptr, nullptr, r4d_rad_attn_decode_ghq_h256_gqa12_##sym, \
  r4d_rad_attn_decode_h256_gqa12_##sym##_scratch, nullptr, nullptr, \
  nullptr, nullptr, r4d_fuse_attn_paged_gate_had_quant }, \
{ "kv_store_" #sym, "kv_store", "attn", "Resident packed KV store", "H256/page4", description, \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cB16Store##tag), NOTUNE, \
  nullptr, nullptr, r4d_rad_kv_store_##sym, nullptr, nullptr, nullptr, r4d_shape_kv_store }, \
{ "qk_norm_rope_gate_kv_store_" #sym, "qk_norm_rope_gate_kv_store", "attn", \
  "Fused QK normalization and resident packed KV store", "H256/page4", description, \
  RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, ROW(cB16FusedStore##tag), NOTUNE, \
  nullptr, nullptr, r4d_rad_qk_norm_rope_gate_kv_store, nullptr, nullptr, nullptr, \
  r4d_shape_qk_norm_rope_gate_kv_store, nullptr, r4d_fuse_qk_norm_rope_gate_kv_store },
BC_B16_QSA_ROWS(B16I8, b16i8, "BF16 K, int8 V with FP16 group scales")
#undef BC_B16_QSA_ROWS

/* BC_KV_ROW_APPEND */
#elif defined(BC_KV_CHAIN)
        "qk_norm_rope_gate_kv_store_b16i8",
        "attn_decode_h256_gqa12_b16i8",
/* BC_KV_CHAIN_rad0051 */
        "qk_norm_rope_gate_kv_store_page16_b16i8",
        "attn_decode_h256_gqa6_bs4_b16i8",
        "attn_decode_h256_gqa8_bs4_b16i8",
        "attn_decode_h256_gqa6_b16i8",
        "attn_decode_h128_gqa4_fp8kv",
/* BC_KV_CHAIN_rad0052 */
/* BC_KV_CHAIN_APPEND */
#else
#error BC_KV_* phase is required
#endif

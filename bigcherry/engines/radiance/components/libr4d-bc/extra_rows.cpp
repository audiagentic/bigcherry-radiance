// libr4d-bc's own rows beside the shared one (registry.cpp), for gfx1201: the IQR GEMM family (kernel-shared/iqr, which libr3d-bc compiles too for gfx1100)
// and the owned W4NL64 Gemv row. A row here wins where its constraints hold (radiance's plugin hierarchy: the first plugin with a matching row supplies
// it) and the base library serves everything else. The op schemas are the base's (this component declares none of its own beyond the rows' ops).
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r4d_plugin.h"

int bc_iqr_row_count();                  // kernel-shared/iqr/iqr_rows.cpp
const RadKernelInfo* bc_iqr_row_at(int);
extern "C" int bc_packed_qkv_store_h128(const RadArgs* a, RadStream s);     // kernel-shared/packed, generated from libgeneric's unit
extern "C" int r4d_rad_gemm_i8a8_tiled(const RadArgs* a, RadStream s);
extern "C" int r4d_rad_gemm_i8a8_m16(const RadArgs* a, RadStream s);          // libr4d's int8 GEMM unit, built with native/*.rw
extern "C" int64_t r4d_rad_gemm_i8a8_m16_scratch(const RadArgs* a);
namespace bc_w4_gemv { const RadKernelInfo* row(const RadKernelInfo* base); }   // w4_gemv_row.hip

extern "C" int bc_rad_attn_prefill_h128_gqa16_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_prefill_h128_gqa16_b16i8_scratch(const RadArgs*);
extern "C" int bc_rad_attn_decode_h128_gqa16_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa16_b16i8_scratch(const RadArgs*);
extern "C" int bc_rad_attn_window_h128_gqa16_b16i8(const RadArgs*, RadStream);
extern "C" int bc_rad_attn_decode_h128_gqa16w_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa16w_b16i8_scratch(const RadArgs*);

namespace {

/* libr4d's moe_gemm_w4a8 row (r4d_rows.cpp): the base of the owned Gemv row below, compiled into this library from the pinned source and never listed in the row table, so
 * everything outside the Gemv band is served by it through that row, and libr4d.so is not asked for it. Constraints, hooks and scratch are libr4d's. */
const RadConstraint kMoeW4[] = {
    RAD_CGE("M", 1), RAD_CDIV("N", 64), RAD_CDIV("K", 128), RAD_CGE("n_expert", 1), RAD_CLE("n_expert", 65536),
    RAD_CGE("top_k", 1), RAD_CEQ("group", 128),
    RAD_CIN("dtype", "w4a8 w4a8h w4nla8h w4nl64a8h w4nl32a8h w5nl64a8h w6nl64a8h"),
};
const RadKernelInfo kMoeW4Base = {
    "moe_gemm_w4a8", "moe_gemm_q", "moe", "", "", "",
    RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kMoeW4, (int)(sizeof(kMoeW4) / sizeof(kMoeW4[0])), nullptr, 0, nullptr, nullptr, nullptr,
    r4d_rad_moe_gemm_w4a8, r4d_rad_moe_gemm_w4a8_scratch, r4d_rad_layout_moe_w4, r4d_rad_relayout_moe_w4, nullptr, r4d_rad_unrelayout_moe_w4, nullptr, 0,
};

// RUM79 keeps the released gfx1201 prefill tile behind the upstream IQ8R contract.
const RadConstraint kIq8rTiled[] = {
    RAD_CDIV("K", 256), RAD_CDIV("N", R4D_I8_GROUP), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h"),
};
const RadKernelInfo kIq8rTiledRow = {
    "gemm_iq8r_tiled_bc", "gemm_nt_q", "gemm",
    "gemm_i8a8_tiled at IQ8R's group: four staged tiles a scale block, one fold per 256 of K",
    "any M; K a multiple of 256; N a multiple of 128",
    "i8 A with an f32 scale per (row, 256 K), rotated i8 W with a bf16 scale per ROW per 256 K, bf16 C",
    RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_I8_TILED, kIq8rTiled, (int)(sizeof(kIq8rTiled) / sizeof(kIq8rTiled[0])), nullptr, 0, nullptr,
    nullptr, nullptr, r4d_rad_gemm_i8a8_tiled, nullptr, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr,
    r4d_rad_unrelayout_i8_block, nullptr, 0,
};

/* libr4d's gemm_iq8r_nt_m16 (r4d_rows.cpp): the same launcher, constraints and stored-form hooks over the unit as rewritten here, so the K-parallel
 * tile above 32 tokens does not spill. */
const RadConstraint kIq8rM16[] = { RAD_CLE("M", 64), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", R4D_I8_GROUP_WIDE), RAD_CIN("dtype", "i8a8h") };
const RadKernelInfo kIq8rM16Row = {
    "gemm_iq8r_nt_m16_bc", "gemm_nt_q", "gemm",
    "libr4d's gemm_iq8r_nt_m16 with fewer waves and rolled group units above 32 tokens",
    "M <= 64; K a multiple of 256; N a multiple of 16",
    "as libr4d's gemm_iq8r_nt_m16, bit for bit",
    RAD_DOMAIN_DEVICE, R4D_PRIO_GEMM_I8_M16, kIq8rM16, (int)(sizeof(kIq8rM16) / sizeof(kIq8rM16[0])), nullptr, 0, nullptr,
    nullptr, nullptr, r4d_rad_gemm_i8a8_m16, r4d_rad_gemm_i8a8_m16_scratch, r4d_rad_layout_i8_block, r4d_rad_relayout_i8_block, nullptr,
    r4d_rad_unrelayout_i8_block, nullptr, 0,
};

/* GLM15: q/k norms, rotary and the packed 16/8 cache store in one launch, at head size 128 (libr3d-bc has the same row for gfx1100). */
const RadConstraint kQkvStoreH128B16[] = { RAD_CEQ("head_dim", 128), RAD_CIN("dtype", "bf16"), RAD_CGE("block_size", 1), RAD_CIN("kv_dtype", "bf16_i8") };
const RadKernelInfo kQkvStoreH128B16Row = {
    "qkv_norm_rope_kv_store_h128_b16i8_bc", "qkv_norm_rope_kv_store", "attn",
    "q/k norms, rotary and packed 16/8 cache store in one launch", "H128, v_norm 0 or 1; v_from_k refused", "bf16 q/k/v, bf16_i8 cache",
    RAD_DOMAIN_DEVICE, R4D_PRIO_ONLY, kQkvStoreH128B16, (int)(sizeof(kQkvStoreH128B16) / sizeof(kQkvStoreH128B16[0])), nullptr, 0, nullptr, nullptr, nullptr,
    bc_packed_qkv_store_h128, nullptr, nullptr, nullptr, r4d_shape_qkv_norm_rope_kv_store, nullptr, nullptr, 0,
};

const RadConstraint kPrefillB16[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CGE("q_len", 9), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kDecodeB16[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kWindowB16[] = {
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kWindowDecodeB16[] = {
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CLE("q_len", 16), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const int64_t kSplits[] = {0, 8, 16, 32, 64};
const RadTunable tAttnSplit[] = {
    {"splits", kSplits, 5, 0, "split-KV segments per sequence. 0 = libr4d's split law"},
};
const RadKernelInfo kGlimmer[] = {
    {"attn_prefill_h128_gqa16_b16i8_bc", "attn_paged", "attn", "causal packed global prefill on gfx1201",
     "head_dim 128, 16 queries per kv head, paged block 16, q_len >= 9", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefillB16, (int)(sizeof(kPrefillB16) / sizeof(kPrefillB16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_prefill_h128_gqa16_b16i8, bc_rad_attn_prefill_h128_gqa16_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h128_gqa16_b16i8_bc", "attn_paged", "attn", "causal packed global decode on gfx1201",
     "head_dim 128, 16 queries per kv head, paged block 16, q_len <= 8", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecodeB16, (int)(sizeof(kDecodeB16) / sizeof(kDecodeB16[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof(tAttnSplit[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa16_b16i8, bc_rad_attn_decode_h128_gqa16_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_window_h128_gqa16_b16i8kv_bc", "attn_paged", "attn", "causal windowed attention on gfx1201",
     "head_dim 128, 16 queries per KV head, page 16", "bf16 query, bf16_i8 cache, bf16 output",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW, kWindowB16, (int)(sizeof(kWindowB16) / sizeof(kWindowB16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_window_h128_gqa16_b16i8, r4d_rad_attn_window_h128_scratch, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_decode_h128_gqa16w_b16i8kv_bc", "attn_paged", "attn", "causal windowed decode and verify on gfx1201",
     "head_dim 128, 16 queries per KV head, page 16, q_len <= 16", "bf16 query, bf16_i8 cache, bf16 output",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kWindowDecodeB16, (int)(sizeof(kWindowDecodeB16) / sizeof(kWindowDecodeB16[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof(tAttnSplit[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa16w_b16i8, bc_rad_attn_decode_h128_gqa16w_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged},
};
constexpr int kGlimmerCount = sizeof(kGlimmer) / sizeof(kGlimmer[0]);
}  // namespace

// The rows follow the shared row in the plugin's table: the IQR family, the owned Gemv row over libr4d's moe_gemm_w4a8 (kMoeW4Base), the IQ8R GEMM, the packed store.
int bc_extra_row_count() { return bc_iqr_row_count() + 4 + kGlimmerCount; }
const RadKernelInfo* bc_extra_row_at(int i) {
    if (i < 0) return nullptr;
    if (i < bc_iqr_row_count()) return bc_iqr_row_at(i);
    if (i == bc_iqr_row_count()) return bc_w4_gemv::row(&kMoeW4Base);
    if (i == bc_iqr_row_count() + 1) return &kIq8rM16Row;
    if (i == bc_iqr_row_count() + 2) return &kQkvStoreH128B16Row;
    const int j = i - bc_iqr_row_count() - 3;
    if (j == kGlimmerCount) return &kIq8rTiledRow;
    return j < kGlimmerCount ? &kGlimmer[j] : nullptr;
}
// The IQR rows keep the overlay's answers (concurrent 0, chain 0). The Gemv row and the M16 IQ8R GEMM answer libr4d's for the rows they stand in front of
// (r4d_rows.cpp: concurrent 1, chain 2).
int bc_extra_row_concurrent(int i) { return i >= bc_iqr_row_count() ? 1 : 0; }
int bc_extra_row_chain(int i) {
    const auto* row = bc_extra_row_at(i);
    if (!row || i < bc_iqr_row_count()) return 0;
    if (row == &kIq8rTiledRow || row == &kGlimmer[0]) return 0;  // global prefill
    return 2;
}

static const char* const kOps[] = {"moe_gemm_q", "qkv_norm_rope_kv_store", "attn_paged"};
int bc_extra_op_count() { return sizeof(kOps) / sizeof(kOps[0]); }
const char* bc_extra_op_at(int i) { return i >= 0 && i < bc_extra_op_count() ? kOps[i] : nullptr; }

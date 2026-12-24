// Muse Glimmer attention rows at head_dim 128, sixteen queries per kv head, page 16 (GLM02): two ranks put one kv head and its 16 query heads on each card.
// Native decode covers up to 16 positions. The packed BC rows retain their own bounds.
// Only the four upstream decode and window rows support chained launches.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "attn_tunables.h"

extern "C" int bc_rad_attn_prefill_h128_gqa16_b16i8(const RadArgs*, RadStream);
extern "C" int bc_rad_attn_decode_h128_gqa16_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa16_b16i8_scratch(const RadArgs*);
extern "C" int bc_rad_attn_window_h128_gqa16_b16i8(const RadArgs*, RadStream);

// libr3d's kernels without O_FOLDQ (attn_h128_i8_prefill.hip, attn_h128_i8_decode.hip).
extern "C" int bc_rad_attn_prefill_h128_gqa16_i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_prefill_h128_gqa16_i8_scratch(const RadArgs*);
extern "C" int bc_rad_attn_decode_h128_gqa16_i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa16_i8_scratch(const RadArgs*);

namespace {

const RadConstraint kPrefI8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kDecI8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CLE("q_len", 16),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kWinI8[] = {
    RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CGE("window", 0),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadKernelInfo kRows[] = {
    {"attn_prefill_h128_gqa16_i8_bc", "attn_paged", "attn", "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 16 queries per kv head, paged block 16, varlen",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefI8, (int)(sizeof(kPrefI8) / sizeof(kPrefI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_prefill_h128_gqa16_i8, bc_rad_attn_prefill_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h128_gqa16_i8_bc", "attn_paged", "attn", "paged attention, causal or not, split-KV (decode / speculative verify)",
     "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 256, no window",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecI8, (int)(sizeof(kDecI8) / sizeof(kDecI8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa16_i8, bc_rad_attn_decode_h128_gqa16_i8_scratch, nullptr, nullptr, nullptr},
    {"attn_window_h128_gqa16_i8kv_bc", "attn_paged", "attn", "paged attention, any window, causal or not; split-KV with a merge where tiles are few",
     "head_dim 128, 16 queries per kv head, paged block 16, any q_len, varlen",
     "bf16 query, int8 (an f16 scale of K and of V per token and head) kv cache, bf16 out, f32 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW, kWinI8, (int)(sizeof(kWinI8) / sizeof(kWinI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_window_h128_gqa16_i8, r4d_rad_attn_window_h128_scratch, nullptr, nullptr, r4d_shape_attn_paged},
};

// GLM12: the packed 16/8 rows, our own (libr4d has none at head_dim 128); launchers in attn_h128_gqa16_b16.inc.
const RadConstraint kPrefB16I8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kDecB16I8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CLE("q_len", 8),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kWinB16I8[] = {
    RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 16), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CGE("window", 0),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadKernelInfo kOwnB16[] = {
    {"attn_prefill_h128_gqa16_b16i8_bc", "attn_paged", "attn", "paged causal attention over a packed 16/8 cache (prefill / chunked prefill)",
     "head_dim 128, 16 queries per kv head, paged block 16, varlen", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefB16I8, (int)(sizeof(kPrefB16I8) / sizeof(kPrefB16I8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_prefill_h128_gqa16_b16i8, nullptr, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_decode_h128_gqa16_b16i8_bc", "attn_paged", "attn", "paged attention over a packed 16/8 cache, split-KV (decode / speculative verify)",
     "head_dim 128, 16 queries per kv head, paged block 16, q_len*gqa <= 128, no window", "bf16 query, bf16_i8 kv cache, bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecB16I8, (int)(sizeof(kDecB16I8) / sizeof(kDecB16I8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa16_b16i8, bc_rad_attn_decode_h128_gqa16_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_window_h128_gqa16_b16i8kv_bc", "attn_paged", "attn", "paged attention over a packed 16/8 cache, any window, causal or not; split-KV with a merge where tiles are few",
     "head_dim 128, 16 queries per kv head, paged block 16, any q_len, varlen", "bf16 query, bf16_i8 kv cache, bf16 out, f32 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_WINDOW, kWinB16I8, (int)(sizeof(kWinB16I8) / sizeof(kWinB16I8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_window_h128_gqa16_b16i8, r4d_rad_attn_window_h128_scratch, nullptr, nullptr, r4d_shape_attn_paged},
};
const char* const kChainedRows[] = {
    "attn_decode_h128_gqa16_i8_bc",
    "attn_window_h128_gqa16_i8kv_bc",
};

}  // namespace

static constexpr int kN = (int)(sizeof(kRows) / sizeof(kRows[0])), kNB = (int)(sizeof(kOwnB16) / sizeof(kOwnB16[0]));
int bc_attn_h128_gqa16_row_count() { return kN + kNB; }
const RadKernelInfo* bc_attn_h128_gqa16_row_at(int i) { return i < 0 ? nullptr : i < kN ? &kRows[i] : i < kN + kNB ? &kOwnB16[i - kN] : nullptr; }
int bc_attn_h128_gqa16_owns(const RadKernelInfo* k) {
    for (const RadKernelInfo& r : kRows) if (&r == k) return 1;
    for (const RadKernelInfo& r : kOwnB16) if (&r == k) return 1;
    return 0;
}

int bc_attn_h128_gqa16_chain(const RadKernelInfo* k) {
    if (!bc_attn_h128_gqa16_owns(k)) return 0;
    for (const char* name : kChainedRows) if (std::strcmp(k->name, name) == 0) return 2;
    return 0;
}

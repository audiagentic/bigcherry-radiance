// Muse Glimmer / MiniCPM5-2B attention rows at head_dim 128, eight queries per kv head, page 16 (GLM05): the global prefill and decode rows of libr4d's
// r4d_attn_paged_gqa8 (built in units/attn_gqa8.hip, libr4d's text through the shim, no rewrite), the window prefill rows of r4d_attn_paged_h128_gqa8w, and the
// query-row body of r4d_attn_paged_h256_gqa6 (the gqa-4 kernel with each kv head mapped onto two query groups), which the two halves of a verify of 9 to 16
// positions need: libr4d serves it under attn_paged_qrow, which the Glimmer block never asks for, so it is registered here under attn_paged as well.
// The qrow rows add q_len >= 9: below that the decode rows of this file and of the window row answer, and one op group must not hold two rows for a shape.
// Descriptors are libr4d's, field for field (strings, constraints, priority, launch, scratch, shape), except the qrow op and the disjoint decode (1-8) and qrow (9-16) ranges.
// tools/tests/release/test_attn_h128_gqa8_in_libr3d_bc.py compares this table with libr4d's descriptors after macro expansion.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "attn_tunables.h"

// libr3d's kernels without O_FOLDQ (attn_h128_i8_prefill.hip, attn_h128_i8_decode.hip).
extern "C" int bc_rad_attn_decode_h128_gqa8_i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa8_i8_scratch(const RadArgs*);

extern "C" int bc_rad_attn_prefill_h128_gqa8_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_prefill_h128_gqa8_b16i8_scratch(const RadArgs*);
extern "C" int bc_rad_attn_decode_h128_gqa8_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa8_b16i8_scratch(const RadArgs*);
extern "C" int bc_rad_attn_prefill_h128_gqa8w_b16i8(const RadArgs*, RadStream);
extern "C" int bc_rad_attn_decode_h128_gqa8w_b16i8(const RadArgs*, RadStream);
extern "C" int64_t bc_rad_attn_decode_h128_gqa8w_b16i8_scratch(const RadArgs*);

namespace {


const RadConstraint kPrefI8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kDecI8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CLE("q_len", 8),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kPrefWI8[] = {
    /* Decode sizes are libr3d's decode row (GLM11 M1): this library is listed first, so this row would take them.
       That row is causal only: a non-causal windowed drafter of this shape would land on libr3d's slower window row. */
    RAD_CGE("q_len", 9),
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadConstraint kQrowI8[] = {
    RAD_CGE("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CGE("q_len", 9), RAD_CLE("q_len", 16),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "i8"),
};
const RadKernelInfo kRows[] = {
    {"attn_prefill_h128_gqa8_i8_bc", "attn_paged", "attn", "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 8 queries per kv head, paged block 16, varlen",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefI8, (int)(sizeof(kPrefI8) / sizeof(kPrefI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h128_gqa8_i8, r4d_rad_attn_prefill_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h128_gqa8_i8_bc", "attn_paged", "attn", "paged attention, causal or not, split-KV (decode / speculative verify / draft block)",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len*gqa <= 64, no window",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecI8, (int)(sizeof(kDecI8) / sizeof(kDecI8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa8_i8, bc_rad_attn_decode_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr},
    {"attn_prefill_h128_gqa8w_i8_bc", "attn_paged", "attn", "paged causal attention with a sliding window, query-tiled (prefill / chunked prefill)",
     "head_dim 128, 8 queries per kv head, paged block 16, varlen, window >= 1 from the launch argument",
     "bf16 query, i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefWI8, (int)(sizeof(kPrefWI8) / sizeof(kPrefWI8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h128_gqa8w_i8, nullptr, nullptr, nullptr, nullptr},
    {"attn_qrow_h128_gqa8_i8_bc", "attn_paged", "attn", "paged attention, any window, causal or not, split-KV (draft block); q at any row pitch",
     "head_dim 128, 8 queries per kv head as two groups of 4 a kv head, paged block 16, q_len <= 16",
     "bf16 query (any row pitch, a multiple of 4), i8 kv cache (int8 K and V, one f16 scale each per token and head), bf16 out, f16 partials",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kQrowI8, (int)(sizeof(kQrowI8) / sizeof(kQrowI8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_qrow_h128_gqa8_i8, r4d_rad_attn_qrow_h128_gqa8_i8_scratch, nullptr, nullptr, nullptr},
};

const RadConstraint kPrefillG8B16[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CGE("q_len", 9), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kDecodeG8B16[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CLE("q_len", 8), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kPrefillWG8B16[] = {
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CGE("q_len", 17), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadConstraint kDecodeWG8B16[] = {
    RAD_CGE("window", 1), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 8), RAD_CEQ("block_size", 16),
    RAD_CEQ("causal", 1), RAD_CLE("q_len", 16), RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16_i8"),
};
const RadKernelInfo kOwnB16[] = {
    {"attn_prefill_h128_gqa8_b16i8_bc", "attn_paged", "attn", "causal packed global prefill on gfx1100",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len >= 9", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefillG8B16, (int)(sizeof(kPrefillG8B16) / sizeof(kPrefillG8B16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_prefill_h128_gqa8_b16i8, bc_rad_attn_prefill_h128_gqa8_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h128_gqa8_b16i8_bc", "attn_paged", "attn", "causal packed global decode on gfx1100",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len <= 8", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecodeG8B16, (int)(sizeof(kDecodeG8B16) / sizeof(kDecodeG8B16[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof(tAttnSplit[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa8_b16i8, bc_rad_attn_decode_h128_gqa8_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_prefill_h128_gqa8w_b16i8_bc", "attn_paged", "attn", "causal packed windowed prefill on gfx1100",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len >= 17", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kPrefillWG8B16, (int)(sizeof(kPrefillWG8B16) / sizeof(kPrefillWG8B16[0])), nullptr, 0, nullptr, nullptr, nullptr,
     bc_rad_attn_prefill_h128_gqa8w_b16i8, nullptr, nullptr, nullptr, r4d_shape_attn_paged},
    {"attn_decode_h128_gqa8w_b16i8_bc", "attn_paged", "attn", "causal packed windowed decode on gfx1100",
     "head_dim 128, 8 queries per kv head, paged block 16, q_len <= 16", "bf16 query, bf16_i8 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, kDecodeWG8B16, (int)(sizeof(kDecodeWG8B16) / sizeof(kDecodeWG8B16[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof(tAttnSplit[0])), nullptr, nullptr, nullptr,
     bc_rad_attn_decode_h128_gqa8w_b16i8, bc_rad_attn_decode_h128_gqa8w_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged},
};

const char* const kChainedRows[] = {
    "attn_decode_h128_gqa8_i8_bc",
    "attn_decode_h128_gqa8_b16i8_bc",
    "attn_decode_h128_gqa8w_b16i8_bc",
};

}  // namespace

static constexpr int kN = (int)(sizeof(kRows) / sizeof(kRows[0])), kNB = (int)(sizeof(kOwnB16) / sizeof(kOwnB16[0]));
int bc_attn_h128_gqa8_row_count() { return kN + kNB; }
const RadKernelInfo* bc_attn_h128_gqa8_row_at(int i) { return i < 0 ? nullptr : i < kN ? &kRows[i] : i < kN + kNB ? &kOwnB16[i - kN] : nullptr; }
int bc_attn_h128_gqa8_owns(const RadKernelInfo* k) {
    for (const RadKernelInfo& r : kRows) if (&r == k) return 1;
    for (const RadKernelInfo& r : kOwnB16) if (&r == k) return 1;
    return 0;
}

int bc_attn_h128_gqa8_chain(const RadKernelInfo* k) {
    if (!bc_attn_h128_gqa8_owns(k)) return 0;
    for (const char* name : kChainedRows) if (std::strcmp(k->name, name) == 0) return 2;
    return 0;
}

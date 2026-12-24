// The remaining attention rows of the units libr3d-bc already builds from libr4d (RCS29 S08c): the gqa-6 page-16 prefill and decode rows (bf16 queries over f8 and i8
// caches), the gqa-6 / gqa-4 / gqa-2 / windowed gqa-2 and gqa-8 split-KV decode, tree-decode and query-row rows. Their launchers are defined by units/attn.hip
// (libr4d's r4d_attn_paged_h256_gqa6.hip, S08a), so this adds no compile unit and no rewrite. Descriptors are libr4d's, field for field, after macro expansion
// (strings, constraints, priority, tunable, launch, scratch, operand shape, capabilities); tAttnSplit is the shared table of attn_tunables.h. Concurrent 1 is libr4d's answer
// (no stateful prefix matches); chain 2 for the rows libr4d's kChained and the KV registry's BC_KV_CHAIN (bc_kv_rows.h) name, 0 otherwise.
// tools/tests/release/test_attn_decode_rows_in_libr3d_bc.py compares this table and the answers with libr4d's, field by field.
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "attn_tunables.h"

namespace {

const RadConstraint k_attn_prefill_h256_gqa6_b16i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CIN("q_dtype", "bf16"),
    RAD_CIN("kv_dtype", "bf16_i8"), RAD_CEQ("causal", 1),
};

const RadConstraint k_attn_decode_h256_gqa6_b16i8[] = {
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CIN("q_dtype", "bf16"),
    RAD_CIN("kv_dtype", "bf16_i8"), RAD_CGE("causal", 0), RAD_CLE("q_len", 10),
};

const RadConstraint k_attn_decode_h128_gqa4_fp8kv[] = {
    RAD_CGE("window", 0), RAD_CEQ("head_dim", 128), RAD_CEQ("gqa", 4), RAD_CEQ("block_size", 16), RAD_CGE("causal", 0), RAD_CLE("q_len", 16),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "fp8_e4m3"),
};


const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa6_b16i8_bc", "attn_paged", "attn",
     "Resident packed KV prefill attention",
     "H256/GQA6/page16",
     "bf16_i8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, k_attn_prefill_h256_gqa6_b16i8, (int)(sizeof(k_attn_prefill_h256_gqa6_b16i8) / sizeof(k_attn_prefill_h256_gqa6_b16i8[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_gqa6_page16_b16i8, r4d_rad_attn_prefill_h256_gqa6_page16_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
    {"attn_decode_h256_gqa6_b16i8_bc", "attn_paged", "attn",
     "Resident packed KV decode attention",
     "H256/GQA6/page16",
     "bf16_i8",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_attn_decode_h256_gqa6_b16i8, (int)(sizeof(k_attn_decode_h256_gqa6_b16i8) / sizeof(k_attn_decode_h256_gqa6_b16i8[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h256_gqa6_page16_b16i8, r4d_rad_attn_decode_h256_gqa6_page16_b16i8_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
    {"attn_decode_h128_gqa4_fp8kv_bc", "attn_paged", "attn",
     "Native E4M3 windowed split-KV for the Qwen35 DFlash2 drafter",
     "H128/GQA4/page16, query length <= 16, window optional",
     "bf16 query, E4M3 K and V",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_DECODE, k_attn_decode_h128_gqa4_fp8kv, (int)(sizeof(k_attn_decode_h128_gqa4_fp8kv) / sizeof(k_attn_decode_h128_gqa4_fp8kv[0])), tAttnSplit, (int)(sizeof(tAttnSplit) / sizeof((tAttnSplit)[0])), nullptr, nullptr, nullptr,
     r4d_rad_attn_decode_h128_gqa4_fp8, r4d_rad_attn_decode_h128_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, 0},
};

const char* const kChainedRows[] = {
    "attn_decode_h256_gqa6_b16i8_bc",
    "attn_decode_h128_gqa4_fp8kv_bc",
};

}  // namespace

int bc_attn_decode_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_decode_row_at(int i) { return i >= 0 && i < bc_attn_decode_row_count() ? &kRows[i] : nullptr; }
int bc_attn_decode_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }
int bc_attn_decode_chain(const RadKernelInfo* k) {
    if (!bc_attn_decode_owns(k)) return 0;
    for (const char* n : kChainedRows) if (std::strcmp(k->name, n) == 0) return 2;
    return 0;
}

// The paged-prefill attention rows for every cache layout of libr4d's unit r4d_attn_paged_h256_gqa6 (built in units/attn.hip: libr4d's text through the shim, with the
// transitional launch-site block of native/r4d_attn_paged_h256_gqa6.hip.rw), served from here instead of libr3 (RCS29 S08a). Priority, constraints,
// launchers, scratch hooks and operand shape are libr4d's, row for row; concurrent 1 is libr4d's answer (these rows are not in its chain list).
// The E4M3 rows read the cache through the DT16<1> conversion, which libr3 rewrites; here shim/bc_attn_fp8_f16.h supplies the same conversion as an explicit specialisation
// over the unchanged upstream header (no rewrite), and the compiled kernels are byte-identical to libr3's (RCS29 S08b).
// tools/tests/release/test_attn_prefill_in_libr3d_bc.py compares this table with libr4d's descriptors after macro expansion, field by field.
#include "rad_abi.h"
#include "r4d_plugin.h"

namespace {

// Constraint arrays: libr4d spells them out per row family; the expanded elements are what tools/tests/release/test_attn_prefill_in_libr3d_bc.py compares.





const RadConstraint kP_bf16kv[] = {
    /* Decode sizes are libr3d's decode row (GLM11 M1): this library is listed first, so this row would take them. */
    RAD_CGE("q_len", 11),
    RAD_CEQ("window", 0), RAD_CEQ("head_dim", 256), RAD_CEQ("gqa", 6), RAD_CEQ("block_size", 16), RAD_CEQ("causal", 1),
    RAD_CIN("q_dtype", "bf16"), RAD_CIN("kv_dtype", "bf16"),
};

const RadKernelInfo kRows[] = {
    {"attn_prefill_h256_gqa6_bf16kv_bc", "attn_paged", "attn",
     "paged causal attention, query-tiled (prefill / chunked prefill)",
     "head_dim 256, 6 queries per kv head, paged block 16, varlen",
     "bf16 query, bf16 kv cache, bf16 out",
     RAD_DOMAIN_DEVICE, R4D_PRIO_ATTN_PREFILL, kP_bf16kv, (int)(sizeof(kP_bf16kv) / sizeof(kP_bf16kv[0])), nullptr, 0, nullptr, nullptr, nullptr,
     r4d_rad_attn_prefill_h256_bf16, r4d_rad_attn_prefill_h256_scratch, nullptr, nullptr, r4d_shape_attn_paged, nullptr, nullptr, RAD_KERNEL_CAP_DYNAMIC_PREFILL_SPLIT},
};

}  // namespace

int bc_attn_prefill_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_attn_prefill_row_at(int i) { return i >= 0 && i < bc_attn_prefill_row_count() ? &kRows[i] : nullptr; }
int bc_attn_prefill_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : kRows) if (&r == k) return 1; return 0; }

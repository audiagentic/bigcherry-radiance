// DeepSeek-V4.1's element, sparse-attention and native-block GEMM rows for gfx1100 (RUM22): libr4d's own row text, not a copy. r4d_ds41_elem.inc and
// r4d_ds41_sparse.inc hold the constraints and the RadKernelInfo entries of those two units and are written to be included into a
// table (R4D_DS41_SPECS at file scope, R4D_DS41_ROWS inside the array); libr4d's r4d_rows.cpp includes them the same way. Including them
// here makes every descriptor field libr4d's by construction. Only the rows libr3d lacks are served (kKept). Only the name differs: the plugin serves a copy of each row with "_bc" appended
// (RUM32: an override library's rows never share a name; the loader accepts the same kernel name from two plugins, and a world with gfx1100
// and gfx1201 ranks loads both libraries). The launchers are the units' own, built in units/ds41_elem.hip and units/ds41_sparse.hip through the shim.
// Concurrent 1 is libr4d's answer for a row that touches only its operands and scratch; none of these launches is chained.
// tools/tests/release/test_ds41_rows_in_libr3d_bc.py pins the row names and the include structure.
#include <cstring>
#include <string>
#include <string_view>
#include <vector>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "rad_op_schemas.h"
#include "rad_row_macros.h"

namespace {

#define R4D_HAVE_GGML 1  // the native-block rows (libquant sits beside libr4d in the source tree this plugin builds against)
#define R4D_DS41_SPECS
#include "r4d_ds41_elem.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_ggml.inc"
#undef R4D_DS41_SPECS

constexpr RadKernelInfo kUpstream[] = {
#define R4D_DS41_ROWS
#include "r4d_ds41_elem.inc"
#include "r4d_ds41_sparse.inc"
#include "r4d_ds41_ggml.inc"
#undef R4D_DS41_ROWS
};

// The rows served: the ones libr3d does not have. libr3d serves the other rows of these tables on this card.
constexpr const char* kKept[] = {
    "ds41_attn_sparse_sink_d512_bf16",
    "rmsnorm_rope_roundtrip_fp8_bf16",
    "rmsnorm_rope_roundtrip_fp4_bf16",
    "embed_lookup_ggml_qk256",
    "embed_lookup_ggml_qk32",
    "gemm_nt_ggml_qk256_gemv",
    "gemm_nt_ggml_qk256_tiled",
    "gemm_nt_ggml_qk32_gemv",
    "gemm_nt_ggml_qk32_tiled",
    "logits_gemm_ggml_qk256_gemv",
    "logits_gemm_ggml_qk256_tiled",
    "logits_gemm_ggml_qk32_gemv",
    "logits_gemm_ggml_qk32_tiled",
    "moe_gemm_ggml_qk256_gemv",
    "moe_gemm_ggml_qk256_tiled",
    "moe_gemm_ggml_qk32_gemv",
    "moe_gemm_ggml_qk32_tiled",
};

constexpr bool upstream_has(const char* name) {
    for (const RadKernelInfo& r : kUpstream)
        if (std::string_view(r.name) == name) return true;
    return false;
}
constexpr bool upstream_has_all_kept() {
    for (const char* name : kKept)
        if (!upstream_has(name)) return false;
    return true;
}
static_assert(upstream_has_all_kept(), "a kept DeepSeek row is missing from libr4d's tables");

// The served table: libr4d's entries of the kept rows, each under its "_bc" name.
struct Served {
    std::vector<std::string> names;
    std::vector<RadKernelInfo> rows;
    Served() {
        for (const RadKernelInfo& r : kUpstream)
            for (const char* name : kKept)
                if (std::string_view(r.name) == name) rows.push_back(r);
        names.reserve(rows.size());
        for (RadKernelInfo& r : rows) r.name = names.emplace_back(std::string(r.name) + "_bc").c_str();
    }
};

const std::vector<RadKernelInfo>& served() {
    static const Served s;
    return s.rows;
}

}  // namespace

int bc_ds41_row_count() { return (int)served().size(); }
const RadKernelInfo* bc_ds41_row_at(int i) { return i >= 0 && i < bc_ds41_row_count() ? &served()[i] : nullptr; }
int bc_ds41_owns(const RadKernelInfo* k) { for (const RadKernelInfo& r : served()) if (&r == k) return 1; return 0; }

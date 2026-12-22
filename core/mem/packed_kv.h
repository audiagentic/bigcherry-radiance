/* Packed B16 selection and pre-allocation checks for the engine and builder. */
#pragma once

#include "rad_builder.h"

#include <cstdint>
#include <cstring>

namespace rad {

inline bool b16_kv_layout(RadKVLayout layout) {
    return layout == RAD_KVQ_B16I8;
}

inline RadKVLayout configured_b16_kv_layout(const char* name) {
    const RadKVLayout layout = rad_kvq_from_name(name);
    return b16_kv_layout(layout) ? layout : RAD_KVQ_NONE;
}

inline void set_build_kv_format(const char* name, RadBuildCtx* out) {
    out->kv_layout = configured_b16_kv_layout(name);
    out->kv_dtype = out->kv_layout != RAD_KVQ_NONE ? RAD_U8
                  : !std::strcmp(name, "i8") ? RAD_I8
                  : !std::strcmp(name, "i4r") ? RAD_I4R
                  : !std::strcmp(name, "i6r") ? RAD_I6R
                  : !std::strcmp(name, "fp8") ? RAD_F8E4M3 : RAD_BF16;
}

inline bool packed_kv_model_supported(RadKVLayout layout, const RadArchProbe& probe) {
    return b16_kv_layout(layout) && (probe.kv_layout_ok & (1u << layout)) != 0;
}

inline bool packed_kv_group_supported(const RadKVGroupDecl& d) {
    /* head_dim 256 on full groups; head_dim 128 (BC_GLM09) takes the 16/8 row, on full and sliding-window groups */
    const bool h256 = d.kind == RAD_KV_FULL && d.head_dim == 256;
    const bool h128 = (d.kind == RAD_KV_FULL || d.kind == RAD_KV_WINDOW) && d.head_dim == 128 && d.kv_layout == RAD_KVQ_B16I8;
    return b16_kv_layout(d.kv_layout) && (h256 || h128) && d.n_head_kv > 0 && d.dtype == RAD_U8;
}

/* A paged group's block covers all bound layers. Validate before multiplying so invalid
 * or overflowing declarations cannot produce a usable pool plan. */
inline int64_t packed_kv_block_bytes(const RadKVGroupDecl& d, int64_t page, int64_t layers) {
    if (!packed_kv_group_supported(d) || (page != 4 && page != 16) || layers <= 0) return 0;
    const int64_t per_head = page * bc_kv_group_row_elems(d.kv_layout, d.dtype, d.head_dim);
    if (per_head <= 0 || d.n_head_kv > INT64_MAX / per_head) return 0;
    const int64_t per_layer = per_head * d.n_head_kv;
    return layers <= INT64_MAX / per_layer ? per_layer * layers : 0;
}

}  // namespace rad

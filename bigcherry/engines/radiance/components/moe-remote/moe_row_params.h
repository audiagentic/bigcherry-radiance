#pragma once
// The geometry the helper asks the kernel registry about (RUM38): the parameters of a routed-experts GEMM selection and of a layout
// hook call. Pure (no HIP), so a host test asks the registry the same question the worker does.
//
// The int8-pair forms (IQ8R, IQR) read the engine's int8 activation pair, and their rows constrain the activation group
// (`a_group`): a registry treats a constrained key the caller left out as failing, so the helper states the group the negotiated
// shape publishes, never a literal and never an absent key.
#include "moe_remote_shm.h"
#include "rad_abi.h"

#include <cstdint>
#include <vector>

namespace r3_moe_gpu {

inline RadParam pi(const char* key, int64_t v) {
    RadParam p{};
    p.key = key; p.kind = RAD_P_INT; p.ival = v;
    return p;
}
inline RadParam ps(const char* key, const char* v) {
    RadParam p{};
    p.key = key; p.kind = RAD_P_STR; p.sval = v;
    return p;
}

/* What the parameters depend on besides the GEMM's own dimensions: the negotiated shape, the scale group the weight planes are laid out
 * in, the registry dtype, and whether the form reads the int8 pair. */
struct RowShape {
    r3::moe_shm::LayoutShape shape;
    int64_t group = 0;
    const char* dtype = "";
    bool int8_pair = false;
};

inline std::vector<RadParam> gemm_row_params(const RowShape& s, uint32_t rows, int64_t n, int64_t k, int64_t parts,
                                             const char* order, int64_t n_odd, int64_t k_odd) {
    std::vector<RadParam> params = {
        pi("M", rows), pi("N", n), pi("K", k), pi("N_odd", n_odd < 0 ? n : n_odd), pi("K_odd", k_odd < 0 ? k : k_odd),
        pi("parts", parts), pi("n_expert", s.shape.experts),
        pi("top_k", s.shape.top_k), pi("group", s.group),
        ps("a_order", order), ps("dtype", s.dtype)
    };
    if (s.int8_pair) params.push_back(pi("a_group", s.shape.act_group));
    return params;
}

inline std::vector<RadParam> layout_row_params(const RowShape& s, int64_t nr, int64_t nc, bool gate_up) {
    std::vector<RadParam> params = {
        pi("M", 1), pi("N", nr), pi("K", nc), pi("N_odd", nr), pi("K_odd", nc),
        pi("parts", gate_up ? 2 : 1), pi("n_expert", s.shape.experts),
        pi("top_k", s.shape.top_k), pi("group", s.group),
        ps("a_order", gate_up ? "token" : "sorted"), ps("dtype", s.dtype)
    };
    if (s.int8_pair) params.push_back(pi("a_group", s.shape.act_group));
    return params;
}

}  // namespace r3_moe_gpu

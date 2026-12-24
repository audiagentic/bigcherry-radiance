/* CONTRACT CHARACTERIZATION of retained mark/merge kernel decisions: bounds,
 * exact weight bits, first mark, local source and missing shadow selection.
 * The retained kernels do NOT call this header; these tests do not protect them.
 * The native replacement must satisfy this decision contract at H5.
 * No completeness, atomicity, visibility or ordering proof is provided. */
#pragma once
#include <cstdint>
#if defined(__HIPCC__)
#define R3_ROUTE_HD __host__ __device__
#else
#define R3_ROUTE_HD
#endif
namespace r3 { namespace mailbox_route_contract {
R3_ROUTE_HD constexpr bool route_in_bounds(int32_t token, uint32_t slot,
                                           uint32_t rows, uint32_t top_k) {
    return token >= 0 && uint32_t(token) < rows && slot < top_k;
}
R3_ROUTE_HD constexpr bool weight_matches(uint16_t route_weight, uint16_t router_weight) {
    return route_weight == router_weight;
}
R3_ROUTE_HD constexpr uint32_t mark_value(uint32_t helper) { return helper + 1u; }
R3_ROUTE_HD constexpr bool first_mark(uint32_t previous) { return previous == 0u; }
struct Slot {
    uint32_t remote;
    int32_t local;
    R3_ROUTE_HD constexpr bool use_local() const { return remote == 0u && local >= 0; }
    R3_ROUTE_HD constexpr bool shadow_missing() const { return remote != 0u && local < 0; }
};
}} // namespace r3::mailbox_route_contract
#undef R3_ROUTE_HD

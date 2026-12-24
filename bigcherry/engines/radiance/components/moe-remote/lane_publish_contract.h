/* Completion eligibility shared with the card-free transport contract test.
 * This predicate does not supply GPU release/acquire or stream ordering. */
#pragma once
#include <cstdint>
#if defined(__HIPCC__) || defined(__CUDACC__)
#define R3_LANE_PUBLISH_HD __host__ __device__
#else
#define R3_LANE_PUBLISH_HD
#endif
namespace r3 { namespace lane_publish {
R3_LANE_PUBLISH_HD constexpr bool permitted(uint32_t sequence, uint32_t publish_limit) {
    return sequence <= publish_limit;
}
}}
#undef R3_LANE_PUBLISH_HD

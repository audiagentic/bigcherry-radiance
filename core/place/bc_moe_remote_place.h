/* bc_moe_remote_place.h -- the placement and loading side of the BigCherry remote-expert extension point
 * (abi/bc_moe_remote.h). Header-only templates, so the planner and the bring-up call them with their own types
 * and need no further includes. */
#ifndef BC_MOE_REMOTE_PLACE_H
#define BC_MOE_REMOTE_PLACE_H

#include "bc_moe_remote.h"
#include "rad_core.h"

#include <cstdint>
#include <vector>

namespace rad {

/* The expert-tiered fill must not rank any preplaced unit. */
template<class P, class O>
inline void bc_moe_remote_rank_units(P* p, O* order) {
    for (int32_t i = 0; i < (int32_t)p->units.size(); ++i)
        if (!p->units[(size_t)i].preplaced()) order->push_back(i);
}

/* A routed expert the remote helper computes, when the engine never reads it (bc_moe_remote_skip_unit of the engine's
 * generation, found by the callers from their program's build slot): no
 * slot, no pool and no copy. It stays on the mapped tier as a placeholder the loader publishes without
 * reading; the zero-copy site keeps it out of the host-site and mixed-operand logic. Returns whether the unit
 * was taken (the planner then leaves it alone). */
template <class MU>
inline bool bc_moe_remote_pin_unit(const BcMoeRemoteGeneration* gen, int rank, MU& mu, int64_t max_tok) {
    if (mu.layer < 0 || mu.expert < 0 || !bc_moe_remote_skip_unit(gen, rank, mu.layer, mu.expert, max_tok)) return false;
    mu.tier = Tier::Mapped;
    mu.movable = false;
    mu.site = Site::DeviceZeroCopy;
    mu.reason = "computed by the remote MoE helper; never read on this rank";
    return true;
}

/* The pre-plan budget makes the same call pin_unit does: a helper-owned expert costs this rank nothing. The
 * step-cap condition is the planner's and bring-up's to enforce (0 skips it here); a cap below the largest
 * step only makes this budget generous, and the plan then reports what did not fit. */
template <class U>
inline void bc_moe_remote_mark_footprint(const BcMoeRemoteGeneration* gen, int rank, std::vector<U>& units) {
    for (U& mu : units)
        if (mu.layer >= 0 && mu.expert >= 0 && bc_moe_remote_skip_unit(gen, rank, mu.layer, mu.expert, 0)) mu.mapped = true;
}

/* Bring-up: publish a unit the planner left on the mapped tier as a never-read placeholder (the container
 * address, never dereferenced) instead of loading it. Its stored form never matters because this rank never
 * reads it, so the byte-count and direct-read checks do not apply. Returns whether it was published. */
template <class W, class E, class F, class M, class I>
inline bool bc_moe_remote_publish_placeholder(const BcMoeRemoteGeneration* gen, int rank, int64_t max_tok, W& w, const E* e,
                                              const F& file, M& mover, I index) {
    if (!e || w.tier != Tier::Mapped || w.decl.group.layer < 0 || w.decl.group.expert < 0 ||
        !bc_moe_remote_skip_unit(gen, rank, w.decl.group.layer, w.decl.group.expert, max_tok))
        return false;
    w.ptr = (void*)file.data(file.plane(*e, w.sel[0]));
    w.host_ptr = w.ptr;
    mover.publish_mapped(index, w.ptr);
    return true;
}

}  /* namespace rad */

#endif /* BC_MOE_REMOTE_PLACE_H */

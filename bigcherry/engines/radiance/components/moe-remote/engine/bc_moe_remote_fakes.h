#include "bc_moe_remote.h"

/* Architecture fixtures run without a remote helper or the engine core. */
extern "C" BcMoeRemoteGeneration* bc_moe_remote_lookup(int) { return nullptr; }
extern "C" BcMoeRemoteGeneration* bc_moe_remote_of_build(RadBuilder*) { return nullptr; }
extern "C" int bc_moe_remote_wanted(const BcMoeRemoteGeneration*, int64_t) { return 0; }
extern "C" int bc_moe_remote_wanted_upto(const BcMoeRemoteGeneration*, int64_t) { return 0; }
extern "C" int bc_moe_remote_layer_needed(const BcMoeRemoteGeneration*, int) { return 0; }
extern "C" const char* bc_moe_remote_route_observer(const BcMoeRemoteGeneration*, int) { return nullptr; }
extern "C" uint64_t bc_moe_remote_owner(const BcMoeRemoteGeneration*) { return 0; }
extern "C" int bc_moe_remote_shadow(const BcMoeRemoteGeneration*) { return 0; }
extern "C" int bc_moe_remote_mask_only(const BcMoeRemoteGeneration*) { return 0; }
extern "C" int bc_moe_remote_layer_map(BcMoeRemoteGeneration*, int, int, int, int, int, const int32_t*,
                                       const BcMoeRemoteExpert*) { return 0; }

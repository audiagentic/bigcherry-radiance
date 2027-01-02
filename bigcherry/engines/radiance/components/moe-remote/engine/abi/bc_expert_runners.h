#pragma once
// Expert runners inside the engine process (ENG29 S3): helpers/libbc_expert_runners.so, loaded by the engine when the start's
// admission lists runners. It links no rad_core: the engine's own is used, so there is one device layer and one slot table.
#include <cstddef>

extern "C" {
struct BcExpertRunners;
struct BcExpertRunner {
    const char* settings;   // helper_settings_to_json of this runner
    int device;             // HIP ordinal in the engine process
};
/* Starts every runner on a thread of its own and returns once each has published itself in the mailbox and waits for the
 * engine's maps. On failure everything started is stopped, *out is null and `why` names the runner and its card. */
int bc_expert_runners_start(const BcExpertRunner* runners, size_t count, BcExpertRunners** out, char* why, size_t why_size);
/* Stops and joins every runner. Call after the engine's last step and before its slots and libraries go. Null is allowed. */
void bc_expert_runners_stop(BcExpertRunners* runners);
}

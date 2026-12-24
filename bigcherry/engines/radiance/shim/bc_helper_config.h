/* BigCherry helper configuration. Install once, before any plugin callback or worker thread.
 * An unconfigured library belongs to the engine; its environment reads remain for RSC07.
 * There is no environment-derived helper configuration. All fields are fixed-width ABI values. */
#ifndef BC_R4D_HELPER_CONFIG_H
#define BC_R4D_HELPER_CONFIG_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct BcR4dHelperConfig {
    uint32_t struct_size;
    uint32_t native, fp16, ahalf;
    uint32_t moe_probe; /* 0 kernel, 1 no WMMA, 2 no widening; experiment only */
} BcR4dHelperConfig;
/* Returns 0 on success, -1 on invalid size/value or repeated installation. */
int bc_r4d_configure_helper(const BcR4dHelperConfig* config);
const BcR4dHelperConfig* bc_r4d_helper_config(void);
#ifdef __cplusplus
}
#endif

#ifdef BC_R4D_HELPER_CONFIG_IMPLEMENTATION
static BcR4dHelperConfig bc_helper_config;
int bc_r4d_configure_helper(const BcR4dHelperConfig* c) {
    if (!c || c->struct_size != sizeof(BcR4dHelperConfig) || bc_helper_config.struct_size ||
        c->native > 1 || c->fp16 > 1 || c->ahalf > 1 || c->moe_probe > 2)
        return -1;
    bc_helper_config = *c;
    return 0;
}
const BcR4dHelperConfig* bc_r4d_helper_config(void) {
    return bc_helper_config.struct_size ? &bc_helper_config : 0;
}
#endif
#endif

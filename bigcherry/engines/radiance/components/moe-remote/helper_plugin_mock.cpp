// A card-free kernel library for the helper's plugin-set test (helper_plugin_set_test.cpp). One source, several libraries chosen by
// -D: its name, the targets it claims, the generic marker and the importer marker, whether it carries layout callbacks, whether it
// exports the helper configuration, and the ways a library can be refused (ABI version, layout fingerprint, open). Every open
// and close appends a line to the file named by HELPER_MOCK_LOG, so the test sees lifetimes the library cannot report once it is
// unloaded. Nothing here computes: launch refuses.
#include "rad_abi.h"
#include "rad_abi_layout.h"
#ifndef MOCK_NO_CONFIGURE
#define BC_R4D_HELPER_CONFIG_IMPLEMENTATION
#endif
#include "bc_helper_config.h"
#include <cstdio>
#include <cstdlib>

#ifdef MOCK_REJECT_CONFIGURE
// Exports the configuration entry and refuses every configuration (a library that takes part and says no).
extern "C" __attribute__((visibility("default"))) int bc_r4d_configure_helper(const BcR4dHelperConfig*) { return -1; }
#endif

#ifndef MOCK_NAME
#error "MOCK_NAME"
#endif
#ifndef MOCK_TARGET
#define MOCK_TARGET "gfx1100"
#endif

namespace {
void note(const char* what) {
    if (const char* path = std::getenv("HELPER_MOCK_LOG"))
        if (FILE* f = std::fopen(path, "a")) { std::fprintf(f, "%s %s\n", MOCK_NAME, what); std::fclose(f); }
}
int launch(const RadArgs*, RadStream) { return RAD_E_UNSUPPORTED; }
int layout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*) { return 0; }
int relayout(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t) { return 0; }
const RadParamSpec kParams[] = { { "M", RAD_P_INT, RAD_REQUIRED } };
const RadOperandSpec kOperands[] = { { "a", RAD_OPD_IN, 0 }, { "y", RAD_OPD_OUT, 0 } };
const RadOpSchema kSchemas[] = {
    { "moe_gemm_ggml", kParams, 1, kOperands, 2, "mock" },
    { "moe_gemm_q", kParams, 1, kOperands, 2, "mock" },
};
const RadPluginInfo kInfo = { RAD_PLUGIN_KERNEL, MOCK_NAME, "0", "mock", MOCK_TARGET };
RadKernelInfo kRows[2];
struct Init { Init() {
    kRows[0] = {}; kRows[0].name = MOCK_NAME "_ggml"; kRows[0].op = "moe_gemm_ggml"; kRows[0].domain = RAD_DOMAIN_HOST; kRows[0].launch = launch;
    kRows[1] = {}; kRows[1].name = MOCK_NAME "_q"; kRows[1].op = "moe_gemm_q"; kRows[1].domain = RAD_DOMAIN_HOST; kRows[1].launch = launch;
#ifdef MOCK_LAYOUT
    kRows[0].layout = layout; kRows[0].relayout = relayout;
#endif
} } init;
}  // namespace

extern "C" {
#ifdef MOCK_BADABI
uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION + 7u; }
#else
uint32_t rad_plugin_abi_version(void) { return RAD_ABI_VERSION; }
#endif
#ifdef MOCK_BADLAYOUT
uint64_t rad_plugin_abi_layout(void) { return rad_abi_layout() ^ 1u; }
#else
RAD_PLUGIN_ABI_LAYOUT_EXPORT
#endif
const RadPluginInfo* rad_plugin_info(void) { return &kInfo; }
int rad_plugin_open(void) {
    note("open");
#ifdef MOCK_OPEN_FAIL
    return RAD_E_NOMEM;
#else
    return RAD_OK;
#endif
}
void rad_plugin_close(void) { note("close"); }
int rad_kernel_schema_count(void) { return 2; }
const RadOpSchema* rad_kernel_schema_at(int i) { return i >= 0 && i < 2 ? &kSchemas[i] : nullptr; }
int rad_kernel_count(void) { return 2; }
const RadKernelInfo* rad_kernel_at(int i) { return i >= 0 && i < 2 ? &kRows[i] : nullptr; }
#ifdef MOCK_GENERIC
int rad_plugin_generic(void) { return 1; }
#endif
#ifdef MOCK_USES_GENERIC
int rad_plugin_uses_generic(void) { return 1; }
#endif
}

// libr4d's grouped-GEMM launch configuration, which r4d_moe.hip's router launcher calls and libr4d defines in r4d_rows.cpp (the whole row table, which this plugin does
// not build): r4d_cfg_gemm, cfg_for in r4d_gemm_args.h. Same resolution as there (tune_i): a parameter the caller supplies wins, an absent one takes the default of libr4d's
// tGemmSkinny (wv 1, sk 0 = the shape's ladder, mb 0 = every row tile, npw 1, nt 1). tools/tests/release/test_libr4d_bc_iqr_host_hooks.py pins these defaults against
// libr3d-bc's identical function, itself pinned against r4d_rows.cpp.
#include "rad_abi.h"
#include "r4d_args.h"

extern "C" void r4d_cfg_gemm(const RadArgs* a, R4dGemmCfg* out) {
    auto key = [a](const char* k, long long deflt) {
        long long v = 0;
        return (int)(rad_args_geti(a, k, &v) ? v : deflt);
    };
    out->wv = key("wv", 1);
    out->sk = key("sk", 0);
    out->mb = key("mb", 0);
    out->npw = key("npw", 1);
    out->nt = key("nt", 1);
}

// The packed attention launcher reads the same splits override as libr4d's tAttnSplit.
// Zero selects the shape-dependent split count.
extern "C" void r4d_cfg_split(const RadArgs* a, R4dSplitCfg* out) {
    long long v = 0;
    out->splits = (int)(rad_args_geti(a, "splits", &v) ? v : 0);
}

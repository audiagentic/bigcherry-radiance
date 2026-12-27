// libr4d's launch-configuration hooks that the units built here call and libr4d defines in r4d_rows.cpp, the whole row table, which this plugin does not
// build: r4d_cfg_gemm (cfg_for in r4d_gemm_args.h, from r4d_moe.hip's router launcher) and r4d_cfg_split (split_of in r4d_attn_args.h, from the paged
// attention unit's split count). Same resolution as there (tune_i): a parameter the caller supplies (the core's tuned point, rad-kbench, a selftest)
// wins; an absent one takes the default of libr4d's tunable table: tGemmSkinny (wv 1, sk 0 = the shape's ladder, mb 0 = every row tile, npw 1, nt 1) and
// tAttnSplit (splits 0 = libr4d's split law). The defaults are pinned against r4d_rows.cpp by tools/tests/release/test_moe_w4i8_in_libr3d_bc.py, which
// also runs these functions with and without supplied parameters. Removal: RUM42 step 3.
#include "rad_abi.h"
#include <cstring>
#include "r4d_args.h"
#include "ar_tunables.h"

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

extern "C" void r4d_cfg_split(const RadArgs* a, R4dSplitCfg* out) {
    long long v = 0;
    out->splits = (int)(rad_args_geti(a, "splits", &v) ? v : 0);
}

// RCS29 S09: the prefetch row's workgroup count (the prefetch unit's launcher, libr4d's r4d_cfg_prefetch_nb: TUNE(a, tPrefetch, "nb")). A supplied "nb" wins; an absent one takes the
// default of libr4d's tPrefetch (64), pinned against the fixture by tools/tests/release/test_dense_gdn_rows_in_libr3d_bc.py.
extern "C" int r4d_cfg_prefetch_nb(const RadArgs* a) {
    long long v = 0;
    return (int)(rad_args_geti(a, "nb", &v) ? v : 64);
}

// RCS29 collectives: the all-reduce units' launch configuration, libr4d's r4d_cfg_ar and the ts_* readers (r4d_rows.cpp), over the same tAr table (ar_tunables.h). Same resolution
// as there (tune_i): a parameter the caller supplies (the core's tuned point, RADIANCE_TUNE, rad-kbench) wins; an absent one takes the table's default. Four-rank collectives
// of every size take drain 1 (a full system fence before the flag), as libr4d's. Pinned against r4d_rows.cpp by
// tools/tests/release/test_collective_rows_in_libr3d_bc.py. Removal: RUM42 step 3.
namespace {
int64_t ar_tune_i(const RadArgs* a, const char* key) {
    long long v = 0;
    if (rad_args_geti(a, key, &v)) return (int64_t)v;
    for (const RadTunable& t : tAr)
        if (!std::strcmp(t.key, key)) return t.deflt;
    return 0;
}
}  // namespace

extern "C" void r4d_cfg_ar(const RadArgs* a, R4dArCfg* out) {
    out->nblocks  = (int)ar_tune_i(a, "nblocks");
    out->nthreads = (int)ar_tune_i(a, "nthreads");
    out->drain    = (int)ar_tune_i(a, "drain");
    out->acq      = (int)ar_tune_i(a, "acq");
    out->pub      = 1;
    if (r4d_geti_or(a, "world_size", a ? a->world_size : 0) == 4)
        out->drain = 1;
}
extern "C" long r4d_cfg_ar_ts_min(const RadArgs* a) { return (long)ar_tune_i(a, "ts_min"); }
extern "C" int r4d_cfg_ar_ts_pieces(const RadArgs* a) { return (int)ar_tune_i(a, "ts_pieces"); }
extern "C" int r4d_cfg_ar_ts_pieces_low(const RadArgs* a) { return (int)ar_tune_i(a, "ts_pieces_low"); }
extern "C" long r4d_cfg_ar_ts_pieces_low_min(const RadArgs* a) { return (long)ar_tune_i(a, "ts_pieces_low_min"); }
extern "C" long r4d_cfg_ar_ts_pieces_min(const RadArgs* a) { return (long)ar_tune_i(a, "ts_pieces_min"); }
extern "C" int r4d_cfg_ar_ts_fuse(const RadArgs* a) { return (int)ar_tune_i(a, "ts_fuse"); }
extern "C" int r4d_cfg_ar_ts_duplex(const RadArgs* a) { return (int)ar_tune_i(a, "ts_duplex"); }
extern "C" int r4d_cfg_ar_ts_once(const RadArgs* a) { return (int)ar_tune_i(a, "ts_once"); }

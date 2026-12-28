#include "rad_abi.h"
#include <cstring>
#include "exchange.h"
#include "ar_tunables.h"
// RCS29 collectives: the all-reduce units' launch configuration, libr4d's r4d_cfg_ar and ts_min reader (r4d_rows.cpp) and the readers of our ts_* axes, over the tAr table of ar_tunables.h. Same resolution
// as there (tune_i): a parameter the caller supplies (the core's tuned point, RADIANCE_TUNE, rad-kbench) wins; an absent one takes the table's default. Four-rank collectives
// of every size take drain 1 (a full system fence before the flag), as libr4d's. Pinned against r4d_rows.cpp by
// tools/tests/release/test_collective_rows_in_libexchange.py. Removal: RUM42 step 3.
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

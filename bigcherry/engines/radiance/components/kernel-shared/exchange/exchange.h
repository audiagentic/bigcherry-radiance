// What the exchange libraries' sources use beyond libr4d's headers: the three-rank launches the rules add and the readers of the
// ts_* tunables (config.cpp).
#pragma once
#include "r4d_args.h"

extern "C" {
/* The three-rank two-shot with a shard table (r4d_ar_shards.h; null is the even split), a piece count (1 to
 * R4D_AR_TS_MAX_PIECES) and, with `fuse` 1, each middle step's first hop and assemble as one loop. `once` 1, host mailbox
 * only: a rank writes its reduced shard once, in its own scratch, and its peers assemble from there. */
void r4d_ar_twoshot_3rank_exact_wp(const int* shard_weights, long pieces, long fuse, long once, long peer_scratch0,
                                   long peer_scratch1, long peer_flags0, long peer_flags1, long my_scratch,
                                   long my_flags, long seq_ctrs, long slot_stride16, long inp, long out,
                                   long n_elem, long dtype, long rank, long stream, long nblocks,
                                   long nthreads, long drain, long acq, long pub);
void r4d_ar_coded3(const long* scratch, const long* flags, long local, long local_flags, long seq, long stride, long src,
                   long dst, long elements, long rank, long stream, long drain, long acq, long pub, const int* weights);

/* The three-rank exact two-shot's axes. */
int  r4d_cfg_ar_ts_pieces(const RadArgs*);
int  r4d_cfg_ar_ts_pieces_low(const RadArgs*);
long r4d_cfg_ar_ts_pieces_low_min(const RadArgs*);
long r4d_cfg_ar_ts_pieces_min(const RadArgs*);
int  r4d_cfg_ar_ts_fuse(const RadArgs*);
int  r4d_cfg_ar_ts_duplex(const RadArgs*);
int  r4d_cfg_ar_ts_once(const RadArgs*);
}

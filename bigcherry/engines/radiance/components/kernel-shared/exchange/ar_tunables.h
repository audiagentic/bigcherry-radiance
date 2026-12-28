// libr4d's all-reduce launch tunables (RCS29 collectives): tAr, the wide launch's axes, and tArLane, the narrow launch beside compute, with the values arrays they name, as libr4d
// declares them (r4d_rows.cpp), verbatim but for NELEM spelled out, with the three-rank two-shot's own ts_* axes in front. Each translation unit that includes this header has its own copy (internal linkage). The launchers
// read the chosen point through r4d_cfg_ar (config.cpp). tools/tests/release/test_collective_rows_in_libexchange.py compares both tables (key, values, default, doc, count)
// with libr4d's plus those axes.
#pragma once
#include <cstdint>
#include "rad_abi.h"

namespace {

const int64_t kArNblocks[]  = { 0, 2, 4, 8, 16, 24 };

const int64_t kArNthreads[] = { 256, 512, 1024 };

const int64_t kArDrain[]    = { 1, 3 };

const int64_t kArAcq[]      = { 0, 1 };

const int64_t kArTsMin[]    = { 0, 16384, 32768, 65536, 131072, 262144 };

const int64_t kArTsPieces[] = { 1, 2, 4, 8, 16 };
const int64_t kArTsPiecesLow[] = { 1, 2, 4 };
const int64_t kArTsPiecesLowMin[] = { 0, 24576, 32768, 40960, 45056, 49152, 53248, 61440, 73728, 98304 };

const int64_t kArTsDuplex[] = { 0, 1 };

const int64_t kArTsPiecesMin[] = { 0, 524288, 1048576, 2097152, 4194304, 8388608 };

const RadTunable tAr[] = {
  /* The ts_* axes but ts_min are ours, not libr4d's: read by the three-rank exact two-shot only. */
  { "ts_coded_min", kArTsPiecesMin, (int)(sizeof(kArTsPiecesMin) / sizeof(kArTsPiecesMin[0])), 0, "three-rank exact host BF16: minimum elements for coded duplex exchange, 0 disables" },
  { "ts_once", kArTsDuplex, (int)(sizeof(kArTsDuplex) / sizeof(kArTsDuplex[0])), 0, "host-staged three-rank exact two-shot: 1 = a rank writes its reduced shard once, in its own scratch, and peers assemble from there" },
  { "ts_pieces", kArTsPieces, (int)(sizeof(kArTsPieces) / sizeof(kArTsPieces[0])), 1, "three-rank exact two-shot: pieces a block runs as a pipeline (both link directions at once); 1 = lockstep" },
  { "ts_pieces_low", kArTsPiecesLow, (int)(sizeof(kArTsPiecesLow) / sizeof(kArTsPiecesLow[0])), 1, "three-rank exact two-shot: pieces per block below the piece floor" },
  { "ts_pieces_low_min", kArTsPiecesLowMin, (int)(sizeof(kArTsPiecesLowMin) / sizeof(kArTsPiecesLowMin[0])), 0, "three-rank exact two-shot: elements from which ts_pieces_low applies; smaller messages run in one piece" },
  { "ts_pieces_min", kArTsPiecesMin, (int)(sizeof(kArTsPiecesMin) / sizeof(kArTsPiecesMin[0])), 0, "three-rank exact two-shot: elements from which ts_pieces applies; 0 = the instance piece floor" },
  { "ts_fuse", kArTsDuplex, (int)(sizeof(kArTsDuplex) / sizeof(kArTsDuplex[0])), 0, "three-rank exact two-shot in pieces: 1 = a step sends the next piece and assembles the previous one in one loop, so both link directions carry bytes at once" },
  { "ts_duplex", kArTsDuplex, (int)(sizeof(kArTsDuplex) / sizeof(kArTsDuplex[0])), 0, "three-rank exact two-shot: 1 = the duplex link weights where the settled ones apply" },
  { "nblocks",  kArNblocks,  (int)(sizeof(kArNblocks) / sizeof(kArNblocks[0])),  0, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, (int)(sizeof(kArNthreads) / sizeof(kArNthreads[0])), 1024, "threads per block; the fused fp8 row overrides this for bit-exactness" },
  { "drain",    kArDrain,    (int)(sizeof(kArDrain) / sizeof(kArDrain[0])),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kArAcq,      (int)(sizeof(kArAcq) / sizeof(kArAcq[0])),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    (int)(sizeof(kArTsMin) / sizeof(kArTsMin[0])),    32768, "elements from which the four-rank one-shot takes the exact two-shot; 0 = never" },
};

const RadTunable tArLane[] = {
  /* The ts_* axes but ts_min are ours, not libr4d's: read by the three-rank exact two-shot only. */
  { "ts_coded_min", kArTsPiecesMin, (int)(sizeof(kArTsPiecesMin) / sizeof(kArTsPiecesMin[0])), 0, "three-rank exact host BF16: minimum elements for coded duplex exchange, 0 disables" },
  { "ts_once", kArTsDuplex, (int)(sizeof(kArTsDuplex) / sizeof(kArTsDuplex[0])), 0, "host-staged three-rank exact two-shot: 1 = a rank writes its reduced shard once, in its own scratch, and peers assemble from there" },
  { "ts_pieces", kArTsPieces, (int)(sizeof(kArTsPieces) / sizeof(kArTsPieces[0])), 1, "three-rank exact two-shot: pieces a block runs as a pipeline (both link directions at once); 1 = lockstep" },
  { "ts_pieces_low", kArTsPiecesLow, (int)(sizeof(kArTsPiecesLow) / sizeof(kArTsPiecesLow[0])), 1, "three-rank exact two-shot: pieces per block below the piece floor" },
  { "ts_pieces_low_min", kArTsPiecesLowMin, (int)(sizeof(kArTsPiecesLowMin) / sizeof(kArTsPiecesLowMin[0])), 0, "three-rank exact two-shot: elements from which ts_pieces_low applies; smaller messages run in one piece" },
  { "ts_pieces_min", kArTsPiecesMin, (int)(sizeof(kArTsPiecesMin) / sizeof(kArTsPiecesMin[0])), 0, "three-rank exact two-shot: elements from which ts_pieces applies; 0 = the instance piece floor" },
  { "ts_fuse", kArTsDuplex, (int)(sizeof(kArTsDuplex) / sizeof(kArTsDuplex[0])), 0, "three-rank exact two-shot in pieces: 1 = a step sends the next piece and assembles the previous one in one loop, so both link directions carry bytes at once" },
  { "ts_duplex", kArTsDuplex, (int)(sizeof(kArTsDuplex) / sizeof(kArTsDuplex[0])), 0, "three-rank exact two-shot: 1 = the duplex link weights where the settled ones apply" },
  { "nblocks",  kArNblocks,  (int)(sizeof(kArNblocks) / sizeof(kArNblocks[0])),  8, "blocks in the grid. 0 = scale with the message and clamp" },
  { "nthreads", kArNthreads, (int)(sizeof(kArNthreads) / sizeof(kArNthreads[0])), 256, "threads per block" },
  { "drain",    kArDrain,    (int)(sizeof(kArDrain) / sizeof(kArDrain[0])),    3, "store-drain wait before the flag: 3 = s_wait_storecnt, 1 = vmcnt" },
  { "acq",      kArAcq,      (int)(sizeof(kArAcq) / sizeof(kArAcq[0])),      0, "acquire fence after the flag read" },
  { "ts_min",   kArTsMin,    (int)(sizeof(kArTsMin) / sizeof(kArTsMin[0])),    32768, "unused here (tAr says why it is declared)" },
};

}  // namespace

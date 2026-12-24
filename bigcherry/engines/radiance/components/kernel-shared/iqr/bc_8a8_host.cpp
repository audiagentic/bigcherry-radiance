// The host rules the owned IQR GEMM source (bc_iqr_gemm.hip) asks of libr4d's int8 GEMM unit: the narrow tile's wave count, its
// split-K rule and the split's finisher counters. Until RCS29 S03b they were read from libr3.so/libr4d.so; they are compiled here
// (the plugin no longer looks anything up in another library). The arithmetic and constants are libr4d's r4d_gemm_i8a8.hip (origins.toml):
// narrow_mw, narrow_fk, narrow_ksplit and split_ctr, with the unit's two diagnostics left out (the R4D_F8_MWLOG shape log and the
// selftest's split-waves pin, neither of which a served engine uses).
#include "rad_abi.h"
#include "r4d_keyed.h"

#include <cstddef>
#include <cstdint>

namespace {

constexpr uint32_t kBlock = 128;          // the scale block
constexpr uint32_t kFKNarrow = 256;       // the narrow tile's K width
constexpr uint32_t kSplitTarget = 128u;   // the waves the split aims for
constexpr uint32_t kSplitThinCap = 64u;
constexpr uint32_t kMaxCtr = 8192;        // finisher counters, one per grid.x column

uint32_t narrow_mw(uint32_t n, uint32_t m) {
    uint32_t mw = 4u;
    if (m > 16u && (n % 128u) == 0u) mw = 8u;
    if (m > 32u && n >= 2048u && (n % 256u) == 0u) mw = 16u;
    return mw;
}

inline uint32_t narrow_fk(uint32_t K) { return (K % kFKNarrow == 0u) ? kFKNarrow : 128u; }

}  // namespace

unsigned int* bc_8a8_split_ctr(RadStream s, const void* out);
uint32_t bc_8a8_narrow_mw(uint32_t n, uint32_t m);
uint32_t bc_8a8_narrow_ksplit(uint32_t N, uint32_t K, uint32_t M, uint32_t* ck, uint32_t target);

uint32_t bc_8a8_narrow_mw(uint32_t n, uint32_t m) { return narrow_mw(n, m); }

uint32_t bc_8a8_narrow_ksplit(uint32_t N, uint32_t K, uint32_t M, uint32_t* ck_out, uint32_t target) {
    *ck_out = 0;
    const uint32_t mw = narrow_mw(N, M);
    const uint32_t fm = mw * 16u;   // the narrow tile is one M tile a wave
    const uint32_t gx = (N + fm - 1) / fm;              // the M grid runs over the weight rows
    if (K < 512u || gx * mw >= target) return 1;
    const uint32_t want = (target + gx * mw - 1) / (gx * mw);
    uint32_t ckw = ((K / want) + kBlock - 1u) / kBlock * kBlock;
    if (ckw < kBlock) ckw = kBlock;
    uint32_t k2 = (K + ckw - 1) / ckw;
    if (k2 > kSplitThinCap && (uint64_t)N * M < 8192) k2 = kSplitThinCap;
    if (k2 < 2) return 1;
    const uint32_t fk = narrow_fk(K);
    uint32_t ck = ((K + k2 - 1) / k2 + fk - 1u) / fk * fk;
    k2 = (K + ck - 1) / ck;
    if (k2 < 2) return 1;
    *ck_out = ck;
    return k2;
}

/* One counter block per (stream, output), zeroed once and kept zero by the finisher, freed with its output's memory
 * (rad_plugin_freed, from r4d_keyed.hip). */
unsigned int* bc_8a8_split_ctr(RadStream s, const void* out) {
    return r4d::keyed_block(r4d::Keyed::SplitI8, s, out, (size_t)kMaxCtr * sizeof(unsigned int));
}

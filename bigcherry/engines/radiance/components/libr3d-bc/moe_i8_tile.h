// The stored form of an int8 routed-expert weight in libr3d-bc: tiles of kTileRows rows by kTilePassBytes bytes, each tile contiguous.
//
// The grouped expert GEMM streams a weight a K pass at a time: a block's tile of rows reads kTilePassBytes of each row per pass. Stored
// row-major, those rows are a whole K row (2 KB at K 2048) apart, and the card serves such a pattern at about a third of the rate it
// serves the same bytes contiguous (docs/design/radiance-speed-slices-20261216.md, slice 3a). Stored in tiles, a pass is one
// kTileRows * kTilePassBytes run. Only the placement of bytes differs; every product and its order are the row-major kernel's.
//
// Offset of element (row, col) of a weight of K columns: tiles run along K within a row band, bands one after another:
//     ((row / R) * (K / P) + col / P) * (R * P) + (row % R) * P + col % P.
// Read by the layout hooks (moe_i8_tile_layout.cpp) and, through native/r4d_moe.hip.rw, by the kernel, so the two cannot disagree.
#pragma once
#include <cstddef>
#include <cstdint>

#ifdef __HIPCC__
#define BC_I8_TILE_FN __host__ __device__ __forceinline__
#else
#define BC_I8_TILE_FN inline
#endif

namespace bc_i8_tile {

constexpr uint32_t kTileRows = 64;       // rows of a tile: the decode GEMM's column tile (FN of its NTL = 4 instantiation)
constexpr uint32_t kTilePassBytes = 128; // bytes of a row in a tile: one scale group, the GEMM's K pass (FK)

constexpr size_t kTileBytes = (size_t)kTileRows * kTilePassBytes;

BC_I8_TILE_FN size_t offset(uint32_t row, uint32_t col, uint32_t K) {
    return ((size_t)(row / kTileRows) * (K / kTilePassBytes) + col / kTilePassBytes) * kTileBytes +
           (size_t)(row % kTileRows) * kTilePassBytes + col % kTilePassBytes;
}

// Whether a GEMM instantiation reads this form: the int8 expert weight (I8). Its column tile (FN rows) and K pass (FK bytes) must be whole
// tiles, or a block's pass would straddle tiles it did not mean to; the kernel's own constants are checked here, not retyped.
template <bool I8, uint32_t FN, uint32_t FK>
BC_I8_TILE_FN constexpr bool is_tiled() {
    static_assert(!I8 || (FN % kTileRows == 0 && FK % kTilePassBytes == 0), "the expert GEMM's tile does not divide the stored tiles");
    return I8;
}

}  // namespace bc_i8_tile

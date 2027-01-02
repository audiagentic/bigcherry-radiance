// The tiled stored form of moe_gemm_i8a8_bc's expert codes (moe_i8_tile.h). The planes, their encoding and the scales are libr4d's
// (r4d_rad_layout_moe_i8 judges them; the scale plane stays as stored); this only places the code bytes.
#include <cstdint>
#include <cstring>
#include "rad_abi.h"
#include "r4d_plugin.h"
#include "moe_i8_tile.h"

namespace {

// The operand the GEMM reads as codes: 2, and 6 for the odd class (libr4d's moe_view maps 6/7 onto 2/3).
bool is_codes(int operand) { return operand == 2 || operand == 6; }

// One expert's plane: [N rows][K bytes] as the container holds it; N and K whole tiles.
int plane_geometry(const RadTensor& t, int64_t* N, int64_t* K) {
    if (t.rank != 2) return RAD_E_SHAPE;
    *N = t.shape[0];
    *K = t.shape[1];
    if (*N <= 0 || *K <= 0 || *N % bc_i8_tile::kTileRows || *K % bc_i8_tile::kTilePassBytes) return RAD_E_SHAPE;
    // bc_i8_tile::offset takes 32-bit rows and columns, and N * K is the size of the destination.
    if (*N > (int64_t)UINT32_MAX || *K > (int64_t)UINT32_MAX || *N > INT64_MAX / *K) return RAD_E_SHAPE;
    return RAD_OK;
}

}  // namespace

extern "C" int bc_rad_layout_moe_i8_tile(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                         const RadTensor* pl, int n, RadLayout* out) {
    const int rc = r4d_rad_layout_moe_i8(p, n_p, operand, enc, sel, pl, n, out);
    if (rc != RAD_E_UNSUPPORTED || !is_codes(operand)) return rc;   // the scales, or a refusal: libr4d's answer
    int64_t N = 0, K = 0;
    const int g = plane_geometry(pl[0], &N, &K);
    if (g != RAD_OK) return g;
    if (!out) return RAD_E_INVAL;
    std::memset(out, 0, sizeof *out);
    out->tag = "bc.moe_i8.tile64x128";
    out->dtype = pl[0].dtype;
    out->rank = 2;
    out->shape[0] = N;
    out->shape[1] = K;
    out->align = 256;
    out->bytes = N * K;
    return RAD_OK;
}

extern "C" int bc_rad_relayout_moe_i8_tile(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                           const RadTensor* pl, int n, void* dst, int64_t dst_bytes) {
    RadLayout L;
    const int rc = bc_rad_layout_moe_i8_tile(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (dst_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)pl[0].data;
    uint8_t* d = (uint8_t*)dst;
    const int64_t N = L.shape[0], K = L.shape[1];
    for (int64_t r = 0; r < N; ++r)
        for (int64_t c = 0; c < K; c += bc_i8_tile::kTilePassBytes)
            std::memcpy(d + bc_i8_tile::offset((uint32_t)r, (uint32_t)c, (uint32_t)K), s + r * K + c, bc_i8_tile::kTilePassBytes);
    return RAD_OK;
}

extern "C" int bc_rad_unrelayout_moe_i8_tile(const RadParam* p, int n_p, int operand, const RadEncoding* enc, const int* sel,
                                             const void* src, int64_t src_bytes, const RadTensor* pl, int n) {
    RadLayout L;
    const int rc = bc_rad_layout_moe_i8_tile(p, n_p, operand, enc, sel, pl, n, &L);
    if (rc != RAD_OK) return rc;
    if (src_bytes != L.bytes || !pl[0].data) return RAD_E_SHAPE;
    const uint8_t* s = (const uint8_t*)src;
    uint8_t* d = (uint8_t*)pl[0].data;
    const int64_t N = L.shape[0], K = L.shape[1];
    for (int64_t r = 0; r < N; ++r)
        for (int64_t c = 0; c < K; c += bc_i8_tile::kTilePassBytes)
            std::memcpy(d + r * K + c, s + bc_i8_tile::offset((uint32_t)r, (uint32_t)c, (uint32_t)K), bc_i8_tile::kTilePassBytes);
    return RAD_OK;
}

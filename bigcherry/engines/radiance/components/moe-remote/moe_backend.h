// Expert-execution backend contract for the remote-MoE helper (RCS05, RAD11).
//
// The helper (transport, lanes, scheduling, expert ownership) is model- and format-independent. What differs per weight format and
// per GPU architecture - how an expert is sized and laid out, and the kernels that run it - sits behind this contract, so a new format
// (int8) or a new architecture (RDNA2) is a new backend and not an edit to the helper.
//
// This header is plain C-compatible data and pure functions: no HIP, no radiance headers, no allocation. It is what the helper's
// ownership and sizing logic and the offline tests share. Every size is computed with checked 64-bit arithmetic and a failure is a
// negative value, never a wrapped number.
#pragma once

#include <cstdint>
#include <cstring>

#define MOE_BACKEND_ABI 1

enum MoeWeightFormat : uint32_t {
    MOE_FMT_NONE = 0,
    MOE_FMT_MXFP4_UP = 6,       // ungated up/down, OCP E2M1 and one E8M0 per 32 columns
    MOE_FMT_IQ8R = 3,          // signed INT8, BF16 scales per 128 columns, fwht128
    MOE_FMT_W4NL64 = 1,         // 4-bit nonlinear codes, one E4M3 scale per 64 columns (Flash-Next, "w4nl64a8h")
    MOE_FMT_IQ2_XXS = 4,       // native ggml packed blocks; geometry supplied by libquant
    MOE_FMT_IQR = 5,           // IQR-V4: trellis-coded u4 codes, f32 scale a row, one trellis table a matrix (layout_id = table bits), fwht128
};

enum MoeActivationFormat : uint32_t {
    MOE_ACT_NONE = 0,
    MOE_ACT_I8_GROUP = 4,
    MOE_ACT_FP8_E4M3_GROUP = 1, // E4M3 activations with a group scale (the W4 path's "a8h")
    MOE_ACT_FP16 = 2,
    MOE_ACT_BF16 = 3,
};

enum MoeScaleDtype : uint32_t {
    MOE_SCALE_NONE = 0,
    MOE_SCALE_E4M3 = 1, // 1 byte
    MOE_SCALE_E8M0 = 2, // 1 byte
    MOE_SCALE_F16 = 3,  // 2 bytes
    MOE_SCALE_BF16 = 4, // 2 bytes
    MOE_SCALE_F32 = 5,  // 4 bytes
};

// A model's expert geometry, read from the container (RCS09); never a compile-time model constant.
struct MoeShape {
    uint32_t layers, experts, hidden, top_k;
    uint32_t intermediate;     // per-expert intermediate width (gate and up are each this wide)
    uint32_t shared_experts;
    uint32_t max_rows;         // largest step handed off (a runtime setting)
};

struct MoeWeightDesc {
    uint32_t format;           // MoeWeightFormat
    uint32_t activation;       // MoeActivationFormat the backend will be fed
    uint32_t scale_dtype;      // MoeScaleDtype
    uint32_t block_n, block_k; // scale tile (IQ8R); block_k is the group width for W4NL64
    uint32_t layout_id;        // backend-private physical layout selector
};

// One expert as the container describes it: the two matrices every MoE expert has.
struct MoeExpertDesc {
    MoeWeightDesc weight;
    uint64_t gu_rows, gu_cols; // gate+up fused: rows = 2 * intermediate, cols = hidden
    uint64_t dn_rows, dn_cols; // down: rows = hidden, cols = intermediate
    // IQR-V4 only (0 otherwise): the rows one trellis state runs through in each matrix (the trellis plane's block rows). The
    // container stores one per matrix, derived from its shape (gate+up 128, down 256 in Qwen4), and a decode row reads it per matrix.
    uint32_t gu_run = 0, dn_run = 0;
};

enum MoeStatus : int {
    MOE_OK = 0,
    MOE_UNSUPPORTED_FORMAT = -1,
    MOE_BAD_GEOMETRY = -3,
    MOE_OVERFLOW = -4,
};

namespace r3::moe_backend {

constexpr uint32_t kW4Group = 64;
// IQR-V4 (the container's `tcq` quantiser): per matrix [rows, cols], five planes -- `codes` u4 (rows*cols/2), `scale` f32 a row, `trellis` (a table of
// 1 << tcq bytes, tcq = MoeWeightDesc::layout_id, 16 in every shipped container), `trellis.mad` (two u32 words) and `scale.col` (an f32 a 128 columns).
// Measured against Qwen4-35B-A3B's container: gate+up [1024, 2048] 1,118,280 bytes, down [2048, 512] 598,040.
constexpr uint32_t kIqrColumnGroup = 128;
constexpr uint32_t kIqrMadBytes = 8;
constexpr uint32_t kIqrTableBitsMin = 8, kIqrTableBitsMax = 24;

inline bool mul_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (a && b > UINT64_MAX / a) return false;
    *out = a * b;
    return true;
}
inline bool add_ok(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > UINT64_MAX - a) return false;
    *out = a + b;
    return true;
}

inline uint32_t scale_bytes(uint32_t dtype) {
    switch (dtype) {
        case MOE_SCALE_E4M3: case MOE_SCALE_E8M0: return 1;
        case MOE_SCALE_F16: case MOE_SCALE_BF16: return 2;
        case MOE_SCALE_F32: return 4;
        default: return 0;
    }
}

// Bytes of one matrix [rows, cols] in this weight format, or a MoeStatus (negative) when the geometry does not fit the format.
inline int64_t matrix_bytes(const MoeWeightDesc& w, uint64_t rows, uint64_t cols) {
    if (!rows || !cols) return MOE_BAD_GEOMETRY;
    uint64_t codes = 0, scales = 0, n = 0;
    switch (w.format) {
        case MOE_FMT_MXFP4_UP:
            if (w.activation != MOE_ACT_BF16 || w.scale_dtype != MOE_SCALE_E8M0 ||
                w.block_n != 1 || w.block_k != 32 || w.layout_id || cols % w.block_k)
                return MOE_BAD_GEOMETRY;
            if (!mul_ok(rows, cols / 2, &codes) || !mul_ok(rows, cols / w.block_k, &scales))
                return MOE_OVERFLOW;
            break;
        case MOE_FMT_W4NL64:
            if (cols % kW4Group || !mul_ok(rows, cols, &n) || (n & 1)) return MOE_BAD_GEOMETRY;
            codes = n / 2;                                              // two 4-bit codes per byte
            if (!mul_ok(rows, cols / kW4Group, &scales)) return MOE_OVERFLOW;
            scales *= scale_bytes(w.scale_dtype ? w.scale_dtype : MOE_SCALE_E4M3);
            break;
        case MOE_FMT_IQ2_XXS:
            if (!w.block_k || !w.layout_id || cols % w.block_k) return MOE_BAD_GEOMETRY;
            if (!mul_ok(rows, cols / w.block_k, &n) || !mul_ok(n, w.layout_id, &codes)) return MOE_OVERFLOW;
            break;
        case MOE_FMT_IQ8R: {
            if (w.block_n != 1 || w.block_k != 128 || w.scale_dtype != MOE_SCALE_BF16 || cols % w.block_k)
                return MOE_BAD_GEOMETRY;
            if (!mul_ok(rows, cols, &codes) || !mul_ok(rows, cols / w.block_k, &scales) ||
                !mul_ok(scales, scale_bytes(w.scale_dtype), &scales)) return MOE_OVERFLOW;
            break;
        }
        case MOE_FMT_IQR: {
            if (w.scale_dtype != MOE_SCALE_F32 || w.block_n != 1 || w.layout_id < kIqrTableBitsMin || w.layout_id > kIqrTableBitsMax ||
                cols % kIqrColumnGroup) return MOE_BAD_GEOMETRY;
            if (!mul_ok(rows, cols, &n)) return MOE_OVERFLOW;
            codes = n / 2;
            uint64_t side = 0;
            if (!mul_ok(rows, 4, &scales)) return MOE_OVERFLOW;
            // the table, `trellis.mad` and `scale.col` are charged with the scales: they are not per-element planes
            if (!add_ok(scales, 1ull << w.layout_id, &scales) || !add_ok(scales, kIqrMadBytes, &scales)) return MOE_OVERFLOW;
            side = 4ull * (cols / kIqrColumnGroup);
            if (!add_ok(scales, side, &scales)) return MOE_OVERFLOW;
            break;
        }
        default:
            return MOE_UNSUPPORTED_FORMAT;
    }
    uint64_t total = 0;
    if (!add_ok(codes, scales, &total) || total > (uint64_t)INT64_MAX) return MOE_OVERFLOW;
    return (int64_t)total;
}

// Bytes the container holds for one expert, with no GPU allocation. Negative is a MoeStatus.
inline int64_t expert_bytes(const MoeExpertDesc& e) {
    const int64_t gu = matrix_bytes(e.weight, e.gu_rows, e.gu_cols);
    if (gu < 0) return gu;
    const int64_t dn = matrix_bytes(e.weight, e.dn_rows, e.dn_cols);
    if (dn < 0) return dn;
    uint64_t t = 0;
    if (!add_ok((uint64_t)gu, (uint64_t)dn, &t) || t > (uint64_t)INT64_MAX) return MOE_OVERFLOW;
    return (int64_t)t;
}

// The expert geometry a shape implies: gate+up fused over [2 * intermediate, hidden], down over [hidden, intermediate].
inline MoeExpertDesc expert_for(const MoeShape& s, const MoeWeightDesc& w) {
    MoeExpertDesc e{};
    e.weight = w;
    e.gu_rows = (w.format == MOE_FMT_MXFP4_UP ? 1ull : 2ull) * s.intermediate; e.gu_cols = s.hidden;
    e.dn_rows = s.hidden;              e.dn_cols = s.intermediate;
    return e;
}

// A card type's backend, as data (RAD23): the weight formats its kernels run. Which card types exist, and which formats each runs, is
// engines/radiance/archs.yaml; the launcher and the harness pass the list to the helper (R3_MOE_WORKER_FORMATS). Nothing here names an
// architecture - the plugin the helper loads for its card is checked against that card when it is opened.
struct Backend {
    char name[32];             // the card's architecture, for messages
    uint32_t formats;          // bit per MoeWeightFormat
};

inline const char* format_name(uint32_t fmt) {
    if (fmt == MOE_FMT_MXFP4_UP) return "mxfp4_up";
    return fmt == MOE_FMT_IQ8R ? "iq8r" : fmt == MOE_FMT_W4NL64 ? "w4nl64" : fmt == MOE_FMT_IQ2_XXS ? "iq2_xxs" : fmt == MOE_FMT_IQR ? "iqr" : "unrecognised";
}

// "w4nl64,iq8r" -> a format mask. False (mask untouched) on an empty list, an unknown name or a repeat.
inline bool parse_formats(const char* text, uint32_t* mask) {
    if (!text || !*text || !mask) return false;
    uint32_t m = 0;
    for (const char* p = text;;) {
        const char* e = p;
        while (*e && *e != ',') ++e;
        uint32_t bit = 0;
        static const uint32_t kKnown[] = {MOE_FMT_W4NL64, MOE_FMT_IQ8R, MOE_FMT_IQ2_XXS, MOE_FMT_IQR, MOE_FMT_MXFP4_UP};
        for (uint32_t f : kKnown) {
            const char* n = format_name(f);
            if ((size_t)(e - p) == std::strlen(n) && std::strncmp(p, n, (size_t)(e - p)) == 0) bit = 1u << f;
        }
        if (!bit || (m & bit)) return false;
        m |= bit;
        if (!*e) break;
        p = e + 1;
    }
    *mask = m;
    return true;
}

// Whether the device layout of an expert takes exactly the contract's bytes. Every format but IQR does. The IQR kernel library lays
// the trellis table out in its own padded, aligned form, so its size is the library's, and only an upper bound is known to the contract
// (the container's stored planes): the layout may take fewer bytes, never more.
inline bool size_is_exact(uint32_t fmt) { return fmt != MOE_FMT_IQR; }

// Whether a device layout of `layout` bytes is the size the contract of `contract` bytes allows for `fmt`.
inline bool layout_fits(uint32_t fmt, int64_t contract, int64_t layout) {
    if (contract <= 0 || layout <= 0) return false;
    return size_is_exact(fmt) ? layout == contract : layout <= contract;
}

// Whether the backend can run this combination. Called before ownership is chosen, so an unsupported model is refused with a reason
// instead of failing at its first expert.
inline int probe(const Backend& b, const MoeShape& s, const MoeWeightDesc& w) {
    if (!s.layers || !s.experts || !s.hidden || !s.top_k || !s.intermediate || s.top_k > s.experts) return MOE_BAD_GEOMETRY;
    if (w.format == MOE_FMT_NONE || w.format >= 32 || !((b.formats >> w.format) & 1u)) return MOE_UNSUPPORTED_FORMAT;
    const int64_t bytes = expert_bytes(expert_for(s, w));
    return bytes < 0 ? (int)bytes : MOE_OK;
}

}  // namespace r3::moe_backend

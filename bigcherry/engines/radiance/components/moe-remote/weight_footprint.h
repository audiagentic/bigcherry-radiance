#pragma once
// RUM26 S1a: the resident bytes of one expert, taken from the selected row's layout (moe_remote_gpu.h plan_weight) once, before any
// slot is admitted, instead of format arithmetic in the helper. Pure host code: no HIP.
#include <cstddef>
#include <cstdint>
#include <initializer_list>

namespace r3::weight_footprint {

// The arena places every operand on 256 bytes; slot_bytes() and the loader's arena_take() must round the same way.
inline size_t arena_round(int64_t n) { return ((size_t)(n > 0 ? n : 1) + 255u) & ~(size_t)255u; }

// What the layout answered for one matrix of the container: its stored shape and the device bytes of the weight operand and of
// the scale operand (scale 0 when the format has none, as IQ2).
struct Matrix {
    int64_t rows = 0, cols = 0, code = 0, scale = 0;
};

class Footprint {
public:
    // gate/up and down as planned from the first expert that has both. A layout that answers no weight bytes is refused.
    bool prime(const Matrix& gate_up, const Matrix& down) {
        primed_ = false;
        for (const Matrix* m : {&gate_up, &down})
            if (m->rows <= 0 || m->cols <= 0 || m->code <= 0 || m->scale < 0) return false;
        matrix_[0] = gate_up;
        matrix_[1] = down;
        return primed_ = true;
    }
    bool primed() const { return primed_; }
    // The sizes of an entry of this shape; refused before priming and for any other shape (experts of one container share it).
    bool sizes(bool gate_up, int64_t rows, int64_t cols, int64_t* code, int64_t* scale) const {
        if (!primed_ || !code || !scale) return false;
        const Matrix& m = matrix_[gate_up ? 0 : 1];
        if (rows != m.rows || cols != m.cols) return false;
        *code = m.code;
        *scale = m.scale;
        return true;
    }
    // Arena bytes of an expert slot: each operand rounded on its own (never the rounded sum); 0 when the sum would overflow.
    static uint64_t slot_bytes(int64_t gu_code, int64_t gu_scale, int64_t dn_code, int64_t dn_scale) {
        uint64_t total = 0;
        for (const uint64_t add : {(uint64_t)arena_round(gu_code), gu_scale ? (uint64_t)arena_round(gu_scale) : 0,
                                   (uint64_t)arena_round(dn_code), dn_scale ? (uint64_t)arena_round(dn_scale) : 0}) {
            if (add > UINT64_MAX - total) return 0;
            total += add;
        }
        return total;
    }

private:
    Matrix matrix_[2];
    bool primed_ = false;
};

} // namespace r3::weight_footprint

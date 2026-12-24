// libr2's W4NL64 many-row row (r2_w4_rows.hip): the host-only launch contract.
//
// Parameter admission, the explicit moe_gemm_q schema positions, the live operand preflight, the GU part mapping and the form
// by M. What validate() admits runs on the rows kernels; the row sends everything else to libr4d's moe_gemm_w4a8 row.
//   - envelope: dtype w4nl64a8h, group 128, 1 <= M <= 4096, 1 <= n_expert <= 512, 1 <= top_k <= 16, a_order token|sorted,
//     explicit parts / N_odd / K_odd, N and N_odd multiples of 256, K and K_odd of 128;
//   - forms: Gemv inside the card's measured band of M (kernel-shared/w4/w4_gemv_bands.h, per class; none for a card without an entry), else GU
//     (token, parts 2) OutputLane up to 309, Quad16 above; DN (sorted, parts 1) OutputLane up to 922, Quad16 above.
// The OutputLane/Quad16 crossovers are the RAD46 measured kernel latencies on gfx1030, interpolated between 64 and 2048 rows. The
// The Gemv bands are derived from the harness tables by tools/lab/radiance/w4_gemv_bands.py, not typed here.
#pragma once

#include "rad_abi.h"  // RadParam, RadArgs, RadTensor, the RAD_* status codes
#include "../kernel-shared/w4/w4_gemv_bands.h"

namespace r2_w4 {

// The admission envelope.
constexpr int kGroup = 128;    // "group = 128"
constexpr int kMaxM = 4096;    // "1 <= M <= 4096"
constexpr int kMaxExpert = 512;  // "1 <= n_expert <= 512"
constexpr int kMaxTopK = 16;   // "1 <= top_k <= 16"
constexpr int kNDiv = 256;     // "N,N_odd positive and divisible by 256"
constexpr int kKDiv = 128;     // "K,K_odd positive and divisible by 128"
constexpr int kGuParts = 2;    // the GU rows hold two stacked parts (fused gate/up)
constexpr int kDnParts = 1;    // the DN rows hold one

// The last M that takes OutputLane; the Gemv band is the card's (w4_gemv::bands_for).
// The Gemv form stages one activation row in LDS as f16 plus its group scales: 2 K + 4 K / 128 bytes. It is taken only while that
// fits in kGemvLdsBudget, the 32 KiB every target arch offers a block without an opt-in.
constexpr int kGemvLdsBudget = 32 * 1024;
constexpr int kGuCrossover = 309;
constexpr int kDnCrossover = 922;

enum class W4Class { Gu, Dn };  // GU: fused gate/up over token rows. DN: down over routed rows.
enum class W4Form { Gemv, OutputLane, Quad16 };

struct Geometry {
    // The admitted parameters, checked. long long: the schema's parameters are long long, and the
    // narrowing checks below name where they stop fitting a 32-bit grid value.
    long long M, N, K, n_expert, top_k, group, a_group;
    long long N_odd, K_odd, parts;  // explicit: these rows take no op defaults for them
    const char* a_order;  // "token" (Gu) or "sorted" (Dn)
    const char* dtype;    // "w4nl64a8h"
    W4Class cls;
    // Derived, checked. T/Arows start nominal; validate replaces them with live bounds.
    long long Nmax, Kmax;      // the wider class
    long long Kmax_groups;     // Kmax / 128: the a_scale width
    long long T;               // nominal routed rows: M * top_k
    long long Arows;           // nominal activation rows: M (token) or T (routed)
    W4Form form;               // the band decision for M
    // Live operand extents, set by validate() only: the grids and stores use these, not the
    // band M.
    long long y_rows, y_pitch, a_rows, a_pitch, a_width, as_rows, as_width;
};

// The explicit schema positions. The rows take the existing moe_gemm_q unchanged
// (libr4d/r4d_rows.cpp, pMoeGemmQ and oMoeGemmQ); these tables are the rows' view of it: the
// same keys, order, roles and optionality. Admission separately requires explicit N_odd, K_odd
// and parts so missing odd-class geometry is rejected before selection. a_group stays
// optional: absent means 128, supplied values other than 128 fail preflight.
struct ParamSpec { const char* key; int type; int required; };
struct OperandSpec { const char* name; int role; int optional; };
int n_params();
const ParamSpec* param_at(int i);
int n_operands();
const OperandSpec* operand_at(int i);

// Parameter-only admission. Fills `out` (the live extents stay zero) and returns RAD_OK or a
// negative naming the refused rule: RAD_E_INVAL for a missing or mistyped required parameter,
// RAD_E_SCHEMA for a missing explicit N_odd / K_odd / parts, RAD_E_DTYPE for a dtype these rows
// do not admit (the INT8 form included), RAD_E_UNSUPPORTED for an unknown a_order or a
// non-128 a_group, RAD_E_SHAPE for an envelope violation.
int geometry(const RadParam* p, int n_p, const w4_gemv::ArchBands* bands, Geometry* out);

// Structural host preflight: geometry, live extents, alignment and pitches. Returns RAD_OK or negative (RAD_E_INVAL /
// RAD_E_DTYPE / RAD_E_SHAPE / RAD_E_STRIDE / RAD_E_ALIGN as named in the checks below). Nothing is enqueued.
int validate(const RadArgs* a, const w4_gemv::ArchBands* bands, Geometry* out);

// The operand forms the kernels read: validate() plus pointer-table weights and the activation scales at the activation's own pitch.
bool takes(const RadArgs* a, const w4_gemv::ArchBands* bands, Geometry* out);

// The dynamic LDS bytes the Gemv form needs for K.
long long gemv_lds_bytes(long long K);

// The form for M rows over K columns: Gemv inside the class's band of `bands` (none when null) while its LDS row fits, else OutputLane up to
// the class crossover, Quad16 above.
W4Form form_for(W4Class cls, long long M, long long K, const w4_gemv::ArchBands* bands);

// The GU part mapping: weight row p * (Nclass / parts) + j writes output column
// p * (Nmax / parts) + j; a narrower class fills the leading columns of each part and the rows
// after are zero (part_pad). `parts` is the row's (1 for DN, 2 for GU). Returns the value, or
// sets *ok to 0 on a range or overflow violation (a column that would not fit a 32-bit grid).
long long part_column(long long p, long long j, long long Nmax, long long Nclass, int parts, bool* ok);
long long part_pad(long long Nmax, long long Nclass, int parts, bool* ok);

}  // namespace r2_w4

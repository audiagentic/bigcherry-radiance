// The E4M3 to f16 conversion of the gfx11 attention kernels, as an explicit specialisation over libr4d's unchanged r4d_dt16.h (RCS29 S08b).
//
// libr4d's fp8x8_to_16x4w<D> widens eight E4M3 codes to four f16 (or bf16) fragment words through the f32 conversion builtin, which gfx11 lacks. For the f16
// instantiation (DT16<1>) every E4M3 value is exactly a binary16 value, so bcg_e4m3_f16.h converts the bits directly, two codes a dword, no branches
// (RAD53 measured this together with the O_KLATE drop that rad0056 carries; the conversion's own share is not isolated). The bf16 instantiation keeps the
// upstream body.
//
// What is established where: bcg_e4m3_f16_test (host, tools/tests/release/test_attn_fp8_f16.py) proves the header's bits against an independent exact
// reference for all 256 codes and every packed pair, the NaN code S.1111.111 included (0x7e00 | sign). That the device code of the kernels is the same
// as libr3's direct form is established by the byte-identical device asm of all 123 kernels of the unit (docs/evidence/2026-12-08-rcs29-attn-prefill-e4m3),
// not independently against hardware.
//
// How it is wired: r4d_dt16.h is included unchanged and fp8x8_to_16x4w<DT16<1>> is specialised right after it. The primary template and DT16<0> stay
// upstream's. The specialisation must be declared before the first instantiation in the translation unit (the callers are the rad0056 impl headers, which
// come after the unit's own include of r4d_dt16.h); a call that instantiated the primary first is a compile error ('specialization after instantiation'),
// and a renamed or re-signed upstream template makes the specialisation not match: also a compile error. It must see the same r4d_dt16.h the unit includes
// (the build's r4d-src copy, through the include directory holding r4d-src/), else #pragma once sees two files and r4d_common.h is defined twice.
#pragma once
#include "r4d-src/r4d_dt16.h"
#include "bcg_e4m3_f16.h"

template<>
__device__ __forceinline__ void fp8x8_to_16x4w<DT16<1>>(uint2 raw, uint32_t* w4) {
    r3_e4m3x8_to_f16x4w(raw.x, raw.y, w4);
}

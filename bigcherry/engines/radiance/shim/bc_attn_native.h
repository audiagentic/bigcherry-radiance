// RCS29 S08a: the two defines that switch libr4d's paged attention unit (r4d_attn_paged_h256_gqa6) to the gfx11 native form, in one place.
//
// Owner: patch rad0056_b16i8_kv, whose bc_b16_prefill_impl.h and bc_b16_decode_impl.h carry the native implementation behind
// BC_LIBR3_NATIVE and read the option bit O_R3NATIVE. A unit that includes this header compiles that implementation; the launch sites then
// choose between the native and the original instantiation (native/r4d_attn_paged_h256_gqa6.hip.rw, by the attn_native engine setting).
// Proposal for the patch: define both in rad0056's own header so every consumer shares one authority and this file goes.
//
// Included first by the unit's wrapper only (translation-unit local); libr3 defines BC_LIBR3_NATIVE for its whole component instead.
// O_R3NATIVE is an option bit beside libr4d's other O_ bits (tools/tests/release/test_attn_prefill_in_libr3d_bc.py checks it collides with none).
#pragma once

#define BC_LIBR3_NATIVE 1
#define O_R3NATIVE 8388608

// GLM11: the exact form of the native prefill, for the Glimmer int8-cache rows. One option bit; with O_R3NATIVE it makes the kernel add each WMMA product to the
// accumulator afterwards (as the shim's gfx12 WMMA does), sum the row's P pairs in key order, and feed every WMMA its sixteen values in the shim's CONTIG order, so the
// output bytes equal the shim form's. It reuses O_KRAW, a bit only the decode kernels read; the prefill implementation never looks at it.
#define O_R3EXACT 16777216

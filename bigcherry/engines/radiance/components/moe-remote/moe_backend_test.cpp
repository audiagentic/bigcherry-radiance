// Offline test of the expert-backend contract (moe_backend.h): sizing, capability probe and refusal, for Flash-Next's W4 experts and
// the int8 (IQ8R) experts. No GPU, no container.
#include "moe_backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "r3_moe_backend_test: FAILED %s\n", what); std::exit(1); }
}

using namespace r3::moe_backend;

// A card type's backend is data (engines/radiance/archs.yaml -> R3_MOE_WORKER_FORMATS), parsed, never looked up by architecture.
static Backend backend(const char* name, const char* formats) {
    Backend b{};
    std::strncpy(b.name, name, sizeof(b.name) - 1);
    check(parse_formats(formats, &b.formats), "formats parse");
    return b;
}

int main() {
    {
        MoeWeightDesc w{MOE_FMT_MXFP4_UP, MOE_ACT_BF16, MOE_SCALE_E8M0, 1, 32, 0};
        const MoeShape s{28, 512, 768, 10, 4096, 0, 1};
        check(expert_bytes(expert_for(s, w)) == 3342336, "two ungated MXFP4 matrices");
        check(matrix_bytes(w, 1, 31) == MOE_BAD_GEOMETRY, "reject partial scale groups");
        check(matrix_bytes(w, UINT64_MAX, 32) == MOE_OVERFLOW, "reject MXFP4 overflow");
        w.scale_dtype = MOE_SCALE_E4M3;
        check(matrix_bytes(w, 1, 32) == MOE_BAD_GEOMETRY, "reject wrong MX scale");
    }
    // Flash-Next: hidden 2560, 512 experts, top-k 10, expert width 640 (gate+up fused to 1280 rows), read from the container 2026-10-19.
    const MoeShape flash{49, 512, 2560, 10, 640, 1, 64};
    const MoeWeightDesc w4{MOE_FMT_W4NL64, MOE_ACT_FP8_E4M3_GROUP, MOE_SCALE_E4M3, 0, 64, 0};
    const MoeExpertDesc fe = expert_for(flash, w4);
    check(fe.gu_rows == 1280 && fe.gu_cols == 2560 && fe.dn_rows == 2560 && fe.dn_cols == 640, "expert geometry from shape");
    // codes rows*cols/2, scales rows*(cols/64) one byte each: gate/up 1638400 + 51200, down 819200 + 25600
    check(expert_bytes(fe) == 1638400 + 51200 + 819200 + 25600, "W4 expert bytes match the helper's relayout geometry");

    // geometry that does not fit the format is refused, not rounded
    check(matrix_bytes(w4, 1024, 100) == MOE_BAD_GEOMETRY, "W4 needs the column count to be a multiple of 64");
    check(matrix_bytes(w4, 128, 0) == MOE_BAD_GEOMETRY, "an empty matrix is refused");
    check(matrix_bytes(MoeWeightDesc{99, 0, 0, 0, 0, 0}, 8, 8) == MOE_UNSUPPORTED_FORMAT, "an unknown format is refused");

    // formats are a list of names; a backend is whatever the list says
    uint32_t mask = 0;
    check(parse_formats("w4nl64", &mask) && mask == (1u << MOE_FMT_W4NL64), "one format");
    check(parse_formats("w4nl64,iq8r", &mask) && mask == ((1u << MOE_FMT_W4NL64) | (1u << MOE_FMT_IQ8R)), "two formats");
    mask = 7;
    check(!parse_formats("", &mask) && !parse_formats(nullptr, &mask) && !parse_formats("w4nl64,", &mask) && !parse_formats("w4", &mask) &&
          !parse_formats("w4nl64,w4nl64", &mask) && !parse_formats("fp8_e4m3_block", &mask) && !parse_formats("iq8r;w4nl64", &mask) && mask == 7,
          "empty, unknown, truncated, repeated and malformed lists are refused and leave the mask alone");
    check(std::strcmp(format_name(MOE_FMT_W4NL64), "w4nl64") == 0 && std::strcmp(format_name(MOE_FMT_IQ8R), "iq8r") == 0, "format names");

    // probe: a backend that runs W4 and int8, one that runs W4 only; the answer comes before any expert is touched
    const Backend both = backend("card-a", "w4nl64,iq8r");
    check(probe(both, flash, w4) == MOE_OK, "a W4 backend accepts Flash-Next W4");
    MoeWeightDesc nolayout{99, 0, 0, 0, 0, 0};
    check(probe(both, flash, nolayout) == MOE_UNSUPPORTED_FORMAT, "an unknown format is refused");
    MoeShape bad = flash; bad.top_k = flash.experts + 1;
    check(probe(both, bad, w4) == MOE_BAD_GEOMETRY, "top-k above the expert count is refused");
    bad = flash; bad.hidden = 0;
    check(probe(both, bad, w4) == MOE_BAD_GEOMETRY, "a zero dimension is refused");
    const Backend w4_only = backend("card-b", "w4nl64");
    check(probe(w4_only, flash, w4) == MOE_OK, "a W4-only backend accepts Flash-Next W4");
    check(std::strcmp(w4_only.name, "card-b") == 0, "the backend keeps its card's name");

    const MoeWeightDesc iq8r{MOE_FMT_IQ8R, MOE_ACT_I8_GROUP, MOE_SCALE_BF16, 1, 128, 0};
    const MoeShape qwen4{41, 256, 2048, 8, 512, 0, 512};
    check(expert_bytes(expert_for(qwen4, iq8r)) == (1024ll*2048 + 2048ll*512) * 130 / 128,
          "Qwen4 native codes and BF16 group-128 scale bytes");
    const Backend native = backend("native", "iq8r");
    check(probe(native, qwen4, iq8r) == MOE_OK, "IQ8R backend admission");
    check(probe(w4_only, qwen4, iq8r) == MOE_UNSUPPORTED_FORMAT, "no implicit IQ8R admission");
    auto wrong_group = iq8r; wrong_group.block_k = 256;
    check(matrix_bytes(wrong_group, 1024, 2048) == MOE_BAD_GEOMETRY, "IQ8R rejects other scale geometry");
    auto wrong_scale = iq8r; wrong_scale.scale_dtype = MOE_SCALE_E4M3;
    check(matrix_bytes(wrong_scale, 1024, 2048) == MOE_BAD_GEOMETRY, "IQ8R preserves BF16 weight scales");
    check(matrix_bytes(iq8r, UINT64_MAX / 2, 2048) == MOE_OVERFLOW, "IQ8R sizing checks overflow");

    // IQR-V4 (Qwen4-35B-A3B IQ4R): the plane sizes read from the container's directory, entry blk.3.ffn_{gate_up,down}_exps.0
    const MoeWeightDesc iqr{MOE_FMT_IQR, MOE_ACT_I8_GROUP, MOE_SCALE_F32, 1, 128, 16};
    check(matrix_bytes(iqr, 1024, 2048) == 1048576 + 4096 + 65536 + 8 + 64, "IQR gate+up planes: codes, row scales, trellis table, mad, column scales");
    check(matrix_bytes(iqr, 1024, 2048) == 1118280, "IQR gate+up is 1,118,280 bytes in the container");
    check(matrix_bytes(iqr, 2048, 512) == 598040, "IQR down is 598,040 bytes in the container");
    check(expert_bytes(expert_for(qwen4, iqr)) == 1118280 + 598040, "IQR expert bytes follow the container");
    // The IQR kernel library lays the trellis table out in its own form: the device layout may take fewer bytes than the contract, never more.
    check(!size_is_exact(MOE_FMT_IQR) && size_is_exact(MOE_FMT_IQ8R) && size_is_exact(MOE_FMT_W4NL64), "only IQR sizes are bounds");
    check(layout_fits(MOE_FMT_IQR, 1716320, 1586688), "an IQR layout smaller than the contract fits");
    check(layout_fits(MOE_FMT_IQR, 1716320, 1716320), "an IQR layout equal to the contract fits");
    check(!layout_fits(MOE_FMT_IQR, 1586688, 1716320), "an IQR layout larger than the contract does not");
    check(layout_fits(MOE_FMT_IQ8R, 1000, 1000) && !layout_fits(MOE_FMT_IQ8R, 1000, 999) && !layout_fits(MOE_FMT_IQ8R, 1000, 1001),
          "IQ8R sizes are exact in both directions");
    check(!layout_fits(MOE_FMT_IQR, 0, 0) && !layout_fits(MOE_FMT_IQR, 100, -1), "an unknown size never fits");
    check(expert_bytes(expert_for(qwen4, iqr)) * 10240ull == 17575116800ull && 17575116800ull / (1ull << 20) == 16760, "10,240 experts are 16,760 MiB");
    const Backend iqr_card = backend("iqr-card", "w4nl64,iqr");
    check(probe(iqr_card, qwen4, iqr) == MOE_OK, "an IQR backend admits the IQR expert");
    check(probe(native, qwen4, iqr) == MOE_UNSUPPORTED_FORMAT && probe(w4_only, qwen4, iqr) == MOE_UNSUPPORTED_FORMAT,
          "no implicit IQR admission");
    check(parse_formats("iqr", &mask) && mask == (1u << MOE_FMT_IQR) && std::strcmp(format_name(MOE_FMT_IQR), "iqr") == 0, "iqr is a format name");
    check(parse_formats("w4nl64,iq8r,iq2_xxs,iqr", &mask) && !parse_formats("iqr,iqr", &mask), "iqr joins the list once");
    auto bad_scale = iqr; bad_scale.scale_dtype = MOE_SCALE_BF16;
    auto bad_bits = iqr; bad_bits.layout_id = 4;
    auto big_bits = iqr; big_bits.layout_id = 40;
    auto bad_block = iqr; bad_block.block_n = 2;
    check(matrix_bytes(bad_scale, 1024, 2048) == MOE_BAD_GEOMETRY && matrix_bytes(bad_bits, 1024, 2048) == MOE_BAD_GEOMETRY &&
          matrix_bytes(big_bits, 1024, 2048) == MOE_BAD_GEOMETRY && matrix_bytes(bad_block, 1024, 2048) == MOE_BAD_GEOMETRY,
          "IQR needs f32 row scales, a table of 2^8..2^24 bytes and one scale a row");
    check(matrix_bytes(iqr, 1024, 2080) == MOE_BAD_GEOMETRY, "IQR needs the column count to be a multiple of 128");
    check(matrix_bytes(iqr, UINT64_MAX / 2, 2048) == MOE_OVERFLOW, "IQR sizing checks overflow");
    std::puts("r3_moe_backend_test: ok");
    return 0;
}

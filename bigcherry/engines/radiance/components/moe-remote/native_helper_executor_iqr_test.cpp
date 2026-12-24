// The native helper's expert form for IQR (RUM38): the int8 activation pair is chosen for IQR as for IQ8R, and the form a helper
// runs an IQR container with before any engine declared its own is rotated, as the engine's expert block requires (the block's own
// refusal of an unrotated or BF16-fed IQR expert is exercised against the real kernel rows in native_helper_iqr_select_test).
#include "native_helper_executor.h"

#include <cstdio>
#include <cstdlib>
#include <string>

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "native helper executor iqr FAIL: %s\n", what); ++failures; }
}

int main() {
    using namespace r3::moe_shm;
    // The default (unadopted) form of each stored format.
    const uint32_t iqr = r3::stored_expert_form(MOE_FMT_IQR), i8 = r3::stored_expert_form(MOE_FMT_IQ8R),
                   iq2 = r3::stored_expert_form(MOE_FMT_IQ2_XXS);
    check(iqr == ((1u << kExpertIqr) | (1u << kExpertRot)), "an IQR container defaults to the rotated IQR form");
    check(i8 == ((1u << kExpertI8) | (1u << kExpertRot)), "IQ8R keeps its rotated int8 form");
    check(iq2 == (1u << kExpertGgml), "IQ2 keeps the plain stored form");

    rad::arch::MoeQ::Config c{};
    r3::set_expert_form(c, iqr);
    check(c.expert_iqr == 1 && c.expert_rot == 1 && c.expert_i8 == 0 && c.expert_ggml == 0, "the IQR form sets its flags");
    check(r3::reads_int8_pair(c), "IQR reads the int8 pair");
    r3::set_expert_form(c, i8);
    check(r3::reads_int8_pair(c) && c.expert_i8 == 1 && c.expert_iqr == 0, "IQ8R reads the int8 pair");
    r3::set_expert_form(c, iq2);
    check(!r3::reads_int8_pair(c), "IQ2 reads BF16 rows");
    r3::set_expert_form(c, 1u << kExpertW4);
    check(!r3::reads_int8_pair(c), "W4 reads BF16 rows");

    // The engine's per-expert math reaches the helper's config whole (RUM38): every setting between the two GEMMs.
    const ExpertForm full{ 10.0, 1.702, 4.0, 25.0, kExpertStep | kExpertSitu | kExpertUngated | kExpertQuant, iqr };
    r3::set_expert_math(c, full);
    check(c.swiglu_limit == 10.0 && c.swiglu_alpha == 1.702 && c.situ_gate_cap == 4.0 && c.situ_up_cap == 25.0,
          "the clamp, gain and caps are the engine's");
    check(c.swiglu_step == 1 && c.situ == 1 && c.ungated == 1 && c.swiglu_quant == 1, "the gate switches are the engine's");
    r3::set_expert_math(c, ExpertForm{16.0, 0, 0, 0, kExpertUngated, 1u << kExpertMx});
    check(c.ungated && c.relu2_limit == 16 && !c.swiglu_limit, "ungated MX uses the relu2 clamp");
    r3::set_expert_math(c, ExpertForm{});
    check(!c.relu2_limit, "clear the relu2 clamp when switching forms");
    check(c.swiglu_limit == 0.0 && c.swiglu_alpha == 0.0 && c.situ_gate_cap == 0.0 && c.situ_up_cap == 0.0 &&
          c.swiglu_step == 0 && c.situ == 0 && c.ungated == 0 && c.swiglu_quant == 0, "a plain form clears them");

    if (failures) return 1;
    std::puts("r3_native_helper_executor_iqr_test: ok");
    return 0;
}

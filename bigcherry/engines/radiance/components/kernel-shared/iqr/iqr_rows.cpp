// Dense IQR rows shared by the XTX and R9700. Keep libr4d's stored representation.
#include "bc_iqr_forms.h"
#include "r4d_iqr.h"
#include "rad_abi.h"
#include "rad_abi_layout.h"
#include "r4d_plugin.h"

#include <hip/hip_runtime_api.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>

extern "C" int bc_rad_gemm_iqr_m64(const RadArgs* a, RadStream s);        // bc_iqr_gemm.hip
extern "C" int64_t bc_rad_gemm_iqr_m64_scratch(const RadArgs* a);
extern "C" int bc_rad_gemm_iqr_tiled(const RadArgs* a, RadStream s);
extern "C" int64_t bc_rad_gemm_iqr_tiled_scratch(const RadArgs* a);

/* What the owned GEMM source asks of the host (bc_iqr_gemm.hip declares them; bc_8a8_host.cpp defines the 8-bit GEMM's split-K counter and
 * narrow-tile geometry): and the card family, from the device the call runs on. */
bool bc_card_is_gfx11();
namespace {
int card_family();
}
bool bc_card_is_gfx11() { return card_family() == 11; }

namespace {

/* The architecture of the card this call runs on: "gfx12*" is RDNA4, "gfx11*" RDNA3; cached per device. */
int card_family() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    static std::mutex m;
    static std::map<int, int> family;
    std::lock_guard<std::mutex> lock(m);
    auto it = family.find(dev);
    if (it == family.end()) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) return 0;
        it = family.emplace(dev, std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? 12 : std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ? 11 : 0).first;
    }
    return it->second;
}

/* The layout hooks are libr4d's own host code (r4d_iqr_layout.cpp), compiled here. */
int relayout_gemm(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                  void* dst, int64_t dst_bytes) {
    return r4d_rad_relayout_iqr(p, n_p, op, e, sel, pl, n_pl, dst, dst_bytes);
}
int unrelayout_gemm(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const void* src, int64_t src_bytes,
                    const RadTensor* pl, int n_pl) {
    return r4d_rad_unrelayout_iqr(p, n_p, op, e, sel, src, src_bytes, pl, n_pl);
}
// Both weight and scale layouts carry the encoded form. Decline unsupported
// forms here so the resolver can choose another row before loading weights.
int layout_gemm(const RadParam* p, int n_p, int op, const RadEncoding* e, const int* sel, const RadTensor* pl, int n_pl,
                RadLayout* out) {
    const int rc = r4d_rad_layout_iqr(p, n_p, op, e, sel, pl, n_pl, out);
    if (rc != RAD_OK) return rc;
    using namespace r4d_iqr;
    // RAD_E_UNSUPPORTED would accept raw single-plane weights. RAD_E_DTYPE skips the row.
    const uint32_t kw = kernel_word(out->dtype & kWordMask);
#define BC_MATCH(k, b, lv, l, lrb, sc) kw == word(Form{k, b, lv, l, lrb, sc, 0}) ||
    return BC_IQR_FORMS(BC_MATCH) false ? RAD_OK : RAD_E_DTYPE;
#undef BC_MATCH
}

/* The base's gemm_iqr_* constraints (R4D_FP8_BLOCK is 128). */
const RadConstraint kGemmM64[] = { RAD_CLE("M", 64), RAD_CDIV("K", 256), RAD_CDIV("N", 16), RAD_CEQ("group", 128),
                                   RAD_CIN("dtype", "i8a8 i8a8h") };
const RadConstraint kGemmTiled[] = { RAD_CDIV("K", 256), RAD_CDIV("N", 128), RAD_CEQ("group", 128), RAD_CIN("dtype", "i8a8 i8a8h") };
const RadKernelInfo kRows[] = {
    /* The base rows' relative order is kept (m64 60, tiled 40): +30 each. */
    { "bc_gemm_iqr_nt_m64", "gemm_nt_q", "gemm",
      "gemm_i8a8_nt_m16 over an IQR weight kept at its codes' width, the 16- and 64-token tiles (RCS23 S3c): libr4d's computation "
      "and stored form, libr3's gfx11 forms under __gfx1100__",
      "M <= 64; K a multiple of 256; N a multiple of 16, and of a trellis's run; otherwise as libr4d's gemm_iqr_nt_m64",
      "as libr4d's gemm_iqr_nt_m64, bit for bit",
      RAD_DOMAIN_DEVICE, 90, kGemmM64, (int)(sizeof(kGemmM64) / sizeof(kGemmM64[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_m64, bc_rad_gemm_iqr_m64_scratch, layout_gemm, relayout_gemm,
      nullptr, unrelayout_gemm, nullptr },
    { "bc_gemm_iqr_tiled", "gemm_nt_q", "gemm",
      "the prefill GEMM over an IQR weight (RCS23 S3c): the single-band fused tile up to 128 rows, the decoded-plane route above",
      "any M; K a multiple of 256 and N of 128; otherwise as libr4d's gemm_iqr_tiled",
      "as libr4d's gemm_iqr_tiled, through the int8 prefill tile's arithmetic and output bytes",
      RAD_DOMAIN_DEVICE, 70, kGemmTiled, (int)(sizeof(kGemmTiled) / sizeof(kGemmTiled[0])), nullptr, 0, nullptr,
      nullptr, nullptr, bc_rad_gemm_iqr_tiled, bc_rad_gemm_iqr_tiled_scratch, layout_gemm,
      relayout_gemm, nullptr, unrelayout_gemm, nullptr },
};

}  // namespace

int bc_iqr_row_count() { return (int)(sizeof(kRows) / sizeof(kRows[0])); }
const RadKernelInfo* bc_iqr_row_at(int i) { return i >= 0 && i < bc_iqr_row_count() ? &kRows[i] : nullptr; }

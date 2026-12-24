// RUM38 oracle, host part: the engine's own expert block (MoeQ::declare, which is what the native helper's executor declares) is
// given IQR experts against the real built kernel libraries, and must select, at every band, the row the helper selects for the
// same shapes (moe_gemm_iqr on gfx1201, moe_gemm_iqr_bc on gfx1100) with the activation pair the helper publishes. A helper that
// stated different parameters from the engine's (the a_group omission of #2648) would select another row, or none.
// Card-free on any host: libr3d, which a gfx11 card takes the block's other ops from, declines a machine without one, so the
// gfx1100 case takes them from libr4d; libr3d-bc is listed first, so the moe_gemm_q row under test is its own.
//   usage: native_helper_iqr_declare_test <radiance_home/kernels directory>
#include "native_helper_executor.h"
#include "moe_row_params.h"
#include "rad_encoding.h"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "native helper iqr declare FAIL: %s\n", what.c_str()); ++failures; }
}

namespace {
constexpr int kHidden = 2048, kMid = 512, kExperts = 256, kTopK = 8;

// The stored encoding of one IQR-V4 matrix as the Qwen4 IQ4R container states it.
RadEncoding iqr_encoding() {
    RadEncoding e;
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "trellis");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    const int table = rad_enc_add_table(&e, "trellis", RAD_I8, 65536, 1);
    e.plane[table].block[0] = 128;
    e.plane[table].block[1] = 1;
    rad_enc_add_table(&e, "trellis.mad", RAD_U32, 2, 1);
    rad_enc_add_plane(&e, "scale", RAD_F32, 1, 0);
    rad_enc_add_plane(&e, "scale.col", RAD_F32, 0, 128);
    return e;
}

void run(const std::string& dir, const char* arch, const std::vector<std::string>& libraries, const std::string& want_row) {
    rad::Registry registry;
    registry.set_code_device(-1);
    // libr2d and libr2d-bc open only on a machine with their card; the question here is what the built libraries select.
    registry.set_skip_open(true);
    check(registry.load_dirs({dir}, libraries) == RAD_OK, std::string(arch) + ": the kernel library loads");
    rad::arch::Geom g{};
    g.n_layer = 1; g.n_embd = kHidden; g.n_ff = g.n_ff_all = kMid;
    g.max_tok = g.max_seqs = 16; g.max_ctx = 1;
    g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.world = 1;
    rad::arch::MoeQ::Config config{};
    config.n_expert = config.n_expert_all = kExperts; config.top_k = kTopK;
    config.n_ff_exp = kMid; config.rows = 16;
    r3::set_expert_form(config, r3::stored_expert_form(MOE_FMT_IQR));
    const RadEncoding enc = iqr_encoding();
    r3::NativeHelperExecutor executor;
    const int rc = executor.declare(registry, g, config, [&](const std::string& name, const rad::Program&, rad::WeightSource* source) {
        const bool down = name.find("down") != std::string::npos;
        source->rank = 2;
        source->shape[0] = down ? kHidden : 2 * kMid;
        source->shape[1] = down ? kMid : kHidden;
        source->enc = enc;
        return RAD_OK;
    });
    std::string errors;
    for (const std::string& e : executor.errors()) errors += "; " + e;
    check(rc == RAD_OK, std::string(arch) + ": the engine block declares IQR experts (rc " + std::to_string(rc) + errors + ")");
    if (rc != RAD_OK) return;
    std::set<std::string> rows;
    int bands = 0;
    for (size_t op = 1; op < executor.program().ops.size(); ++op) {
        const auto& info = executor.program().ops[op];
        if (info.op != "moe_gemm_q") continue;
        for (const auto& band : info.bands) {
            const auto& row = band.dom[RAD_DOMAIN_DEVICE];
            ++bands;
            rows.insert(row.row && row.row->info ? row.row->info->name : "<none>");
        }
    }
    check(bands > 0, std::string(arch) + ": the declaration has moe_gemm_q bands");
    check(rows == std::set<std::string>{want_row}, std::string(arch) + ": every moe_gemm_q band selects " + want_row);
    // The helper's own question, at the same shapes, names the same row (the select test proves it is accepted by the hooks).
    using namespace r3_moe_gpu;
    const RowShape iqr{{kHidden, kTopK, kExperts, r3::moe_shm::kMaxRows, r3::moe_shm::kActGroup, kMid}, 128, "i8a8h", true};
    bool has_group = false;
    for (const auto& p : gemm_row_params(iqr, 16, 2 * kMid, kHidden, 2, "token", -1, -1)) has_group = has_group || std::string(p.key) == "a_group";
    check(has_group, std::string(arch) + ": the helper's parameters carry the group the engine's rows constrain");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: native_helper_iqr_declare_test <kernels directory>\n"); return 2; }
    const std::string dir = argv[1];
    run(dir, "gfx1201", {"libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_iqr");
    run(dir, "gfx1100", {"libr3d-bc.so", "libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_iqr_bc");
    // The same question on RDNA2: libr2d-bc is listed first and its int8 row has to refuse the trellis planes (KSR12).
    run(dir, "gfx1030", {"libr2d-bc.so", "libr2d.so", "libr3moe.so", "libref.so"}, "r2d_moe_gemm_q_iqr");
    if (failures) return 1;
    std::puts("r3_native_helper_iqr_declare_test: ok");
    return 0;
}

// RUM26 N1, host part: the engine's own expert block (MoeQ::declare, which is what the native helper's executor declares) is
// given W4NL64 experts and the rotated E4M3 pair against the real built kernel libraries, and must select a device row at every
// band. Run with --installed to test the exact plugin pairs from archs.yaml in a complete release.
//   usage: native_helper_w4_declare_test <radiance_home/kernels directory> [--installed]
#include "native_helper_executor.h"
#include "moe_row_params.h"
#include "mailbox_shape_fixture.h"
#include "rad_encoding.h"

#include <cstdio>
#include <set>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "native helper w4 declare FAIL: %s\n", what.c_str()); ++failures; }
}

namespace {
constexpr int kHidden = 2560, kMid = 640;
struct Lane {
    int experts, top_k, rows;
};

// The stored encoding of one W4NL64 matrix: rotated codebook codes, one E4M3 scale per 64 of K under a fixed second level.
RadEncoding w4_encoding() {
    RadEncoding e;
    rad_enc_clear(&e);
    rad_enc_copy_str(e.scheme, "affine");
    rad_enc_copy_str(e.transform, "fwht128");
    rad_enc_add_plane(&e, "codes", RAD_U4, 1, 1);
    rad_enc_add_table(&e, "table", RAD_F32, 1, 16);
    rad_enc_add_plane(&e, "scale", RAD_F8E4M3, 1, 64);
    rad_enc_add_plane(&e, "scale.1", RAD_F32, 0, 0);
    return e;
}

void declare_lane(rad::Registry& registry, const char* arch, Lane lane, const std::string& want_row) {
    rad::arch::Geom g{};
    g.n_layer = 1; g.n_embd = kHidden; g.n_ff = g.n_ff_all = kMid;
    g.max_tok = g.max_seqs = lane.rows; g.max_ctx = 1;
    g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.world = 1;
    rad::arch::MoeQ::Config config{};
    config.n_expert = config.n_expert_all = lane.experts; config.top_k = lane.top_k;
    config.n_ff_exp = kMid; config.rows = lane.rows;
    r3::set_expert_form(config, r3::stored_expert_form(MOE_FMT_W4NL64));
    check(r3::reads_fp8_pair(config) && config.expert_g64 == 2, std::string(arch) + ": the stored form is W4NL64");
    const RadEncoding enc = w4_encoding();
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
    check(rc == RAD_OK, std::string(arch) + ": the engine block declares W4NL64 experts (rc " + std::to_string(rc) + errors + ")");
    if (rc != RAD_OK) return;
    std::printf("%s experts=%d top_k=%d capacity=%d\n", arch, lane.experts, lane.top_k, lane.rows);
    std::set<std::string> rows, operations;
    for (size_t op = 1; op < executor.program().ops.size(); ++op) {
        const auto& info = executor.program().ops[op];
        operations.insert(info.op);
        check(!info.bands.empty(), info.op + ": no declared bands");
        for (const auto& band : info.bands) {
            const auto& row = band.dom[RAD_DOMAIN_DEVICE];
            check(row.row && row.row->info, info.op + ": missing device implementation");
            const char* name = row.row && row.row->info ? row.row->info->name : "<none>";
            std::printf("%s: %s M<=%lld -> %s\n", arch, info.op.c_str(), (long long)band.hi, name);
            if (info.op == "moe_gemm_q") rows.insert(name);
        }
    }
    check(operations.contains("gated_had_quant_fp8"), std::string(arch) + ": W4 lane fuses the gate and quantization");
    check(!operations.contains("silu_mul"), std::string(arch) + ": no separate SiLU pass");
    check(rows == std::set<std::string>{want_row}, std::string(arch) + ": every moe_gemm_q band selects " + want_row);
}

// The worker also selects its layout provider and input quantiser before
// declaring a lane. The block receives already quantised activations.
void bootstrap(rad::Registry& registry, const char* arch) {
    using namespace r3_moe_gpu;
    using r3::moe_shm::kActGroup;
    using r3::moe_shm::kMaxRows;
    using r3::moe_shm::kTopK;
    using r3::moe_shm::kExperts;
    const RowShape shape{{kHidden, kTopK, kExperts, kMaxRows, kActGroup, kMid}, kActGroup, "w4nl64a8h", false};
    auto select = [&](const char* op, const std::vector<RadParam>& params) -> const RadKernelInfo* {
        rad::Geometry g;
        for (const auto& p : params) {
            if (p.kind == RAD_P_INT) g.set_i(p.key, p.ival);
            else g.set_s(p.key, p.sval);
        }
        rad::SelectionTrace trace;
        const auto* row = registry.select(op, g, RAD_DOMAIN_DEVICE, &trace, true);
        check(row && row->info, std::string(arch) + ": " + op + " " + g.str() + " " + trace.reason);
        return row ? row->info : nullptr;
    };
    auto gu = select("moe_gemm_q", gemm_row_params(shape, kMaxRows, 2 * kMid, kHidden, 2, "token", -1, -1));
    auto dn = select("moe_gemm_q", gemm_row_params(shape, kMaxRows, kHidden, kMid, 1, "sorted", -1, -1));
    check(gu && gu == dn && gu->layout && gu->relayout, std::string(arch) + ": common W4 layout provider");
    select("had_quant_act_fp8", {pi("M", kMaxRows), pi("n", kHidden), pi("group", kActGroup), ps("dtype", "bf16")});
}

void run(const std::string& dir, const char* arch, const std::vector<std::string>& libraries, const std::string& want_row) {
    rad::Registry registry;
    registry.set_code_device(-1);
    check(registry.load_dirs({dir}, libraries) == RAD_OK, std::string(arch) + ": the kernel libraries load");
    bootstrap(registry, arch);
    declare_lane(registry, arch, {256, 8, 16}, want_row);
    // Both shipped Flash-Next containers use 512 experts and ten routes per token.
    // At top_k=10, 25 and 26 straddle the 256-route prequeue scatter limit.
    for (int capacity : {1, 8, 16, 25, 26, 128, int(r3::moe_shm::kMaxRows)})
        declare_lane(registry, arch, {512, 10, capacity}, want_row);
}
}  // namespace

int main(int argc, char** argv) {
    const bool installed = argc == 3 && std::string(argv[2]) == "--installed";
    if (argc != 2 && !installed) {
        std::fprintf(stderr, "usage: native_helper_w4_declare_test <kernels directory> [--installed]\n");
        return 2;
    }
    const std::string dir = argv[1];
    if (installed) {
        run(dir, "gfx1201", {"libr4d-bc.so", "libr4d.so"}, "moe_gemm_w4a8_gemv_bc");
        run(dir, "gfx1100", {"libr3d-bc.so", "libr3d.so"}, "moe_gemm_w4a8_gemv_bc");
        run(dir, "gfx1030", {"libr2d-bc.so", "libr2d.so"}, "moe_gemm_w4a8_rows_bc");
    } else {
        // The component build does not include the separately built libr3d.
        run(dir, "gfx1201", {"libr4d-bc.so", "libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_w4a8_gemv_bc");
        run(dir, "gfx1100", {"libr3d-bc.so", "libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_w4a8_gemv_bc");
        run(dir, "gfx1030", {"libr2d-bc.so", "libr2d.so", "libr4d.so", "libr3moe.so", "libref.so"}, "moe_gemm_w4a8_rows_bc");
    }
    if (failures) return 1;
    std::puts("r3_native_helper_w4_declare_test: ok");
    return 0;
}

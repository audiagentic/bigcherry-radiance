// Offline registration check. No device or allocations on an accelerator.
#include "native_helper_executor.h"
#include <cstdio>
#include <string>
#include <vector>

static bool check_graph(const char* dir, const std::vector<std::string>& libs, int rows) {
    rad::Registry registry;
    registry.set_code_device(-1);
    if (registry.load_dirs({dir}, libs) != RAD_OK) return false;
    rad::arch::Geom g{};
    g.n_layer = 1;
    g.n_embd = 768;
    g.n_ff = g.n_ff_all = 4096;
    g.max_tok = g.max_seqs = rows;
    g.max_ctx = 1;
    g.dtype = "bf16";
    g.act_dtype = RAD_BF16;
    g.world = 1;
    rad::arch::MoeQ::Config config{};
    config.n_expert = config.n_expert_all = 512;
    config.top_k = 10;
    config.n_ff_exp = g.n_ff;
    config.rows = rows;
    const auto form = r3::stored_expert_form(MOE_FMT_MXFP4_UP);
    r3::set_expert_form(config, form);
    r3::set_expert_math(config, {16, 0, 0, 0, r3::moe_shm::kExpertUngated, form});
    r3::NativeHelperExecutor executor;
    const int rc = executor.declare(registry, g, config,
        [&](const std::string& name, const rad::Program&, rad::WeightSource* src) {
            const bool down = name.find("down") != std::string::npos;
            src->rank = 2;
            src->shape[0] = down ? g.n_embd : g.n_ff;
            src->shape[1] = down ? g.n_ff : g.n_embd;
            src->enc = rad_enc_affine(RAD_FP4E2M1, RAD_E8M0, 1, 32);
            return RAD_OK;
        });
    for (const auto& error : executor.errors()) std::fprintf(stderr, "%s\n", error.c_str());
    std::printf("MXFP4 helper declaration rows=%d rc=%d\n", rows, rc);
    return rc == RAD_OK;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    std::vector<std::string> libs{"libr4d.so", "libr3moe.so", "libref.so"};
    if (argc > 2) libs.assign(argv + 2, argv + argc);
    for (int rows : {1, 4, 16, 2048})
        if (!check_graph(argv[1], libs, rows)) return 1;
    return 0;
}

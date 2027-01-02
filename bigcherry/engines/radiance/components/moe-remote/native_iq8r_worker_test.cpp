// Exercise the real loader, format dispatch, mapped mailbox request, completion
// and independent scalar comparison in worker_harness.h.
#include <hip/hip_runtime.h>
#define main worker_program_main
#include "r3_moe_worker.cpp"
#undef main
#include "format/radfile.h"
#include <stdexcept>
#include <thread>

static void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
static void write_model(const char* path) {
    rad::RadWriter writer;
    require(writer.begin(path) == RAD_OK, "writer begin");
    writer.set_arch("qwen4exp"); writer.meta_i("n_expert_used", 8);
    auto enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    rad_enc_copy_str(enc.transform, "fwht128");
    for (int l = 0; l < 2; ++l)
        for (int e = 0; e < 256; ++e)
            for (int down = 0; down < 2; ++down) {
                const int nr = down ? 2048 : 1024, nc = down ? 512 : 2048;
                std::vector<int8_t> codes(size_t(nr) * nc);
                std::vector<uint16_t> scales(size_t(nr) * (nc / 128));
                for (int r = 0; r < nr; ++r) {
                    for (int k = 0; k < nc; ++k) codes[size_t(r) * nc + k] = int8_t(16 + (r*3+k*7+e*11+l*13)%48);
                    for (int g = 0; g < nc/128; ++g) scales[size_t(r)*(nc/128)+g] = to_bf16((l+1)*(g+1)*0x1p-14f);
                }
                rad::RadWriter::Weight weight{};
                weight.name = "blk." + std::to_string(l) + (down ? ".ffn_down_exps." : ".ffn_gate_up_exps.") + std::to_string(e) + ".weight";
                weight.enc = enc; weight.rank = 2; weight.shape[0] = nr; weight.shape[1] = nc;
                weight.layer = l; weight.expert = e; weight.slot = down;
                const void* data[] = {codes.data(), scales.data()};
                require(writer.add_weight(weight, data) >= 0, "fixture expert");
            }
    require(writer.finish() == RAD_OK, "writer finish");
}
static void run_fixture(const char* plugin, const char* path, int device) {
    bc::serving::HelperSettings settings;
    settings.plugin = plugin; settings.formats = "iq8r";
    settings.helper.count = settings.helper.engine_ranks = 1;
    settings.handoff.max_rows = 512; settings.small_lanes = {1,8};
    r3_serving::RunnerContext context(std::move(settings), device);
    r3_serving::RunnerBinding bound(context);
    Container model; require(model.open(path), "container");
    MoeWeightDesc weight{};
    require(bc::experts::backend_accepts(model, "fixture", "iq8r", false, &weight), "IQ8R admission");
    r3_moe_gpu::Runner runner(model);
    require(runner.open() && runner.set_weight_format(weight.format) && runner.prime_weight_layout(), "native loader layout");
    require(runner.set_engine_world(1,1), "world");
    SmallClasses classes{}; classes.rows[0] = 1; classes.rows[1] = 8; classes.count = 2;
    r3::replay::LanePlan plan{};
    require(r3::replay::lane_plan(classes.rows, classes.count, 512, 512 * 8, 8, &plan), "lane plan");
    require(runner.prepare_lanes(classes.rows, classes.count, 512, plan.open, 512 * 8), "prepare native lanes");
    Owned owned; owned.expert = {{0,0},{0,1},{1,0},{1,1}};
    require(runner.allocate(owned.expert, 64ull*1024*1024, true), "allocate resident weights");
    for (uint32_t layer : {0u,1u})
        for (uint32_t rows : {1u,8u,512u})
            require(compare_mode(model, runner, owned, layer, rows, classes, 512, false, 0) == 0, "IQ8R harness scalar gate");
}
int main(int argc, char** argv) {
    try {
        require(argc >= 3, "usage: native_iq8r_worker_test PLUGIN SCRATCH.rad [DEVICE...]");
        write_model(argv[2]);
        // One runner a device, all at once in this process (ENG29); device 0 alone without a list. A device may repeat.
        std::vector<int> devices;
        for (int i = 3; i < argc; ++i) devices.push_back(std::atoi(argv[i]));
        if (devices.empty()) devices.push_back(0);
        std::vector<std::string> errors(devices.size());
        std::vector<std::thread> threads;
        for (size_t i = 0; i < devices.size(); ++i)
            threads.emplace_back([&, i] {
                try { run_fixture(argv[1], argv[2], devices[i]); }
                catch (const std::exception& error) { errors[i] = error.what(); }
            });
        for (auto& t : threads) t.join();
        for (size_t i = 0; i < errors.size(); ++i)
            require(errors[i].empty(), ("device " + std::to_string(devices[i]) + ": " + errors[i]).c_str());
        std::remove(argv[2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}

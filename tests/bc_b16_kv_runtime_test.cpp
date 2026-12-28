/* Card-free integration of packed KV config, declaration, memory planning and binding. */
#include "rad_test.h"

#include "build/rad_build.h"
#include "fleet/config.h"
#include "kvstream/bringup.h"
#include "mem/kv.h"
#include "mem/packed_kv.h"
#include "runtime/kvbind.h"

using namespace rad;

namespace {

rad_kvgroup declare_cache(Builder& b, const RadBuildCtx& ctx, int64_t page) {
    RadKVGroupDecl d{};
    d.kind = RAD_KV_FULL;
    d.dtype = ctx.kv_dtype;
    d.head_dim = 256;
    d.n_head_kv = 2;
    const rad_kvgroup group = b.decl_kv_group("kv_attn", &d);
    const RadParam p[] = { RAD_INT("q_len", 1), RAD_INT("head_dim", 256),
                           RAD_INT("window", 0), RAD_INT("block_size", page),
                           RAD_INT("causal", 1), RAD_INT("n_head", 24),
                           RAD_STR("kv_dtype", rad_dtype_name(d.dtype)) };
    b.decl_op("t_attn_ref", p, 7, nullptr, 0);
    b.bind_layer_kv(0, group);
    b.bind_layer_kv(1, group);
    return group;
}

int parse_cli(const char* name, Config* cfg) {
    std::string words[] = {"radiance", "--model", "unused.rad", "--kv-cache-dtype", name};
    char* argv[] = {words[0].data(), words[1].data(), words[2].data(),
                    words[3].data(), words[4].data(), nullptr};
    return config_parse(5, argv, cfg);
}

}  // namespace

TEST(config_to_resident_page) {
    Registry reg;
    REQUIRE_EQ(reg.load_dir(home() + "/testkernels", {"radtest_base"}), RAD_OK);
    RadModelMeta meta{};
    meta.arch_id = "qwen4exp";
    meta.n_layers = 2;
    const struct {
        const char* name;
        RadKVLayout layout;
        uint32_t dtype;
        int64_t row, layer_bytes;
    } formats[] = {
        {"bf16_i8", RAD_KVQ_B16I8, RAD_U8, 784, 6272},
        {"fp8", RAD_KVQ_NONE, RAD_F8E4M3, 512, 4096},
        {"i8", RAD_KVQ_NONE, RAD_I8, 516, 4128},
        {"i4r", RAD_KVQ_NONE, RAD_I4R, 260, 2080},
        {"i6r", RAD_KVQ_NONE, RAD_I6R, 388, 3104},
    };
    for (const auto& f : formats) {
        Config cli;
        REQUIRE_EQ(parse_cli(f.name, &cli), RAD_OK);
        fleet::FleetConfig yaml;
        REQUIRE_EQ(fleet::parse(std::string("models:\n  flash:\n    model: unused.rad\n"
                                            "    kv-cache-dtype: ") + f.name + "\n",
                                "packed-kv-fixture", &yaml), RAD_OK);
        REQUIRE_EQ(yaml.models.size(), size_t{1});
        Config& cfg = yaml.models.front().cfg;
        CHECK_EQ(cfg.kv_cache_dtype, cli.kv_cache_dtype);
        CHECK_EQ(cfg.given.at("--kv-cache-dtype"), "models.flash.kv-cache-dtype");
        cfg.max_seqs = 1;
        cfg.max_ctx = 65536;

        RadBuildCtx ctx{};
        set_build_kv_format(cfg.kv_cache_dtype.c_str(), &ctx);
        CHECK_EQ(ctx.kv_layout, f.layout);
        CHECK_EQ(uint32_t(ctx.kv_dtype), f.dtype);
        if (f.layout != RAD_KVQ_NONE) {
            RadArchProbe probe{};
            CHECK(!packed_kv_model_supported(f.layout, probe));
            probe.kv_layout_ok = 1u << f.layout;
            CHECK(packed_kv_model_supported(f.layout, probe));
            CHECK(!packed_kv_model_supported(RAD_KVQ_B16F8, probe));
        }

        Builder b(reg, meta, ctx);
        const rad_kvgroup group = declare_cache(b, ctx, 4);
        REQUIRE(group);
        CHECK_EQ(b.kv_layer_bytes(group), f.layer_bytes);
        REQUIRE_EQ(b.finish(), RAD_OK);
        const Program& prog = b.program();
        const KVGroupInfo& info = prog.kv_groups[group];
        CHECK_EQ(info.decl.kv_layout, f.layout);
        CHECK_EQ(info.bytes_per_block, 2 * f.layer_bytes);
        CHECK_EQ(info.block_size, 4);

        KVManager manager;
        REQUIRE_EQ(manager.plan_groups(prog.kv_groups, cfg), RAD_OK);
        REQUIRE(manager.plan(group));
        CHECK_EQ(manager.plan(group)->layer_bytes_per_block(), f.layer_bytes);
        auto fallback = prog.kv_groups;
        fallback[group].bytes_per_block = 0;
        REQUIRE_EQ(manager.plan_groups(fallback, cfg), RAD_OK);
        REQUIRE(manager.plan(group));
        CHECK_EQ(manager.plan(group)->layer_bytes_per_block(), f.layer_bytes);

        std::vector<KVPoolBinding> pools;
        bind_kv_pools(prog, [&](int32_t g) { return g ? manager.plan(g) : nullptr; }, &pools);
        CHECK_EQ(pools[group].dtype, f.dtype);
        CHECK_EQ(pools[group].shape[1], 2);
        CHECK_EQ(pools[group].shape[2], 4);
        CHECK_EQ(pools[group].shape[3], f.row);
        CHECK_EQ(pools[group].layer_slot[1], 1);

        if (f.layout != RAD_KVQ_NONE) {
            KVStreamSetup stream;
            cfg.kv_resident = 32768;
            CHECK_EQ(kvstream_configure(cfg, cfg.max_ctx, prog.kv_groups, prog, &stream),
                     RAD_OK);
            CHECK_EQ(stream.group, -1);
            CHECK_EQ(stream.ring_blocks, 0);
        }
    }
}

// GLM09: Muse Glimmer's sliding group, packed 16/8 at head_dim 128: a RAD_KV_WINDOW group that is not named kv_attn, so the plugin sets the layout.
TEST(h128_packed_window_group_plans_and_binds) {
    Registry reg;
    REQUIRE_EQ(reg.load_dir(home() + "/testkernels", {"radtest_base"}), RAD_OK);
    RadModelMeta meta{};
    meta.n_layers = 2;
    Config cfg;
    REQUIRE_EQ(parse_cli("bf16_i8", &cfg), RAD_OK);
    cfg.max_seqs = 1;
    cfg.max_ctx = 65536;
    RadBuildCtx ctx{};
    set_build_kv_format("bf16_i8", &ctx);

    RadKVGroupDecl d{};
    d.kind = RAD_KV_WINDOW;
    d.window = 2048;
    d.dtype = ctx.kv_dtype;
    d.head_dim = 128;
    d.n_head_kv = 2;
    d.kv_layout = ctx.kv_layout;
    Builder b(reg, meta, ctx);
    const rad_kvgroup group = b.decl_kv_group("kv_sliding", &d);
    REQUIRE(group);
    const RadParam p[] = { RAD_INT("q_len", 1), RAD_INT("head_dim", 128),
                           RAD_INT("window", 2048), RAD_INT("block_size", 16),
                           RAD_INT("causal", 1), RAD_INT("n_head", 32),
                           RAD_STR("kv_dtype", "bf16_i8") };
    b.decl_op("t_attn_ref", p, 7, nullptr, 0);
    b.bind_layer_kv(0, group);
    b.bind_layer_kv(1, group);
    CHECK_EQ(b.kv_layer_bytes(group), 2 * 16 * 392);
    REQUIRE_EQ(b.finish(), RAD_OK);
    const Program& prog = b.program();
    CHECK_EQ(prog.kv_groups[group].decl.kv_layout, RAD_KVQ_B16I8);

    KVManager manager;
    REQUIRE_EQ(manager.plan_groups(prog.kv_groups, cfg), RAD_OK);
    REQUIRE(manager.plan(group));
    std::vector<KVPoolBinding> pools;
    bind_kv_pools(prog, [&](int32_t g) { return g ? manager.plan(g) : nullptr; }, &pools);
    CHECK_EQ(pools[group].dtype, uint32_t(RAD_U8));
    CHECK_EQ(pools[group].shape[3], 392);
}

TEST(invalid_layout_refused_before_pool_setup) {
    Config cfg;
    CHECK_EQ(parse_cli("bf16_typo", &cfg), RAD_E_INVAL);
    Registry reg;
    REQUIRE_EQ(reg.load_dir(home() + "/testkernels", {"radtest_base"}), RAD_OK);
    RadModelMeta meta{};
    RadBuildCtx ctx{};
    set_build_kv_format("bf16_i8", &ctx);

    RadKVGroupDecl d{};
    d.kind = RAD_KV_FULL;
    d.dtype = RAD_U8;
    d.head_dim = 64;
    d.n_head_kv = 2;
    Builder wrong_head(reg, meta, ctx);
    CHECK_EQ(wrong_head.decl_kv_group("kv_attn", &d), RAD_NULL_HANDLE);

    d.head_dim = 256;
    d.dtype = RAD_I8;
    Builder wrong_dtype(reg, meta, ctx);
    CHECK_EQ(wrong_dtype.decl_kv_group("kv_attn", &d), RAD_NULL_HANDLE);

    Builder wrong_page(reg, meta, ctx);
    const auto group = declare_cache(wrong_page, ctx, 8);
    REQUIRE(group);
    CHECK_EQ(wrong_page.kv_layer_bytes(group), 0);
    CHECK_EQ(wrong_page.finish(), RAD_E_UNSUPPORTED);
    KVManager manager;
    CHECK_EQ(manager.plan_groups(wrong_page.program().kv_groups, cfg), RAD_E_INVAL);
}


TEST(latent_i8_group_binds_declared_row_width) {
    Program p{};
    p.kv_groups.resize(2);
    auto& d = p.kv_groups[1].decl;
    d.kind = RAD_KV_FULL;
    d.dtype = RAD_I8;
    d.n_head_kv = 1;
    d.head_dim = 288;
    // Hy4.1 has 512 codes, four f32 scales and 64 bf16 rotary columns.
    d.state_dim[0] = 512 + 4 * 4 + 64 * 2;
    KVGroupPlan plan{};
    plan.n_layers = 1;
    plan.block_size = 4;
    plan.bytes_per_block = 4 * d.state_dim[0];
    std::vector<KVPoolBinding> pools;
    bind_kv_pools(p, [&](int32_t g) { return g == 1 ? &plan : nullptr; }, &pools);
    CHECK_EQ(pools[1].shape[3], 656);
}

RAD_TEST_MAIN()

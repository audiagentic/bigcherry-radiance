#ifdef NDEBUG
#undef NDEBUG
#endif
// RUM32 D2-2: the helper's kernel libraries as one ordered Registry set. Card-free: the libraries are mock providers
// (helper_plugin_mock.cpp, one source, several builds) that compute nothing and log their opens and closes.
#include "helper_plugin_set.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <unistd.h>
#include <filesystem>
#ifdef NDEBUG
#error "assert-based test built with NDEBUG: its assertions would not run"
#endif
namespace fs = std::filesystem;

static std::string g_mocks, g_log;
static std::string log_text() { std::ifstream f(g_log); std::stringstream s; s << f.rdbuf(); return s.str(); }
static int count(const std::string& hay, const std::string& needle) {
    int n = 0;
    for (size_t at = hay.find(needle); at != std::string::npos; at = hay.find(needle, at + 1)) ++n;
    return n;
}
// A directory holding exactly the named mock libraries (copies: the loader skips symlinks), so a scenario loads those and nothing else.
static std::string scenario(const char* name, std::initializer_list<const char*> libs) {
    const fs::path dir = fs::path(g_mocks) / "scenarios" / name;
    fs::remove_all(dir);
    fs::create_directories(dir);
    for (const char* l : libs) fs::copy_file(fs::path(g_mocks) / (std::string("lib") + l + ".so"), dir / (std::string("lib") + l + ".so"));
    return dir.string();
}
static std::vector<std::string> names(std::initializer_list<const char*> v) { return {v.begin(), v.end()}; }
static bool load(rad::Registry& r, const std::string& dir, std::initializer_list<const char*> hierarchy, const char* arch, std::string* why,
                 bc::serving::HelperSettings s = {}) {
    r3_serving::HelperPluginPlan plan{dir, names(hierarchy)};
    struct Dump { std::string* w; ~Dump() { if (getenv("MOCK_VERBOSE") && w) std::fprintf(stderr, "why: %s\n", w->c_str()); } } dump{why};
    return r3_serving::load_helper_plugins(r, plan, -1, arch, s, why);
}
static int plugin_index(const rad::Registry& r, const char* name) {
    for (size_t i = 0; i < r.plugins().size(); ++i) if (r.plugins()[i].name == name) return (int)i;
    return -1;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    g_mocks = argv[1];
    g_log = g_mocks + "/events.log";
    setenv("HELPER_MOCK_LOG", g_log.c_str(), 1);
    std::string why;

    // The plan: a lab override names one file, otherwise the listed names under <home>/kernels in order.
    {
        r3_serving::HelperPluginPlan p;
        assert(r3_serving::plan_helper_plugins("", "libr4d-bc.so,libr4d.so", "/h", &p, &why));
        assert(p.dir == "/h/kernels" && p.hierarchy == names({"libr4d-bc.so", "libr4d.so"}));
        assert(r3_serving::plan_helper_plugins("/x/y/libz.so", "ignored.so", "/h", &p, &why));
        assert(p.dir == "/x/y" && p.hierarchy == names({"libz.so"}));
        assert(!r3_serving::plan_helper_plugins("", "", "/h", &p, &why) && !why.empty());
    }
    // Architecture families, never substrings.
    assert(r3_serving::target_covers_arch("gfx1100", "gfx1100"));
    assert(r3_serving::target_covers_arch("gfx1100 gfx1201", "gfx1201"));
    assert(r3_serving::target_covers_arch("gfx10-3-generic", "gfx1030"));
    assert(r3_serving::target_covers_arch("gfx10-3-generic", "gfx1031"));
    assert(!r3_serving::target_covers_arch("gfx10-3-generic", "gfx1100"));
    assert(!r3_serving::target_covers_arch("gfx10-3-generic", "gfx1010"));
    assert(r3_serving::target_covers_arch("gfx11-generic", "gfx1100"));
    assert(!r3_serving::target_covers_arch("gfx11-generic", "gfx1201"));
    assert(!r3_serving::target_covers_arch("gfx1100", "gfx110"));
    assert(!r3_serving::target_covers_arch("gfx11000", "gfx1100"));
    assert(!r3_serving::target_covers_arch("", "gfx1100"));

    // Ordered providers: the first library in the list supplies the row; the importer's generic build follows it by its marker
    // (nothing synthesises its file name).
    {
        const std::string dir = scenario("order", {"mock_a", "mock_b", "mock_gen"});
        rad::Registry r;
        assert(load(r, dir, {"libmock_b.so", "libmock_a.so"}, "gfx1100", &why));
        const auto* q = r.rows_for("moe_gemm_q");
        assert(q && q->front()->plugin == "mock_b");
        assert(plugin_index(r, "mock_b") < plugin_index(r, "mock_a"));
        assert(plugin_index(r, "mock_gen") > plugin_index(r, "mock_a"));   // the generic marker, after the last importer
    }
    {
        const std::string dir = scenario("order-rev", {"mock_a", "mock_b", "mock_gen"});
        rad::Registry r;
        assert(load(r, dir, {"libmock_a.so", "libmock_b.so"}, "gfx1100", &why));
        assert(r.rows_for("moe_gemm_q")->front()->plugin == "mock_a");
    }
    // The IQ2 layout row: one provider supplies the callbacks and the launch.
    {
        const std::string dir = scenario("layout", {"mock_a", "mock_b", "mock_gen"});
        {
            rad::Registry first;
            assert(load(first, dir, {"libmock_a.so", "libmock_b.so"}, "gfx1100", &why));
            const rad::KernelRow* row = r3_serving::first_layout_row(first, "moe_gemm_ggml", &why);
            assert(row && row->plugin == "mock_a" && row->info->layout && row->info->relayout);
            assert(row == first.rows_for("moe_gemm_ggml")->front());   // the launch provider is the callback provider
            assert(!r3_serving::first_layout_row(first, "no_such_op", &why) && !why.empty());
        }
        {   // An earlier provider that carries the op without callbacks is refused, not skipped.
            rad::Registry second;
            assert(load(second, dir, {"libmock_b.so", "libmock_a.so"}, "gfx1100", &why));
            assert(!r3_serving::first_layout_row(second, "moe_gemm_ggml", &why) && why.find("mock_b") != std::string::npos);
        }
    }
    // Architecture refusal: a library for another card, and a family target for the right one.
    {
        const std::string dir = scenario("arch", {"mock_other", "mock_family", "mock_b"});
        { rad::Registry r; assert(!load(r, dir, {"libmock_other.so"}, "gfx1100", &why) && why.find("gfx1201") != std::string::npos); }
        { rad::Registry r; assert(load(r, dir, {"libmock_family.so"}, "gfx1030", &why)); }
        { rad::Registry r; assert(!load(r, dir, {"libmock_family.so"}, "gfx1100", &why)); }
        { rad::Registry r; assert(!load(r, dir, {"libmock_b.so", "libmock_other.so"}, "gfx1100", &why)); }   // any provider, not the last
    }
    // A shared-kernel build the registry pulls in through the generic marker, built for another family, is left out of selection for
    // this card (the engine does the same); naming it is the refusal above.
    {
        const std::string dir = scenario("generic-other", {"mock_a", "mock_gen_other"});
        { rad::Registry r; assert(load(r, dir, {"libmock_a.so"}, "gfx1100", &why)); }
        { rad::Registry r; assert(!load(r, dir, {"libmock_a.so", "libmock_gen_other.so"}, "gfx1100", &why)); }
    }
    // ABI and layout refusal, a library that declines to open, a missing library: the whole set is refused with the reason.
    for (const char* bad : {"mock_badabi", "mock_badlayout", "mock_openfail"}) {
        const std::string dir = scenario(bad, {"mock_a", bad});
        rad::Registry r;
        assert(!load(r, dir, {"libmock_a.so", (std::string("lib") + bad + ".so").c_str()}, "gfx1100", &why));
        assert(!why.empty());
    }
    {
        const std::string dir = scenario("missing", {"mock_a"});
        rad::Registry r;
        assert(!load(r, dir, {"libmock_a.so", "libmock_absent.so"}, "gfx1100", &why) && why.find("libmock_absent") != std::string::npos);
    }
    {   // a library the registry pulled in through a generic marker does not stand in for a named one that is absent
        const std::string dir = scenario("missing-generic", {"mock_a", "mock_gen"});
        rad::Registry r;
        assert(!load(r, dir, {"libmock_a.so", "libmock_absent.so"}, "gfx1100", &why) && why.find("libmock_absent") != std::string::npos);
    }
    // Cleanup on a partial load: every library that opened is closed again once the registry goes (open and close balance).
    {
        std::remove(g_log.c_str());
        const std::string dir = scenario("partial", {"mock_a", "mock_openfail"});
        {
            rad::Registry r;
            assert(!load(r, dir, {"libmock_a.so", "libmock_openfail.so"}, "gfx1100", &why));
        }
        const std::string events = log_text();
        assert(count(events, "mock_a open") == 1 && count(events, "mock_a close") == 1);
    }
    // The configuration: delivered to every provider once the set loaded; a provider without the export refuses the set.
    {
        const std::string dir = scenario("config", {"mock_a", "mock_b", "mock_gen"});
        bc::serving::HelperSettings s;
        s.native = 1; s.fp16 = 0; s.ahalf = 1; s.moe_probe = 2;
        rad::Registry r;
        assert(load(r, dir, {"libmock_a.so", "libmock_b.so"}, "gfx1100", &why, s));
        for (const rad::Plugin& p : r.plugins()) {
            if (p.kind != RAD_PLUGIN_KERNEL) continue;
            auto cur = reinterpret_cast<const BcR4dHelperConfig* (*)()>(dlsym(p.handle, "bc_r4d_helper_config"));
            assert(cur && cur() && cur()->native == 1 && cur()->fp16 == 0 && cur()->ahalf == 1 && cur()->moe_probe == 2);
        }
        // A named library with no export is skipped when another named library took the configuration (upstream's own library
        // listed after BigCherry's cannot export it); that other library holds the settings.
        const std::string dir2 = scenario("noconf", {"mock_a", "mock_noconf"});
        rad::Registry r2;
        assert(load(r2, dir2, {"libmock_a.so", "libmock_noconf.so"}, "gfx1100", &why, s));
        for (const rad::Plugin& p : r2.plugins()) {
            if (p.kind != RAD_PLUGIN_KERNEL) continue;
            auto cur = reinterpret_cast<const BcR4dHelperConfig* (*)()>(dlsym(p.handle, "bc_r4d_helper_config"));
            if (p.name == "mock_a") assert(cur && cur() && cur()->native == 1);
            else assert(!cur);   // the skipped library was not configured
        }
        // No named library took the configuration: refused, so the helper is never left silently unconfigured.
        const std::string dir3 = scenario("noconf-only", {"mock_noconf"});
        rad::Registry r3;
        assert(!load(r3, dir3, {"libmock_noconf.so"}, "gfx1100", &why) && why.find("exports bc_r4d_configure_helper") != std::string::npos);
        // A library that exports the entry and rejects the configuration still refuses the set, whatever else took it.
        const std::string dir4 = scenario("reject", {"mock_a", "mock_reject"});
        rad::Registry r4;
        assert(!load(r4, dir4, {"libmock_a.so", "libmock_reject.so"}, "gfx1100", &why) && why.find("mock_reject") != std::string::npos);
    }
    std::puts("helper_plugin_set_test: ok");
    return 0;
}

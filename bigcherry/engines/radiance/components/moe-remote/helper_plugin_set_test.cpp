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
static bool load(rad::Registry& r, const std::string& dir, std::initializer_list<const char*> hierarchy, const char* arch, std::string* why) {
    r3_serving::HelperPluginPlan plan{dir, names(hierarchy)};
    struct Dump { std::string* w; ~Dump() { if (getenv("MOCK_VERBOSE") && w) std::fprintf(stderr, "why: %s\n", w->c_str()); } } dump{why};
    return r3_serving::load_helper_plugins(r, plan, -1, arch, why);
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
    std::puts("helper_plugin_set_test: ok");
    return 0;
}

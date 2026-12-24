// RUM38: the helper's kernel selection for the int8-pair expert forms, asked of the real built kernel libraries on a host with no
// card. The rows (libr4d on gfx1201, libr3d-bc on gfx1100 for IQR; libr4d's IQ8R row) constrain the activation group `a_group`, and
// a registry treats a constrained key the caller left out as failing: the helper's parameters (moe_row_params.h) must carry it.
//   usage: native_helper_iqr_select_test <radiance_home/kernels directory>
#include "moe_row_params.h"
#include "plugin/registry.h"

#include <cstdio>
#include <string>
#include <vector>

static int failures = 0;
static void check(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "native helper iqr select FAIL: %s\n", what.c_str()); ++failures; }
}

namespace {
using namespace r3_moe_gpu;

// The Qwen4-35B-A3B routed-expert shape the helper negotiates.
constexpr r3::moe_shm::LayoutShape kShape = {2048, 8, 256, r3::moe_shm::kMaxRows, r3::moe_shm::kActGroup, 512};

rad::Geometry geometry_of(const std::vector<RadParam>& params, const char* drop = nullptr) {
    rad::Geometry g;
    for (const auto& p : params) {
        if (drop && std::string(p.key) == drop) continue;
        if (p.kind == RAD_P_INT) g.set_i(p.key, p.ival);
        else g.set_s(p.key, p.sval);
    }
    return g;
}
// The row `moe_gemm_q` selection gives at `params` among the rows named `row` (the encoding filter the worker applies on the real
// planes admits exactly the row for the stored form; here the name stands for it). Empty on a refusal, with the trace's reason.
std::string select_named(rad::Registry& registry, const std::vector<RadParam>& params, const std::string& row,
                         const char* drop, std::string* reason) {
    const rad::Registry::RowFilter only = [&](const rad::KernelRow& r, const rad::Geometry&) {
        return std::string(r.info->name) == row ? std::string() : std::string("not the row under test");
    };
    rad::SelectionTrace why;
    const rad::KernelRow* picked = registry.select("moe_gemm_q", geometry_of(params, drop), RAD_DOMAIN_DEVICE, &why, false, &only);
    if (reason) *reason = why.reason;
    return picked ? std::string(picked->info->name) : std::string();
}

void run(const std::string& dir, const char* arch, const std::vector<std::string>& libraries, const std::string& iqr_row,
         const std::string& iq8r_row) {
    rad::Registry registry;
    registry.set_code_device(-1);
    // libr2d and libr2d-bc open only on a machine with their card; the question here is what the built libraries select.
    registry.set_skip_open(true);
    check(registry.load_dirs({dir}, libraries) == RAD_OK, std::string(arch) + ": the kernel libraries load");
    const RowShape iqr{kShape, 128, "i8a8h", true};
    const uint32_t rows = r3::moe_shm::kMaxRows;
    const int64_t mid = kShape.intermediate;
    const auto gu = gemm_row_params(iqr, rows, 2 * mid, kShape.hidden, 2, "token", -1, -1);
    const auto dn = gemm_row_params(iqr, rows, kShape.hidden, mid, 1, "sorted", -1, -1);
    std::string reason;
    check(select_named(registry, gu, iqr_row, nullptr, &reason) == iqr_row, std::string(arch) + ": gate/up selects " + iqr_row + " (" + reason + ")");
    check(select_named(registry, dn, iqr_row, nullptr, &reason) == iqr_row, std::string(arch) + ": down selects " + iqr_row + " (" + reason + ")");
    // The registry refuses the row when the group is left out: the failure the helper had before it stated it.
    check(select_named(registry, gu, iqr_row, "a_group", &reason).empty() && reason.find("a_group") != std::string::npos,
          std::string(arch) + ": without a_group the IQR row is refused, naming it (" + reason + ")");
    if (!iq8r_row.empty()) {
        check(select_named(registry, gu, iq8r_row, nullptr, &reason) == iq8r_row, std::string(arch) + ": IQ8R gate/up selects " + iq8r_row + " (" + reason + ")");
        check(select_named(registry, gu, iq8r_row, "a_group", &reason).empty() && reason.find("a_group") != std::string::npos,
              std::string(arch) + ": without a_group the IQ8R row is refused, naming it (" + reason + ")");
    }
    // A form that does not read the int8 pair states no group, and the parameters say so.
    const RowShape w4{kShape, 128, "w4nl64a8h", false};
    bool has = false;
    for (const auto& p : gemm_row_params(w4, rows, 2 * mid, kShape.hidden, 2, "token", -1, -1)) has = has || std::string(p.key) == "a_group";
    check(!has, "a form that reads BF16 rows has no a_group");
    // The layout hook's parameters carry the same group as the selection's.
    bool lay = false;
    for (const auto& p : layout_row_params(iqr, 1024, 2048, true)) lay = lay || (std::string(p.key) == "a_group" && p.ival == kShape.act_group);
    check(lay, "the layout parameters carry the negotiated activation group");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: native_helper_iqr_select_test <kernels directory>\n"); return 2; }
    const std::string dir = argv[1];
    run(dir, "gfx1201", {"libr4d.so"}, "moe_gemm_iqr", "moe_gemm_i8a8");
    run(dir, "gfx1100", {"libr3d-bc.so"}, "moe_gemm_iqr_bc", "");
    // RDNA2 (KSR12): upstream's IQR row behind libr2d-bc, and libr2d-bc's own IQ8R row.
    run(dir, "gfx1030", {"libr2d-bc.so", "libr2d.so"}, "r2d_moe_gemm_q_iqr", "moe_gemm_i8a8_bc");
    if (failures) return 1;
    std::puts("r3_native_helper_iqr_select_test: ok");
    return 0;
}

// The release's data files and this host's overrides of them (RSC24 gate A).
#include "data_files.h"
#include "manifest_writer.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace fs = std::filesystem;
using bc::serving::data_file;

static void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "data_files_test: %s\n", what); std::exit(1); }
}
static void write(const fs::path& p, const std::string& text) { std::ofstream(p) << text; }
static bool refused(const char* name, const char* fragment) {
    try { (void)data_file(name); } catch (const std::runtime_error& e) {
        return std::string(e.what()).find(fragment) != std::string::npos;
    }
    return false;
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("bc-data-files-" + std::to_string(::getpid()));
    fs::create_directories(root / "release");
    fs::create_directories(root / "host");
    write(root / "release/archs.yaml", "schema: 1\narch: {gfx1100: {plugins: [libr3d-bc.so]}}\n");
    write(root / "release/broken.yaml", "a: [1, 2\n");
    // With no directory given, the files are the build output's own copies, never the source tree's.
    const auto beside = fs::read_symlink("/proc/self/exe").parent_path() / "data" / "archs.yaml";
    expect(bc::serving::data_file_path("archs.yaml") == beside && fs::is_regular_file(beside),
           "a build-tree executable reads the copy beside it");
    bc::serving::set_data_dir(root / "release");
    expect(data_file("archs.yaml").at("arch").contains("gfx1100"), "the shipped file is read");
    expect(refused("missing.yaml", "cannot read"), "a missing file names itself");
    expect(refused("broken.yaml", "broken.yaml"), "a malformed file names itself");
    // A host override replaces the shipped file as a whole; without one the shipped file stays.
    bc::serving::set_host_data_dir(root / "host");
    expect(data_file("archs.yaml").at("arch").contains("gfx1100"), "no override: the shipped file");
    expect(bc::serving::data_file_path("archs.yaml") == root / "release/archs.yaml", "the path reported is the shipped one");
    write(root / "host/archs.yaml", "schema: 1\narch: {gfx1201: {plugins: [libr4d.so]}}\n");
    bc::serving::set_host_data_dir(root / "host");
    expect(data_file("archs.yaml").at("arch").contains("gfx1201") && !data_file("archs.yaml").at("arch").contains("gfx1100"),
           "the host's file replaces the shipped one whole");
    expect(bc::serving::data_file_path("archs.yaml") == root / "host/archs.yaml", "the path reported is the host's");
    write(root / "host/broken.yaml", "a: 1\na: 2\n");
    expect(refused("broken.yaml", (root / "host/broken.yaml").string().c_str()), "a malformed override names the host's file");
    // Exercise the real helper profile writer, including the host override path.
    const nlohmann::json values = {{"handoff", {{"max_rows", 32}}}, {"helper", {{"run", "process"}}}};
    const auto profile = [&](const std::string& value) {
        write(root / "host/helper_profile.yaml",
              "row:\n  - leaf: lanes/small_lanes\n    value: " + value + "\n");
        bc::serving::set_host_data_dir(root / "host");
        return bc::serving::helper_common_settings(values).at("lanes").at("small_lanes");
    };
    expect(profile("[]") == nlohmann::json::array(), "empty list preserves the fallback");
    expect(profile("[16]") == nlohmann::json::array({16}), "single explicit class");
    expect(profile("[4, 16]") == nlohmann::json::array({4, 16}), "multiple classes survive YAML");
    expect(profile("[1, 4, 16, 32]") == nlohmann::json::array({1, 4, 16, 32}), "four classes");
    // A stated handoff.small_lanes replaces the table's list and is held to the same rules.
    const auto stated = [&](const nlohmann::json& lanes) {
        nlohmann::json v = values;
        v["handoff"]["small_lanes"] = lanes;
        write(root / "host/helper_profile.yaml", "row:\n  - leaf: lanes/small_lanes\n    value: [16]\n");
        bc::serving::set_host_data_dir(root / "host");
        return bc::serving::helper_common_settings(v).at("lanes").at("small_lanes");
    };
    expect(stated({4, 32}) == nlohmann::json::array({4, 32}), "the stated list wins");
    for (const auto& invalid : {nlohmann::json{32, 4}, nlohmann::json{1, 2, 4, 8, 16}, nlohmann::json{4, 33}}) {
        bool rejected = false;
        try { (void)stated(invalid); }
        catch (const std::runtime_error& e) { rejected = std::string(e.what()).find("handoff.small_lanes") != std::string::npos; }
        expect(rejected, ("invalid stated lanes rejected: " + invalid.dump()).c_str());
    }
    for (const std::string invalid : {"4", "[0, 16]", "[-1, 16]", "[16, 4]", "[4, 4]",
                                      "[1, 2, 4, 8, 16]", "[4, 33]", "[4, 4294967297]",
                                      "[4, true]", "[4, 1.5]", "[4, '16']", "[[4], 16]"}) {
        bool rejected = false;
        try { (void)profile(invalid); }
        catch (const std::runtime_error& e) {
            rejected = std::string(e.what()).find("lanes/small_lanes") != std::string::npos;
        }
        expect(rejected, ("invalid lane profile rejected: " + invalid).c_str());
    }
    fs::remove_all(root);
    return 0;
}

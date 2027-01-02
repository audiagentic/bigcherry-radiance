// bc-serve init's choice over the shipped configs for several card sets (RSC24 gate B).
#include "config_init.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>

using namespace bc::serving::config_init;
namespace fs = std::filesystem;

static void expect(bool ok, const std::string& what) {
    if (!ok) { std::fprintf(stderr, "config_init_test: %s\n", what.c_str()); std::exit(1); }
}

static std::string first(const std::string& model, const std::map<std::string, int>& cards) {
    const auto found = candidates({BC_CONFIGS_DIR}, model, cards);
    return !found.empty() && found.front().fits ? found.front().name : std::string("(none)");
}

int main() {
    // This kind of host: two XTX, an R9700 and an RX 6900 XT.
    const std::map<std::string, int> four = {{"gfx1100", 2}, {"gfx1201", 1}, {"gfx1030", 1}};
    expect(first("flashnext", four) == "flashnext-4gpu", "four cards: Flash-Next on all four, got " + first("flashnext", four));
    expect(first("qwen27b", four) == "qwen27b-tp3-long-q8", "four cards: the production 27B, got " + first("qwen27b", four));
    // Two XTX only.
    const std::map<std::string, int> two = {{"gfx1100", 2}};
    expect(first("qwen27b", two) == "qwen27b-2xtx", "two XTX: qwen27b-2xtx, got " + first("qwen27b", two));
    // One R9700 alone.
    const std::map<std::string, int> one = {{"gfx1201", 1}};
    expect(first("flashnext", one) == "flashnext-r9700", "one R9700: flashnext-r9700, got " + first("flashnext", one));
    // Nothing fits: refused with the reason.
    const std::map<std::string, int> none = {{"gfx1030", 1}};
    const auto refused = candidates({BC_CONFIGS_DIR}, "qwen27b", none);
    expect(!refused.empty() && !refused.front().fits && refused.front().why_not.find("needs") == 0,
           "a 6900 XT alone runs no 27B config, and each says what it needs");
    // The written file names its template and the cards, then is the template unchanged.
    const auto chosen = candidates({BC_CONFIGS_DIR}, "qwen27b", two).front();
    const std::string text = written_text(chosen, two);
    expect(text.find("# Written by bc-serve init from the release's qwen27b-2xtx.yaml for a host with 2 gfx1100") == 0,
           "the header names the template and cards");
    expect(text.find("x-bigcherry:") != std::string::npos, "the template follows");
    // A config for a newer release is not suggested by an older one; a build that is no release says it did not check.
    const fs::path dir = fs::temp_directory_path() / ("config-init-test-" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const auto config = [&](const std::string& name, const std::string& release, bool recommended) {
        std::ofstream(dir / (name + ".yaml")) << "models:\n  m:\n    model: m.rad\nx-bigcherry:\n  ranks: [{arch: gfx1100}]\n"
                                              << "  min-release: '" << release << "'\n"
                                              << (recommended ? "  recommended: true\n" : "");
    };
    config("newer", "9.0.0", true);
    config("older", "1.0.0", false);
    auto on_release = candidates({dir}, "", two);
    check_releases(on_release, dir / "releases" / "bc-radiance-2.0.0" / "radiance_home");
    expect(on_release.front().name == "older" && on_release.front().fits && on_release.front().release_note.empty(),
           "an older release suggests the config it can run");
    expect(!on_release.back().fits && on_release.back().why_not.find("needs release 9.0.0") != std::string::npos,
           "and says why not the other");
    auto development = candidates({dir}, "", two);
    check_releases(development, {});
    expect(development.front().name == "newer" && development.front().release_note.find("not checked") != std::string::npos,
           "a development build keeps the order and says the release was not checked");
    // Output stays in <work root>/configs, and nothing there is overwritten.
    const auto refuses = [&](const std::string& name) {
        try { (void)output_path(dir, name); } catch (const std::runtime_error&) { return true; }
        return false;
    };
    for (const std::string bad : {"", "..", "../x", "a/b", "/etc/x"}) expect(refuses(bad), "not a plain name: " + bad);
    expect(output_path(dir, "mine") == dir / "configs" / "mine.yaml", "a plain name is written under configs");
    fs::create_directories(dir / "configs");
    std::ofstream(dir / "configs" / "mine.yaml") << "x";
    fs::create_symlink(dir / "absent", dir / "configs" / "link.yaml");
    expect(refuses("mine") && refuses("link"), "a file or a link already there is kept");
    fs::remove_all(dir);
    return 0;
}

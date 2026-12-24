// bc-serve init's choice over the shipped configs for several card sets (RSC24 gate B).
#include "config_init.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using namespace bc::serving::config_init;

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
    return 0;
}

// The plan-time expert-split check: the engine's own grammar, refused before the engine loads.
#include "expert_split.h"

#include <cstdio>
#include <cstdlib>
#include <string>

using bc::serving::expert_split_refusal;

static void expect(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "expert_split_test: %s\n", what); std::exit(1); }
}
static bool refused_with(const std::string& list, int tp, int64_t experts, const char* fragment) {
    return expert_split_refusal(list, tp, experts).find(fragment) != std::string::npos;
}

int main() {
    expect(expert_split_refusal("128,128", 2, 256).empty(), "an even TP2 split is accepted");
    expect(expert_split_refusal("96,96,64", 3, 256).empty(), "an uneven TP3 split is accepted");
    expect(expert_split_refusal("108,84,108,84", 4, 384).empty(), "the engine's own example is accepted");
    expect(refused_with("", 2, 256, "empty"), "an empty list is refused");
    expect(refused_with("256", 1, 256, "width 2 or more"), "a split on one rank is refused");
    expect(refused_with("128,128", 3, 256, "has 2 counts, the layout has 3"), "a count per rank is required");
    expect(refused_with("128,126", 2, 256, "sums to 254"), "the sum must be the model's experts");
    expect(refused_with("127,129", 2, 256, "multiple of 2"), "odd shares are refused");
    expect(refused_with("256,0", 2, 256, "positive multiple"), "an empty rank is refused");
    expect(refused_with("128;128", 2, 256, "not a comma-separated"), "a bad separator is refused");
    expect(refused_with("a,b", 2, 256, "not a comma-separated"), "non-numbers are refused");
    expect(!expert_split_refusal("128,128", 2, 252).empty(), "a model with other experts refuses a list for 256");
    expect(expert_split_refusal("3,5", 2, 8, 1).empty(), "a step of 1 accepts odd shares");
    std::puts("expert_split_test: OK");
    return 0;
}

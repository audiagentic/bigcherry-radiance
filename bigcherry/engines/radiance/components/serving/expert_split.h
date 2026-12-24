// Plan-time check of the explicit whole-expert split (`expert-split`, native --expert-split): the counts of routed experts
// each tensor-parallel rank holds, in rank order. The engine refuses a bad list too, but only after loading; checking the
// list against the container's expert count here fails `bc-serve plan` with the list and the reason. The grammar is the
// engine's (arch/rad_expert_split.h): comma-separated positive integers, one per rank, each a multiple of `step`, summing to
// the model's routed experts. What an architecture can do with a valid list (formats, topologies) stays the
// architecture's own refusal.
#pragma once
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace bc::serving {

// The quantised expert GEMM takes two tables by parity, so a whole-expert share moves in steps of two (rad_expert_split.h).
inline constexpr int kExpertSplitStep = 2;

// "" when the list fits the model and the width, else the reason.
inline std::string expert_split_refusal(const std::string& list, int tp, int64_t experts, int step = kExpertSplitStep) {
    if (list.empty()) return "the list is empty";
    if (tp < 2) return "a split needs tensor-parallel width 2 or more, this layout has " + std::to_string(tp);
    std::vector<int64_t> counts;
    for (const char* p = list.c_str(); *p;) {
        char* end = nullptr;
        const long long x = std::strtoll(p, &end, 10);
        if (end == p) return "'" + list + "' is not a comma-separated list of counts";
        counts.push_back(x);
        if (*end && *end != ',') return "'" + list + "' is not a comma-separated list of counts";
        p = *end == ',' ? end + 1 : end;
    }
    if (static_cast<int>(counts.size()) != tp)
        return "'" + list + "' has " + std::to_string(counts.size()) + " counts, the layout has " + std::to_string(tp) + " ranks";
    int64_t sum = 0;
    for (const int64_t x : counts) {
        if (x < step || x % step)
            return "a count of " + std::to_string(x) + " is not a positive multiple of " + std::to_string(step);
        sum += x;
    }
    if (sum != experts)
        return "'" + list + "' sums to " + std::to_string(sum) + ", the model has " + std::to_string(experts) + " routed experts";
    return "";
}

}  // namespace bc::serving

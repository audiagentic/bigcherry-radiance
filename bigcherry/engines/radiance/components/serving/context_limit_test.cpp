#include "context_limit.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static void require(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "context_limit_test: %s\n", what);
    std::exit(1);
}

/* A rank's cache as the two functions see it: one paged group of 16-token blocks at `per_mib` tokens a MiB. */
struct Plan {
    int64_t block_size = 16;
    bool paged() const { return true; }
};
struct Probe {
    int64_t per_mib;
    std::vector<Plan> groups{Plan{}};
    const std::vector<Plan>& plans() const { return groups; }
    int64_t paged_tokens(int64_t bytes) const { return (bytes >> 20) * per_mib + 2; }
    int64_t pool_mib_for_tokens(int64_t tokens, int64_t max_mib) const {
        for (int64_t mib = 0; mib <= max_mib; ++mib)
            if (paged_tokens(mib << 20) >= tokens) return mib;
        return -1;
    }
};
struct Pool {
    int64_t vram_kv_mib;
};

static void stated_amount_sizes_every_pool() {
    using namespace bc::context;
    /* An uneven world: the second rank pays twice as much a token, and its own split gave it twice the pool. */
    const Probe cheap{100}, dear{50};
    const std::vector<const Probe*> probes{&cheap, &dear};
    std::vector<Pool> pools{{1000}, {2000}};
    require(pool_tokens(probes, pools, -1) == 100000, "whole blocks only: 100002 pages 100000");
    cap_pools(probes, pools, 0);
    require(pools[0].vram_kv_mib == 1000 && pools[1].vram_kv_mib == 2000, "nothing stated, nothing cut");
    cap_pools(probes, pools, 50000);
    require(pools[0].vram_kv_mib == 500 && pools[1].vram_kv_mib == 1000, "each rank keeps what the amount needs");
    require(pool_tokens(probes, pools, -1) == 50000, "the pool is the stated amount");
    cap_pools(probes, pools, 900000);
    require(pools[0].vram_kv_mib == 500, "an amount that does not fit grows nothing");
}

static void lowered_to_what_fits() {
    using namespace bc::context;
    require(fit_length(1000, 0).why.empty() && fit_length(0, 10).why.empty(), "nothing to compare");
    require(fit_length(1000, 1000).why.empty() && fit_length(999, 1000).tokens == 999, "it fits");
    const Fitted len = fit_length(1000, 999);
    require(len.tokens == 999 && !len.refuse && len.why.find("1000") != std::string::npos &&
            len.why.find("999") != std::string::npos, "one session gets the whole cache, both numbers named");

    require(fit_pool(5000, 0, 16).why.empty() && fit_pool(5000, 0, 16).tokens == 0, "not stated stays not stated");
    require(fit_pool(0, 4000, 16).tokens == 4000 && fit_pool(0, 4000, 16).why.empty(), "no paged group bounds nothing");
    require(fit_pool(4000, 4000, 16).why.empty(), "exact fit");
    require(fit_pool(3999, 4000, 16).tokens == 3984, "one token short: whole blocks");
    require(fit_pool(3000, 900000000, 16).tokens == 2992, "far too large");
    const Fitted none = fit_pool(15, 4000, 16);
    require(none.refuse && none.why.find("less than one block") != std::string::npos, "not one block fits");

    /* Uneven ranks with different block sizes: the least rank decides, the others come down to the same count. */
    Probe cheap{100}, dear{50};
    cheap.groups = {Plan{16}, Plan{24}};
    const std::vector<const Probe*> probes{&cheap, &dear};
    require(block_tokens(probes) == 48, "a block every group holds a whole number of");
    std::vector<Pool> pools{{1000}, {600}};
    const Fitted cache = fit_pool(pool_tokens(probes, pools, -1), 50000, block_tokens(probes));
    require(cache.tokens > 0 && cache.tokens % 48 == 0 && cache.tokens <= 600 * 50 + 2, "the least rank decides");
    cap_pools(probes, pools, cache.tokens);
    require(pools[1].vram_kv_mib <= 600 && pools[0].vram_kv_mib < 1000, "the rank with room gives it back");
    require(fit_length(100000, cache.tokens).tokens == cache.tokens, "a stated length ends at the cache");
    require(limit({100000, "model"}, pool_tokens(probes, pools, -1), cache.tokens).tokens == cache.tokens,
            "and so does a derived one");
}

int main() {
    stated_amount_sizes_every_pool();
    using namespace bc::context;
    const auto is = [](Length got, int64_t tokens, const char* why) {
        return got.tokens == tokens && std::string(got.why) == why;
    };
    require(is(wanted(1000, false, 1.0, 0), 1000, "model"), "the trained length");
    require(is(wanted(1000, true, 4.0, 0), 4000, "YaRN"), "YaRN over the trained length");
    require(is(wanted(4000, true, 4.0, 1000), 4000, "YaRN"), "YaRN over its own original length");
    require(is(wanted(1000, true, 1.0, 0), 1000, "model"), "a factor of one scales nothing");
    require(wanted(0, false, 1.0, 0).tokens == 0, "no trained length, nothing derived");

    require(floor_tokens(4000, 1000, 0) == 1000, "what YaRN adds is no floor");
    require(floor_tokens(1000, 1000, 0) == 1000, "the native length is its own floor");
    require(floor_tokens(4000, 1000, 600) == 600, "a smaller stated amount lowers the floor");
    require(floor_tokens(4000, 1000, 8000) == 1000, "a larger stated amount does not raise it");

    const Length yarn = wanted(1000, true, 4.0, 0);
    require(is(limit(yarn, 9000, 0), 4000, "YaRN"), "a roomy pool keeps the wanted length");
    require(is(limit(yarn, 2500, 0), 2500, "cache"), "a small pool lowers it");
    require(is(limit(yarn, 0, 0), 4000, "YaRN"), "no paged group bounds nothing");
    require(is(limit(yarn, 3100, 3000), 3000, "cache"), "the stated amount lowers a derived length");

    lowered_to_what_fits();
    std::puts("context_limit_test: ok");
    return 0;
}

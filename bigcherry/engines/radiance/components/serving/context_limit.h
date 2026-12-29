/* context_limit.h -- the served context length when a config states no max-model-len (RSC42).
 * Pure arithmetic: the engine supplies the trained length, its resolved rotary and what the KV pool holds. */
#pragma once

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <string>
#include <cstddef>
#include <numeric>

namespace bc::context {

struct Length {
    int64_t tokens = 0;     /* 0: the container states no trained length */
    const char* why = "model";   /* "model", "YaRN" or "cache" */
};

/* The model's own length: the trained one, or what a YaRN rotary (the container's, or --rope-scaling) reaches.
 * `factor` and `orig` are the engine's resolved rotary; orig 0 means the trained length. */
inline Length wanted(int64_t trained, bool yarn, double factor, double orig) {
    if (yarn && factor > 1.0) {
        const double base = orig > 0 ? orig : static_cast<double>(trained);
        const int64_t reach = std::llround(base * factor);
        if (reach > 0) return {reach, "YaRN"};
    }
    return {std::max<int64_t>(trained, 0), "model"};
}

/* The length a derived limit sizes the KV floor and ceiling by: never more than the trained length, so what YaRN adds
 * takes no VRAM from experts, and never more than a stated token amount. */
inline int64_t floor_tokens(int64_t length, int64_t trained, int64_t kv_cache_tokens) {
    if (trained > 0) length = std::min(length, trained);
    if (kv_cache_tokens > 0) length = std::min(length, kv_cache_tokens);
    return length;
}

/* A stated amount sets the amount of cache: every rank's pool is cut to the least whole MiB that pages it, in whole
 * blocks, after whatever split gave it more (an uneven world's own split). A pool that cannot page it is left for
 * fit_pool. `probes[i]` plans rank i's cache groups; `configs[i].vram_kv_mib` is its pool. */
template <class Probes, class Configs>
inline void cap_pools(const Probes& probes, Configs& configs, int64_t tokens) {
    if (tokens <= 0) return;
    for (size_t i = 0; i < probes.size() && i < configs.size(); ++i) {
        int64_t whole = tokens;
        for (const auto& p : probes[i]->plans())
            if (p.paged() && p.block_size > 0) whole = std::max(whole, (tokens + p.block_size - 1) / p.block_size * p.block_size);
        const int64_t need = probes[i]->pool_mib_for_tokens(whole, configs[i].vram_kv_mib);
        if (need >= 0 && need < configs[i].vram_kv_mib) configs[i].vram_kv_mib = need;
    }
}

/* What the least rank's pool really pages for one sequence: paged_tokens rounded down to each paged group's block, which
 * is what the carve gives. 0: nothing paged bounds it (`unbounded` is the manager's "no paged group" answer). */
template <class Probes, class Configs>
inline int64_t pool_tokens(const Probes& probes, const Configs& configs, int64_t unbounded) {
    int64_t pool = 0;
    for (size_t i = 0; i < probes.size() && i < configs.size(); ++i) {
        int64_t t = probes[i]->paged_tokens(configs[i].vram_kv_mib * (int64_t(1) << 20));
        if (t == unbounded) continue;
        for (const auto& p : probes[i]->plans())
            if (p.paged() && p.block_size > 0) t -= t % p.block_size;
        t = std::max<int64_t>(t, 1);
        if (pool <= 0 || t < pool) pool = t;
    }
    return pool;
}

/* The served limit: the wanted length, lowered to what one sequence finds in the KV pool. pool_tokens 0: nothing paged
 * bounds it. */
inline Length limit(Length want, int64_t pool_tokens, int64_t kv_cache_tokens) {
    if (kv_cache_tokens > 0 && kv_cache_tokens < want.tokens) want = {kv_cache_tokens, "cache"};
    if (pool_tokens > 0 && pool_tokens < want.tokens) want = {pool_tokens, "cache"};
    return want;
}

/* RSC55: a stated size that does not fit is lowered to what fits. `why` empty: nothing changed; `refuse`: not even the
 * smallest size fits. A 0 (not stated, or no paged group) is no size: it is neither lowered nor compared as one. */
struct Fitted {
    int64_t tokens = 0;
    std::string why;
    bool refuse = false;
};

/* The block every paged group of every rank holds a whole number of: all ranks end with the same token count. */
template <class Probes>
inline int64_t block_tokens(const Probes& probes) {
    int64_t block = 1;
    for (const auto& probe : probes)
        for (const auto& p : probe->plans())
            if (p.paged() && p.block_size > 0) block = std::lcm(block, static_cast<int64_t>(p.block_size));
    return block;
}

inline Fitted fit_pool(int64_t pool_tokens, int64_t stated, int64_t block) {
    if (stated <= 0 || pool_tokens <= 0 || pool_tokens >= stated) return {stated, "", false};
    const int64_t used = block > 0 ? pool_tokens / block * block : pool_tokens;
    if (used <= 0)
        return {stated, "kv-cache-tokens " + std::to_string(stated) + " does not fit: the KV cache holds less than one block",
                true};
    return {used, "kv-cache-tokens " + std::to_string(stated) + " does not fit; " + std::to_string(used) + " used", false};
}

inline Fitted fit_length(int64_t length, int64_t cache) {
    if (length <= 0 || cache <= 0 || length <= cache) return {length, "", false};
    return {cache, "max-model-len " + std::to_string(length) + " is more than the cache; " + std::to_string(cache) + " used",
            false};
}

}  // namespace bc::context

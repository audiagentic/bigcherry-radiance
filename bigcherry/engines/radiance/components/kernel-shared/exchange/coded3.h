#pragma once
// All quantities are BF16 elements except the explicitly named bytes.
// For 64/64/0 the two nonempty shards must each contain whole 256-element
// waves. Other sizes keep the plain split, including odd numbers of waves.
struct BcCoded3 {
    long long minimum = 0;
    long long plain_bytes = 0;

    // Serial and overlapping ops share the slot and sequence words. Check
    // each declaration even on cache hits. The second barrier protects
    // slower readers from the next declaration.
    template<class Barrier>
    static bool agree(bool (&lanes)[3], int rank, bool overlap, Barrier meet) {
        lanes[rank] = overlap;
        if (!meet()) return false;
        const bool same = lanes[0] == lanes[1] && lanes[1] == lanes[2];
        return meet() && same;
    }

    bool eligible(long long elements, const int* weights, int limit, bool overlap) const {
        return minimum > 0 && !overlap && elements >= minimum && elements % 512 == 0 &&
               limit >= 4 && weights && weights[0] == 64 && weights[1] == 64 && weights[2] == 0;
    }

    // Use the largest eligible shard, in 16-byte words. Both regions have
    // room for a raw shadow. Bound the 32-bit device offsets and six slots.
    long bytes(long long elements) const {
        if (!minimum || elements < minimum) return 0;
        if (elements > 0x7fffffffLL) return -1;
        const long shard = (long)(elements / 512) * 32;
        const long shadow = (12 * shard + shard / 8 + 15) & ~15L;
        return 2 * ((shadow + 16 * shard + 255) & ~255L);
    }
};

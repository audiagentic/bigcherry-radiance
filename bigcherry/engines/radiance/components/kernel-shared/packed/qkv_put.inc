/* The packed 16/8 row of one cache head at head size 128, 392 bytes: 128 bf16 K, 128 int8 V, then one f16 V scale for each 32 values.
 * The byte rules are libr4d's own (r4d_b16_scale_bits, r4d_b16_i8_code, taken from r4d_b16_kv.h above), so the bytes are kv_store's. */
__device__ __forceinline__ void put_b16_k(void* __restrict__ kv, size_t off, const uint16_t* __restrict__ src) {
    ((uint16_t*)((uint8_t*)kv + off))[threadIdx.x] = src[threadIdx.x];
}

__device__ __forceinline__ void put_b16_v(void* __restrict__ kv, size_t off, const uint16_t* __restrict__ src) {
    const uint32_t t = threadIdx.x;
    const float f = bf2f(src[t]);
    const uint32_t bits = r4d_b16_scale_bits(gen_wave_max32(fabsf(f)));
    const float scale = (float)__builtin_bit_cast(_Float16, (uint16_t)bits);
    ((uint8_t*)kv)[off + t] = (uint8_t)r4d_b16_i8_code(f, scale);
    if ((t & 31u) == 0u) *(uint16_t*)((uint8_t*)kv + off + 128 + 2 * (t >> 5)) = (uint16_t)bits;
}


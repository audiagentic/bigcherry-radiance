/* ABI44 layout and packed KV byte contract, runnable without a GPU. */
#include "rad_abi_layout.h"

#include <inttypes.h>
#include <stdio.h>

#define CHECK(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #condition); \
        return 1; \
    } \
} while (0)

int main(void) {
    const RadBuildCtx ctx = {0};
    const RadKVGroupDecl group = {0};
    const RadArchProbe probe = {0};
    const int64_t hd = 256;
    CHECK(RAD_ABI_VERSION == 52u);
    CHECK(bc_kv_group_row_elems(RAD_KVQ_NONE, RAD_I4R, hd) == 260);
    CHECK(bc_kv_group_row_elems(RAD_KVQ_NONE, RAD_I6R, hd) == 388);
    CHECK(!ctx.tp_ownership && ctx.pipelined_prefill == 0 && ctx.pipelined_prefill_min_rows == 0);
    CHECK(ctx.kv_layout == RAD_KVQ_NONE && ctx.attn_prefill_fp8 == 0);
    CHECK(group.kv_layout == RAD_KVQ_NONE && probe.kv_layout_ok == 0);
    CHECK(RAD_ATTN_FP8_QK == 1 && RAD_ATTN_FP8_PV == 2);

    CHECK(bc_kv_group_row_elems(RAD_KVQ_NONE, RAD_F8E4M3, hd) == 512);
    CHECK(bc_kv_group_row_elems(RAD_KVQ_NONE, RAD_I8, hd) == 516);
    CHECK(bc_kv_group_row_elems(RAD_KVQ_NONE, RAD_BF16, hd) == 512);
    CHECK(!rad_kvq_desc(RAD_KVQ_NONE) && !rad_kvq_desc(RAD_KVQ_COUNT));
    CHECK(rad_kvq_from_name("fp8") == RAD_KVQ_NONE && rad_kvq_from_name("i8") == RAD_KVQ_NONE);

    const struct {
        RadKVLayout layout;
        const char* name;
        int row_bytes;
        int value;
        int key_scale;
        int value_scale;
        int scale_group;
    } expected[] = {
        { RAD_KVQ_V4,    "fp8_v4",   400, 256,   0, 384, 32 },
        { RAD_KVQ_K6V4,  "k6_v4",    352, 192, 320, 336, 32 },
        { RAD_KVQ_B16F8, "bf16_fp8", 768, 512,   0,   0,  0 },
        { RAD_KVQ_B16I8, "bf16_i8",  784, 512,   0, 768, 32 },
    };
    for (unsigned i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
        const RadKVLayout layout = expected[i].layout;
        const RadKVLayoutDesc* format = rad_kvq_desc(layout);
        CHECK(layout == i + 1 && format);
        CHECK(strcmp(format->name, expected[i].name) == 0);
        CHECK(rad_kvq_from_name(expected[i].name) == layout);
        CHECK(bc_kv_group_row_elems(layout, RAD_U8, hd) == expected[i].row_bytes);
        CHECK(bc_kv_group_row_elems(layout, RAD_I8, hd) == 0);
        CHECK(bc_kv_group_row_elems(layout, RAD_U8, hd - 1) == 0);
        CHECK(format->value16 * (hd / 16) == expected[i].value);
        CHECK(format->key_scale16 * (hd / 16) == expected[i].key_scale);
        CHECK(format->value_scale16 * (hd / 16) == expected[i].value_scale);
        CHECK(format->scale_group == expected[i].scale_group);
    }
    printf("%" PRIx64 "\n", rad_abi_layout());
    return 0;
}

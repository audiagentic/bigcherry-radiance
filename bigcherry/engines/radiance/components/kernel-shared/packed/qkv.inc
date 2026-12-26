extern "C" int bc_packed_qkv_store_h128(const RadArgs* a, RadStream stream) {
    return qkv_norm_rope_launch(a, stream, true);
}

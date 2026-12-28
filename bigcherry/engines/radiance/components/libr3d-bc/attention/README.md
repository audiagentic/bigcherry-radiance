# XTX attention

This family owns the attention tables, geometry and window wrappers, packed readers and native H128 INT8 kernels.
The parent supplies the shared packed generator directory and links the family inputs in the original order.

The two attn_h128_i8 HIP sources stay in the component root. RadAddPlugin.cmake hashes the path from that root
into the HIP compilation unit ID (-cuid). Moving either source changes that ID even when its contents stay identical.

For H256 GQA6 page 16 with BF16 keys and INT8 values, decode uses the native XTX template generated as
`packed_decode_g6.hip`. Launch and scratch read the same explicit split count or use the XTX rule at zero.
See [the decode comparison](../../../../../docs/evidence/2026-12-28-glm11-packed-gqa6/README.md).

The matching prefill reader uses the XTX split rule with 48 workgroup processors. The generated unit
shares this count between scratch sizing, launch and device code. See the
[prefill comparison](../../../../../docs/evidence/2026-12-28-glm11-prefill-gqa6/README.md).

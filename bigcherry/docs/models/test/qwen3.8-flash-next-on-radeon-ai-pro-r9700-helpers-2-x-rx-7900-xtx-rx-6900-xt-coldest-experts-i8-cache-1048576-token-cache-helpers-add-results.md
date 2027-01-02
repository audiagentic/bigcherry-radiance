# Qwen3.8-Flash-Next on Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT (coldest experts) (i8 cache, 1,048,576-token cache, helpers add results)

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen3.8-Flash-Next page](../qwen3.8-flash-next.md).

![Qwen3.8-Flash-Next on Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT (coldest experts) (i8 cache, 1,048,576-token cache, helpers add results): what each card holds and how one step flows](qwen3.8-flash-next-on-radeon-ai-pro-r9700-helpers-2-x-rx-7900-xtx-rx-6900-xt-coldest-experts-i8-cache-1048576-token-cache-helpers-add-results.svg)

## Measured

[What was measured with it](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/flashnext-4gpu-1m-cache.md#performance), with the release it was measured on.

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `kv-cache-tokens` | 1048576 | not set |

## Settings

Replace the model path, and adjust `cards` to your own numbering.

```yaml
cards:
- 0
server:
  host: 127.0.0.1
  port: 8000
  kernels: libr4d-bc,libr4d,libr3moe,spechub,libref
models:
  mymodel:
    model: /path/to/model.rad
    tp: 1
    max-num-seqs: 8
    kv-cache-tokens: 1048576
    max-num-batched-tokens: 2048
    checkpoint-interval: 4096
    placement: expert_tiered
    kv-cache-dtype: i8
    reasoning-effort-map: high=xhigh,max=xhigh
    num-speculative-tokens: 4
    draft-verify: traversal
    draft-depth: adaptive
    draft-depth-load: 'on'
    prefix-resume: nearest
    rope-scaling: yarn:2
    prefill-interleave: 0
x-bigcherry:
  description: 'Qwen3.8-Flash-Next on Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT (coldest experts)'
  schema: 1
  ranks:
  - arch: gfx1201
    count: 1
  helpers:
  - arch: gfx1100
    count: all
    placement: head
  - arch: gfx1030
    count: 1
    placement: tail
  handoff:
    heat: /path/to/your-model.hot-first
    heat-form: hot-first
    histogram-period-s: 1
    small-lanes:
    - 5
    - 32
  helper:
    combine: true
    run: engine
```

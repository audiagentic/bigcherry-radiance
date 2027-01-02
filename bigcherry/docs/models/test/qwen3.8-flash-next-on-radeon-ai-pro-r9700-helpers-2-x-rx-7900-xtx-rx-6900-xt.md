# Qwen3.8-Flash-Next on Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen3.8-Flash-Next page](../qwen3.8-flash-next.md).

![Qwen3.8-Flash-Next on Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT: what each card holds and how one step flows](qwen3.8-flash-next-on-radeon-ai-pro-r9700-helpers-2-x-rx-7900-xtx-rx-6900-xt.svg)

## Measured

Not measured on the current release. [Earlier records, where there are any](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/flashnext-2xtx-rdna2-head.md#performance).

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `draft-depth` | not set | adaptive |
| `draft-depth-load` | not set | on |
| `draft-verify` | not set | traversal |
| `kv-cache-tokens` | 524288 | not set |
| `num-speculative-tokens` | 3 | 4 |
| `prefill-interleave` | not set | 0 |
| `x-bigcherry.handoff.small-lanes` | not set | 5; 32 |
| `x-bigcherry.helper.combine` | not set | True |
| `x-bigcherry.helper.run` | not set | engine |
| `x-bigcherry.helpers` | arch gfx1100, count all, placement head, share 5; arch gfx1030, count 1, placement head, share 1 | arch gfx1100, count all, placement head; arch gfx1030, count 1, placement tail |

## Settings

Replace the model path, and adjust `cards` to your own numbering.

```yaml
cards:
- 0
server:
  host: 127.0.0.1
  port: 8000
  kernels: libr4d-bc,libr4d,libr3moe,libref
models:
  mymodel:
    model: /path/to/model.rad
    tp: 1
    max-num-seqs: 8
    kv-cache-tokens: 524288
    max-num-batched-tokens: 2048
    checkpoint-interval: 4096
    placement: expert_tiered
    kv-cache-dtype: i8
    reasoning-effort-map: high=xhigh,max=xhigh
    num-speculative-tokens: 3
    prefix-resume: nearest
    rope-scaling: yarn:2
x-bigcherry:
  description: 'Qwen3.8-Flash-Next on Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT'
  schema: 1
  ranks:
  - arch: gfx1201
    count: 1
  helpers:
  - arch: gfx1100
    count: all
    placement: head
    share: 5
  - arch: gfx1030
    count: 1
    placement: head
    share: 1
  handoff:
    heat: /path/to/your-model.hot-first
    heat-form: hot-first
    histogram-period-s: 1
```

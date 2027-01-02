# Qwen3.8-Flash-Next on 2 x RX 7900 XTX; helpers: Radeon AI PRO R9700, RX 6900 XT (coldest experts), HCBF16 weights

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen3.8-Flash-Next page](../qwen3.8-flash-next.md).

![Qwen3.8-Flash-Next on 2 x RX 7900 XTX; helpers: Radeon AI PRO R9700, RX 6900 XT (coldest experts), HCBF16 weights: what each card holds and how one step flows](qwen3.8-flash-next-on-2-x-rx-7900-xtx-helpers-radeon-ai-pro-r9700-rx-6900-xt-coldest-experts-hcbf16-weights.svg)

## Measured

Not measured on the current release. [Earlier records, where there are any](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/flashnext-tp2xtx.md#performance).

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `draft-depth` | not set | adaptive |
| `draft-depth-load` | not set | on |
| `draft-verify` | not set | traversal |
| `kv-cache-tokens` | 524288 | not set |
| `model` | qwen3.8-next-flash-hcbf16.rad | qwen3.8-next-flash-fp8-iq4r-moe.rad |
| `num-speculative-tokens` | 3 | 4 |
| `p2p` | off | not set |
| `prefill-interleave` | not set | 0 |
| `tp` | 2 | 1 |
| `tp-wire` | exact | not set |
| `x-bigcherry.handoff.small-lanes` | not set | 5; 32 |
| `x-bigcherry.helper.run` | not set | engine |
| `x-bigcherry.helpers` | arch gfx1201, count 1, placement head; arch gfx1030, count 1, placement tail | arch gfx1100, count all, placement head; arch gfx1030, count 1, placement tail |
| `x-bigcherry.memory.host-pool-mib` | 2048 | not set |
| `x-bigcherry.ranks` | arch gfx1100, count 2 | arch gfx1201, count 1 |

## Settings

Replace the model path, and adjust `cards` to your own numbering.

```yaml
cards:
- 0
- 1
server:
  host: 127.0.0.1
  port: 8000
models:
  mymodel:
    model: /path/to/model.rad
    tp: 2
    tp-wire: exact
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
    p2p: 'off'
x-bigcherry:
  description: 'Qwen3.8-Flash-Next on 2 x RX 7900 XTX; helpers: Radeon AI PRO R9700, RX 6900 XT (coldest experts)'
  schema: 1
  ranks:
  - arch: gfx1100
    count: 2
  helpers:
  - arch: gfx1201
    count: 1
    placement: head
  - arch: gfx1030
    count: 1
    placement: tail
  memory:
    host-pool-mib: 2048
  handoff:
    heat: /path/to/your-model.hot-first
    heat-form: hot-first
    histogram-period-s: 1
  helper:
    combine: true
```

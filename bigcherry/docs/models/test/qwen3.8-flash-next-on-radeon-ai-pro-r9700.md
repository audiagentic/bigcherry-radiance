# Qwen3.8-Flash-Next on Radeon AI PRO R9700

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen3.8-Flash-Next page](../qwen3.8-flash-next.md).

![Qwen3.8-Flash-Next on Radeon AI PRO R9700: what each card holds and how one step flows](qwen3.8-flash-next-on-radeon-ai-pro-r9700.svg)

## Measured

Not measured on the current release. [Earlier records, where there are any](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/flashnext-r9700.md#performance).

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `draft-depth` | not set | adaptive |
| `draft-depth-load` | not set | on |
| `draft-verify` | not set | traversal |
| `kv-cache-tokens` | 524288 | not set |
| `ngram-placement` | disk | not set |
| `num-speculative-tokens` | 3 | 4 |
| `prefill-interleave` | not set | 0 |
| `x-bigcherry.handoff.heat-form` | not set | hot-first |
| `x-bigcherry.handoff.histogram-period-s` | not set | 1 |
| `x-bigcherry.handoff.small-lanes` | not set | 5; 32 |
| `x-bigcherry.helper.combine` | not set | True |
| `x-bigcherry.helper.run` | not set | engine |
| `x-bigcherry.helpers` | not set | arch gfx1100, count all, placement head; arch gfx1030, count 1, placement tail |
| `x-bigcherry.memory.host-kv-mib` | 0 | not set |

## Settings

Replace the model path, and adjust `cards` to your own numbering.

```yaml
cards:
- 0
server:
  host: 127.0.0.1
  port: 8000
  kernels: libr4d-bc,libr4d,libref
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
    ngram-placement: disk
    num-speculative-tokens: 3
    prefix-resume: nearest
    rope-scaling: yarn:2
x-bigcherry:
  description: Qwen3.8-Flash-Next on Radeon AI PRO R9700
  schema: 1
  ranks:
  - arch: gfx1201
    count: 1
  memory:
    host-kv-mib: 0
```

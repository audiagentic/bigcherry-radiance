# Qwen3.8-27B on 2 x RX 7900 XTX

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen3.8-27B page](../qwen3.8-27b.md).

![Qwen3.8-27B on 2 x RX 7900 XTX: what each card holds and how one step flows](qwen3.8-27b-on-2-x-rx-7900-xtx.svg)

## Measured

Not measured on the current release. [Earlier records, where there are any](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/qwen27b-2xtx.md#performance).

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `draft-short-from` | not set | 2 |
| `max-num-batched-tokens` | 4096 | 2048 |
| `num-speculative-tokens` | 3 | 7 |
| `prefill-governor` | not set | kind=budget;factor=1.5;long_tokens=16384;order=remaining;age_ms=120000 |
| `prefill-interleave` | not set | 2 |
| `tp` | 2 | 3 |
| `tp-ownership` | not set | kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12 |
| `tp-wire` | wht6 | exact |
| `x-bigcherry.ranks` | arch gfx1100, count 2 | arch gfx1100, count 2; arch gfx1201, count 1 |
| `x-bigcherry.tuning.tune-pin` | not set | all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1,ts_pieces_low=2,ts_pieces_low_min=49152 |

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
    tp-wire: wht6
    max-num-seqs: 8
    max-num-batched-tokens: 4096
    checkpoint-interval: 4096
    placement: expert_tiered
    kv-cache-dtype: bf16_i8
    reasoning-effort-map: high=xhigh,max=xhigh
    ngram-placement: disk
    num-speculative-tokens: 3
    draft-hybrid: 'off'
    checkpoint-draft-window: true
    kv-cache-method: overlap
    prefix-cache-early-publish: true
    prefix-resume: nearest
    rope-scaling: yarn:4
    p2p: 'off'
    pipelined-prefill: 'on'
    pipelined-prefill-min-rows: 256
x-bigcherry:
  description: Qwen3.8-27B on 2 x RX 7900 XTX
  schema: 1
  ranks:
  - arch: gfx1100
    count: 2
  memory:
    host-pool-mib: 0
    host-kv-mib: auto
```

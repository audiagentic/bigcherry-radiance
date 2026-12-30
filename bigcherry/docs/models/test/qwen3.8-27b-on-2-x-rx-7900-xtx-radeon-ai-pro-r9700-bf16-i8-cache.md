# Qwen3.8-27B on 2 x RX 7900 XTX, Radeon AI PRO R9700 (bf16_i8 cache)

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen3.8-27B page](../qwen3.8-27b.md).

![Qwen3.8-27B on 2 x RX 7900 XTX, Radeon AI PRO R9700 (bf16_i8 cache): what each card holds and how one step flows](qwen3.8-27b-on-2-x-rx-7900-xtx-radeon-ai-pro-r9700-bf16-i8-cache.svg)

## Measured

Not measured on the current release. [Earlier records, where there are any](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/qwen27b-tp3-q8-capacity.md#performance).

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `draft-short-from` | not set | 2 |
| `num-speculative-tokens` | 3 | 7 |
| `prefill-governor` | not set | kind=budget;factor=1.5;long_tokens=16384;order=remaining;age_ms=120000 |
| `prefill-interleave` | not set | 2 |
| `x-bigcherry.tuning.tune-pin` | all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1 | all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1,ts_pieces_low=2,ts_pieces_low_min=49152 |

## Settings

Replace the model path, and adjust `cards` to your own numbering.

```yaml
cards:
- 0
- 1
- 2
server:
  host: 127.0.0.1
  port: 8000
models:
  mymodel:
    model: /path/to/model.rad
    tp: 3
    tp-wire: exact
    max-num-seqs: 8
    max-num-batched-tokens: 2048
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
    tp-ownership: kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12
x-bigcherry:
  description: Qwen3.8-27B on 2 x RX 7900 XTX, Radeon AI PRO R9700
  tuning:
    tune-pin: all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1
  schema: 1
  ranks:
  - arch: gfx1100
    count: 2
  - arch: gfx1201
    count: 1
  memory:
    host-pool-mib: 0
    host-kv-mib: auto
```

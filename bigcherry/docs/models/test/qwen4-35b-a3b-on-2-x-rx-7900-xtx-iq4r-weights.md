# Qwen4-35B-A3B on 2 x RX 7900 XTX, IQ4R weights

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen4-35B-A3B page](../qwen4-35b-a3b.md).

![Qwen4-35B-A3B on 2 x RX 7900 XTX, IQ4R weights: what each card holds and how one step flows](qwen4-35b-a3b-on-2-x-rx-7900-xtx-iq4r-weights.svg)

## Measured

[What was measured with it](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/qwen4-tp2-xtx-iq4r.md#performance), with the release it was measured on.

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `draft-hybrid` | not set | off |
| `expert-split` | not set | 86,86,84 |
| `kv-cache-tokens` | 1048576 | not set |
| `max-model-len` | not set | 1048576 |
| `model` | qwen4-35b-a3b-iq4r-v4-df2.rad | qwen4-35b-a3b-iq8r-df2.rad |
| `tp` | 2 | 3 |
| `x-bigcherry.ranks` | arch gfx1100, count 2 | arch gfx1100, count 2; arch gfx1201, count 1 |
| `x-bigcherry.tuning.tune-pin` | not set | all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1 |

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
    kv-cache-tokens: 1048576
    placement: expert_tiered
    kv-cache-dtype: i8
    num-speculative-tokens: 3
    ngram-placement: ram
    prefix-resume: nearest
    checkpoint-draft-window: true
    rope-scaling: none
    reasoning-effort-map: high=xhigh,max=xhigh
    p2p: 'off'
x-bigcherry:
  description: Qwen4-35B-A3B on 2 x RX 7900 XTX
  schema: 1
  ranks:
  - arch: gfx1100
    count: 2
  memory:
    host-kv-mib: auto
```

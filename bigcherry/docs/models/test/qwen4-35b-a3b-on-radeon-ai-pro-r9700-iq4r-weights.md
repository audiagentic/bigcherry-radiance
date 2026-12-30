# Qwen4-35B-A3B on Radeon AI PRO R9700, IQ4R weights

A test layout: we try settings with it. It is not the recommended one, and the release test does not run it. The recommended layout is on the [Qwen4-35B-A3B page](../qwen4-35b-a3b.md).

![Qwen4-35B-A3B on Radeon AI PRO R9700, IQ4R weights: what each card holds and how one step flows](qwen4-35b-a3b-on-radeon-ai-pro-r9700-iq4r-weights.svg)

## Measured

[What was measured with it](https://github.com/audiagentic/bigcherry/blob/main/docs/reference/engines/radiance/models/configs/qwen4-r9700-iq4r.md#performance), with the release it was measured on.

## Differences from the recommended layout

| Setting | This layout | Recommended |
| --- | --- | --- |
| `checkpoint-draft-window` | False | True |
| `draft-hybrid` | not set | off |
| `draft-window` | adaptive | not set |
| `expert-split` | not set | 86,86,84 |
| `kv-cache-tokens` | 1048576 | not set |
| `max-model-len` | not set | 1048576 |
| `model` | qwen4-35b-a3b-iq4r-v4-df2.rad | qwen4-35b-a3b-iq8r-df2.rad |
| `num-speculative-tokens` | 7 | 3 |
| `p2p` | not set | off |
| `tp` | 1 | 3 |
| `tp-wire` | not set | exact |
| `x-bigcherry.memory.host-kv-mib` | 0 | auto |
| `x-bigcherry.ranks` | arch gfx1201, count 1 | arch gfx1100, count 2; arch gfx1201, count 1 |
| `x-bigcherry.tuning.tune-pin` | not set | all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1 |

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
    kv-cache-tokens: 1048576
    placement: expert_tiered
    num-speculative-tokens: 7
    draft-window: adaptive
    checkpoint-draft-window: false
    kv-cache-dtype: i8
    ngram-placement: ram
    prefix-resume: nearest
    rope-scaling: none
    reasoning-effort-map: high=xhigh,max=xhigh
x-bigcherry:
  description: Qwen4-35B-A3B on Radeon AI PRO R9700
  schema: 1
  ranks:
  - arch: gfx1201
    count: 1
  memory:
    host-kv-mib: 0
```

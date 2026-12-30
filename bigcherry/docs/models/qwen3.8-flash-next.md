# Qwen3.8-Flash-Next

A mixture-of-experts model that is larger than any of our cards. One card runs it; three helper cards compute most of the experts.

```mermaid
flowchart LR
  classDef engine fill:#dbeafe,stroke:#2563eb,color:#111
  classDef helper fill:#ffedd5,stroke:#c2410c,color:#111
  classDef memory fill:#f3f4f6,stroke:#6b7280,color:#111
  E["<b>Radeon AI PRO R9700</b><br/>runs all layers<br/>INT8 KV cache<br/>the experts that still fit"]
  A["<b>RX 7900 XTX</b><br/>helper: the busiest experts"]
  B["<b>RX 7900 XTX</b><br/>helper: the busiest experts"]
  C["<b>RX 6900 XT</b><br/>helper: some of the least used experts"]
  H[("<b>Main memory</b><br/>rows to the helpers, results back<br/>saved conversations<br/>experts that fit on no card")]
  E <--> H
  A <--> H
  B <--> H
  C <--> H
  class E engine
  class A,B,C helper
  class H memory
```

The helpers do not join the split. For each layer they receive the rows for their experts, compute them and send the results back. While a prompt is being read, each helper adds its results up first and returns one sum; on the few rows of a reply step it does not.

## Speed

<!-- generated:figures -->
| Measured | One client | Eight clients together |
| --- | ---: | ---: |
| Everyday prompts, tokens a second | 141 | 382 |
| Repetitive text, tokens a second | 163 | 380 |
| Time for one decode step, everyday prompts | 18.9 ms | 42.8 ms |

A new long prompt that joins four running replies gets its first token after 2.2 s.

BC Radiance 2140.0.0, 29 December 2026, stock power. One run. Tokens a second include drafting and depend on the text.
<!-- /generated -->

## Why this layout

Using the two XTX as the engine instead read a 32K prompt about 22 % slower, with mixed results for replies (December 2026). Giving the RX 6900 XT only a quarter share of its memory for experts brought the first token of a 27K prompt 23 % sooner than a full share.

## Settings

<!-- generated:file -->
The model file is [qwen3.8-next-flash-fp8-iq4r-moe.rad](https://huggingface.co/StillDeadcode/qwen3.8-next-flash-fp8-iq4r-moe/blob/8267a67384583f6be309981baf878b09ff900a9a/qwen3.8-next-flash-fp8-iq4r-moe.rad), 113.6 GiB on Hugging Face, from StillDeadcode: FP8 weights with IQ4R experts.
<!-- /generated -->

Replace the model path and the ranking file, and adjust `cards` to your own numbering (`bc-serve --detect` lists
the cards).

<!-- generated:settings -->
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
  description: 'Qwen3.8-Flash-Next on Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT'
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
```
<!-- /generated -->

## Features set in these settings

Some other features are on by default; the features page says which.

<!-- generated:features -->
### Experts and helpers

- **Helper cards for experts**: Extra cards hold and compute experts that do not fit on the engine cards.
- **Helpers sum their own results**: While prompts are read, helper cards add up their expert outputs before sending them back.
- **Expert placement by use**: Keeps the most used experts on the faster cards, from a record of earlier use.
- **Helper prequeue**: A helper card queues its next expert rows ahead of the hand-off, so each step waits less. On by default.

### Cache and sessions

- **Conversation cache format**: Stores the key-value cache in fewer bytes, so longer conversations fit.
- **Sessions and context length**: Sets how many conversations run at once and how long each may be.
- **Reuse of repeated text**: Skips reading the part of a prompt that an earlier request already read.

### Drafting

- **Drafting**: Guesses several tokens ahead and checks them in one step, which makes replies faster.
- **Draft depth that adjusts itself**: Drafts further when the guesses are good and less when they are not.

### Serving and operations

- **Replies keep flowing while a prompt is read**: Shares each step between running replies and new prompts.
- **Tool calls and thinking output**: Formats tool calls and reasoning the way clients expect.

### Kernels

- **Kernel choice by card**: Picks the GPU kernel libraries and where large tables live, for each card type.
<!-- /generated -->

[All features](../BIGCHERRY_FEATURES.md)

## Limits

The window beyond 262,144 tokens uses static YaRN (factor 2). The ranking file is not shipped; the features page says how to make your own. Eight sessions share the cache, so not all can be at the longest length at once.

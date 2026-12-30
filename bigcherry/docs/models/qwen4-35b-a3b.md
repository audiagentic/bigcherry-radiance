# Qwen4-35B-A3B

A mixture-of-experts model with int8 weights on three cards: two equal ones and a larger third.

![Qwen4-35B-A3B: what each card holds and how one step flows](qwen4-35b-a3b.svg)

Each card holds whole experts: 86 of the 256 in each layer on each of the two equal cards and 84 on the third, which keeps no conversation cache. Every expert is on a card. The n-gram table stays in main memory to leave room on the cards.

## Speed

<!-- generated:figures -->
Not measured yet with today's settings.
<!-- /generated -->

## Why this layout

The third card, added in December 2026, holds about a third more conversation cache with no expert in main memory, and generates more tokens a second than two cards did. A cold prompt is about 12 % slower. An R9700 as a helper instead was about 40 % slower.

## Settings

<!-- generated:file -->
The model file is [qwen4-35b-a3b-iq8r-df2.rad](https://huggingface.co/StillDeadcode/qwen4-35b-a3b-iq8r-rtn/blob/7e3f4bfd8a54687af4be6066ee30508b51b7e84b/qwen4-35b-a3b-iq8r-df2.rad), 54.2 GiB on Hugging Face, from StillDeadcode: IQ8R weights with a DFlash2 drafter. This is the earlier upload that we measured; the repository now also offers a newer file with another drafter.
<!-- /generated -->

Replace the model path, and adjust `cards` to your own numbering (`bc-serve --detect` lists
the cards).

<!-- generated:settings -->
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
    max-model-len: 1048576
    placement: expert_tiered
    kv-cache-dtype: i8
    num-speculative-tokens: 3
    draft-hybrid: 'off'
    ngram-placement: ram
    prefix-resume: nearest
    checkpoint-draft-window: true
    rope-scaling: none
    reasoning-effort-map: high=xhigh,max=xhigh
    p2p: 'off'
    expert-split: 86,86,84
x-bigcherry:
  description: Qwen4-35B-A3B on 2 x RX 7900 XTX and Radeon AI PRO R9700
  tuning:
    tune-pin: all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1
  schema: 1
  ranks:
  - arch: gfx1100
    count: 2
  - arch: gfx1201
    count: 1
  memory:
    host-kv-mib: auto
```
<!-- /generated -->

## Features set in these settings

Some other features are on by default; the features page says which.

<!-- generated:features -->
### Splitting across cards

- **Several cards as one engine**: Splits a model's work across two or more cards.
- **Expert shares by card**: Sets how many experts each card computes.

### Without P2P

- **Card-to-card exchange**: Chooses how cards pass results to each other over PCIe.

### Cache and sessions

- **Conversation cache format**: Stores the key-value cache in fewer bytes, so longer conversations fit.
- **Sessions and context length**: Sets how many conversations run at once and how long each may be.
- **Conversations saved in host memory**: Moves a conversation that leaves the card into RAM and brings it back without reading it again.
- **Reuse of repeated text**: Skips reading the part of a prompt that an earlier request already read.

### Drafting

- **Drafting**: Guesses several tokens ahead and checks them in one step, which makes replies faster.

### Serving and operations

- **Tool calls and thinking output**: Formats tool calls and reasoning the way clients expect.

### Kernels

- **Kernel choice by card**: Picks the GPU kernel libraries and where large tables live, for each card type.
<!-- /generated -->

[All features](../BIGCHERRY_FEATURES.md)

## Limits

At the full window part of the experts can move to main memory, which slows replies. Eight sessions share the cache, so not all can be at the longest length at once.

## Test layouts

Layouts we try settings with. They are not the recommended one.

<!-- generated:tests -->
- [Qwen4-35B-A3B on Radeon AI PRO R9700, IQ4R weights](test/qwen4-35b-a3b-on-radeon-ai-pro-r9700-iq4r-weights.md)
- [Qwen4-35B-A3B on 2 x RX 7900 XTX, IQ4R weights](test/qwen4-35b-a3b-on-2-x-rx-7900-xtx-iq4r-weights.md)
<!-- /generated -->

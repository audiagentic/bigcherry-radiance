# Qwen3.8-27B

A dense model with int8 weights and a built-in drafter, shared by three unequal cards.

![Qwen3.8-27B: what each card holds and how one step flows](qwen3.8-27b.svg)

All three cards work on every layer. The R9700 has the most memory and the slowest link, so it holds half the cache and does less of the arithmetic.

- The exchange through main memory is exact. Each card writes its part, adds up one share and writes it once, and then all cards read the finished shares, several times a layer, in both directions at once.
- A single reply drafts up to 7 tokens a step, and 3 once two replies are decoding. All three cards check the same draft.
- Long prompt steps run in overlapping pieces, so one card computes while another exchanges. Two reply steps run between prompt pieces, and long prompts cannot crowd out short ones.
- Each card keeps the cache of its own heads, BF16 keys and INT8 values. A request that starts like a prompt still being read shares its finished part.

## Speed

<!-- generated:figures -->
| Measured | One client | Eight clients together |
| --- | ---: | ---: |
| Everyday prompts, tokens a second | 163 | 571 |
| Repetitive text, tokens a second | 271 | 783 |
| Time for one decode step, everyday prompts | 21.1 ms | 30.6 ms |

A prompt of 35K tokens is read at 2,521 tokens a second. A new long prompt that joins four running replies gets its first token after 2.8 s.

Release test of BC Radiance 2140.5.0, 30 December 2026, stock power. One run. Tokens a second include drafting and depend on the text.

Shared KV cache: 931,504 tokens. One session can use up to 931,504 tokens.
<!-- /generated -->

## Why this layout

With the exact exchange, three cards decoded 16 % faster than the two XTX alone at six clients and 13 % faster at eight (November 2026). The R9700 also adds room for the cache.

## Settings

<!-- generated:file -->
The model file is [qwen3.8-27b-iq8r-dflash.rad](https://huggingface.co/StillDeadcode/qwen3.8-27b-iq8r-dflash/blob/c127a34140e4cbc5c7c1a1925810f323b3f10920/qwen3.8-27b-iq8r-dflash.rad), 28.8 GiB on Hugging Face, from StillDeadcode: int8 weights with a DFlash2 drafter.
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
    max-num-batched-tokens: 2048
    checkpoint-interval: 4096
    placement: expert_tiered
    kv-cache-dtype: bf16_i8
    reasoning-effort-map: high=xhigh,max=xhigh
    ngram-placement: disk
    num-speculative-tokens: 7
    draft-hybrid: 'off'
    draft-short-from: 2
    checkpoint-draft-window: true
    kv-cache-method: overlap
    prefix-cache-early-publish: true
    prefix-resume: nearest
    rope-scaling: yarn:4
    p2p: 'off'
    pipelined-prefill: 'on'
    pipelined-prefill-min-rows: 256
    prefill-governor: kind=budget;factor=1.5;long_tokens=16384;order=remaining;age_ms=120000
    prefill-interleave: 2
    tp-ownership: kv=1,1,2;ffn=6656,6656,4096;lk=6,6,4;lv=18,18,12
x-bigcherry:
  description: Qwen3.8-27B on 2 x RX 7900 XTX, Radeon AI PRO R9700
  tuning:
    tune-pin: all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1,ts_pieces_low=2,ts_pieces_low_min=49152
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
<!-- /generated -->

## Features set in these settings

Some other features are on by default; the features page says which.

<!-- generated:features -->
### Splitting across cards

- **Several cards as one engine**: Splits a model's work across two or more cards.
- **Uneven work shares**: Gives each card its own share of each part of the model, so that unlike cards can work together.
- **Pipelined prompt reading**: Reads a long prompt in overlapping pieces, so that one card computes while another exchanges.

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

- **Replies keep flowing while a prompt is read**: Shares each step between running replies and new prompts.
- **Tool calls and thinking output**: Formats tool calls and reasoning the way clients expect.

### Kernels

- **Kernel choice by card**: Picks the GPU kernel libraries and where large tables live, for each card type.
<!-- /generated -->

[All features](../BIGCHERRY_FEATURES.md)

## Limits

The window beyond 262,144 tokens uses static YaRN (factor 4). Eight sessions share the cache, so not all can be at the longest length at once.

## Test layouts

Layouts we try settings with. They are not the recommended one.

<!-- generated:tests -->
- [Qwen3.8-27B on 2 x RX 7900 XTX](test/qwen3.8-27b-on-2-x-rx-7900-xtx.md)
- [Qwen3.8-27B on 2 x RX 7900 XTX, Radeon AI PRO R9700 (bf16 cache)](test/qwen3.8-27b-on-2-x-rx-7900-xtx-radeon-ai-pro-r9700-bf16-cache.md)
- [Qwen3.8-27B on 2 x RX 7900 XTX, Radeon AI PRO R9700 (bf16_i8 cache)](test/qwen3.8-27b-on-2-x-rx-7900-xtx-radeon-ai-pro-r9700-bf16-i8-cache.md)
<!-- /generated -->

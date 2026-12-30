# Qwen4-35B-A3B

A mixture-of-experts model with int8 weights on two equal cards. The fastest of our five for everyday prompts.

![Qwen4-35B-A3B: what each card holds and how one step flows](qwen4-35b-a3b.svg)

Each card holds whole experts, 128 of the 256 in each layer. The n-gram table stays in main memory to leave room on the cards.

## Speed

<!-- generated:figures -->
| Measured | One client | Eight clients together |
| --- | ---: | ---: |
| Everyday prompts, tokens a second | 238 | 724 |
| Repetitive text, tokens a second | 333 | 1050 |
| Time for one decode step, everyday prompts | 10.2 ms | 23.6 ms |

A prompt of 35K tokens is read at 6,435 tokens a second. A new long prompt that joins four running replies gets its first token after 1.3 s.

Release test of BC Radiance 2140.5.0, 30 December 2026, stock power. One run. Tokens a second include drafting and depend on the text.

Shared KV cache: 1,048,688 tokens. One session can use up to 1,048,576 tokens.
<!-- /generated -->

## Why this layout

More cards made it slower: in December 2026 a third card in the split made a step about 5 % slower, and an R9700 helper about 40 % slower, in separate runs.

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
    draft-hybrid: 'off'
    ngram-placement: ram
    prefix-resume: nearest
    checkpoint-draft-window: true
    rope-scaling: none
    reasoning-effort-map: high=xhigh,max=xhigh
    p2p: 'off'
    expert-split: 128,128
x-bigcherry:
  description: Qwen4-35B-A3B on 2 x RX 7900 XTX
  schema: 1
  ranks:
  - arch: gfx1100
    count: 2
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

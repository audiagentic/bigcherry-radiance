# NemoChonk Nano 95B-A7B

A mixture-of-experts model with sparse attention, held completely on three cards, with room for about 2.7 million cached tokens.

```mermaid
flowchart LR
  classDef engine fill:#dbeafe,stroke:#2563eb,color:#111
  classDef helper fill:#ffedd5,stroke:#c2410c,color:#111
  classDef memory fill:#f3f4f6,stroke:#6b7280,color:#111
  A["<b>RX 7900 XTX</b><br/>half the dense feed-forward<br/>214 experts a layer"]
  B["<b>RX 7900 XTX</b><br/>half the dense feed-forward<br/>214 experts a layer"]
  C["<b>Radeon AI PRO R9700</b><br/>sparse attention and its index<br/>the whole KV cache<br/>84 experts a layer"]
  H[("<b>Main memory</b><br/>card-to-card exchange<br/>image encoder<br/>saved conversations")]
  A <--> H
  B <--> H
  C <--> H
  class A,B,C engine
  class H memory
```

The cards do different jobs. The R9700 has the most memory, so it does the attention and holds the whole cache; the XTX do the dense arithmetic and most of the experts.

## Speed

<!-- generated:figures -->
| Measured | One client | Eight clients together |
| --- | ---: | ---: |
| Everyday prompts, tokens a second | 194 | 586 |
| Repetitive text, tokens a second | 306 | 1099 |
| Time for one decode step, everyday prompts | 11.7 ms | 23.9 ms |

A new long prompt that joins four running replies gets its first token after 3.1 s.

BC Radiance 2140.0.0, 29 December 2026, stock power. One run. Tokens a second include drafting and depend on the text.
<!-- /generated -->

## Why this layout

Moving experts from the R9700 to the XTX, together with the BF16/INT8 cache, made room for 2.5 times as many cached tokens. Adding the RX 6900 XT as a helper did not make it faster.

## Settings

<!-- generated:file -->
The model file is [nemochonk-nano-iq8r.rad](https://huggingface.co/1337Hero/nemochonk-nano-native-radiance/blob/a917529abc0e5ae385d600b3dcab8bd0980ad584/nemochonk-nano-iq8r.rad), 55.1 GiB on Hugging Face, a community conversion by 1337Hero: IQ8R weights with an int8 output head.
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
    p2p: 'off'
    pipelined-prefill: 'off'
    tp-ownership: kv=0,0,1;kvfirst=0,0,0;q=0,0,16;lk=10,10,4;lv=10,10,4;ffn=6144,6144,0;shx=1536,1536,1024
    expert-split: 214,214,84
    placement: expert_tiered
    vision-tower-placement: ram
    kv-cache-dtype: bf16_i8
    rope-scaling: none
    max-num-seqs: 8
    max-num-batched-tokens: 2048
    num-speculative-tokens: 3
    draft-window: adaptive
    prefill-interleave: auto:1
    draft-verify: block
    draft-coupling: 'on'
    reasoning-effort-map: medium=high,xhigh=max
x-bigcherry:
  description: NemoChonk Nano 95B-A7B on 2 x RX 7900 XTX, Radeon AI PRO R9700
  tuning:
    tune-pin: all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1
  schema: 1
  ranks:
  - arch: gfx1100
    count: 2
  - arch: gfx1201
    count: 1
  memory:
    host-pool-mib: 8192
    host-kv-mib: auto
```
<!-- /generated -->

## Features set in these settings

Some other features are on by default; the features page says which.

<!-- generated:features -->
### Splitting across cards

- **Several cards as one engine**: Splits a model's work across two or more cards.
- **Uneven work shares**: Gives each card its own share of each part of the model, so that unlike cards can work together.
- **Expert shares by card**: Sets how many experts each card computes.

### Without P2P

- **Card-to-card exchange**: Chooses how cards pass results to each other over PCIe.

### Cache and sessions

- **Conversation cache format**: Stores the key-value cache in fewer bytes, so longer conversations fit.
- **Sessions and context length**: Sets how many conversations run at once and how long each may be.
- **Conversations saved in host memory**: Moves a conversation that leaves the card into RAM and brings it back without reading it again.

### Drafting

- **Drafting**: Guesses several tokens ahead and checks them in one step, which makes replies faster.
- **Drafting with the model's own draft head**: Uses the draft head that ships with the model.

### Serving and operations

- **Replies keep flowing while a prompt is read**: Shares each step between running replies and new prompts.
- **Where the image encoder lives**: Keeps the vision part on a card or in RAM.
- **Tool calls and thinking output**: Formats tool calls and reasoning the way clients expect.

### Kernels

- **Kernel choice by card**: Picks the GPU kernel libraries and where large tables live, for each card type.
<!-- /generated -->

[All features](../BIGCHERRY_FEATURES.md)

## Limits

With several clients, repeated runs at temperature 0 can differ, because the draft depth adapts to timing. Eight sessions share the cache, so not all can be at the longest length at once.

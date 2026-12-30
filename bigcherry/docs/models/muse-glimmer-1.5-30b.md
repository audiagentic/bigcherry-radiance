# Muse Glimmer 1.5 30B

A dense model with image input and int8 weights, shared by three unequal cards with room for about 2.4 million cached tokens.

```mermaid
flowchart LR
  classDef engine fill:#dbeafe,stroke:#2563eb,color:#111
  classDef helper fill:#ffedd5,stroke:#c2410c,color:#111
  classDef memory fill:#f3f4f6,stroke:#6b7280,color:#111
  A["<b>RX 7900 XTX</b><br/>copy of the first KV head<br/>7,424 feed-forward rows"]
  B["<b>RX 7900 XTX</b><br/>copy of the first KV head<br/>7,424 feed-forward rows"]
  C["<b>Radeon AI PRO R9700</b><br/>the second KV head<br/>5,120 feed-forward rows"]
  H[("<b>Main memory</b><br/>card-to-card exchange<br/>image encoder<br/>saved conversations")]
  A <--> H
  B <--> H
  C <--> H
  class A,B,C engine
  class H memory
```

The model has only two KV heads. Each XTX keeps a copy of the first and the R9700 keeps the second, so all three can take part in attention.

## Speed

<!-- generated:figures -->
| Measured | One client | Eight clients together |
| --- | ---: | ---: |
| Everyday prompts, tokens a second | 136 | 454 |
| Repetitive text, tokens a second | 306 | 698 |
| Time for one decode step, everyday prompts | 22.6 ms | 33.8 ms |

A new long prompt that joins four running replies gets its first token after 6.6 s.

BC Radiance 2140.0.0, 29 December 2026, stock power. One run. Tokens a second include drafting and depend on the text.
<!-- /generated -->

## Why this layout

The three cards share 2,426,400 cached tokens, against 1,567,472 on two XTX. The coded exchange, on for large prompt steps, gave eight clients reviewing code 2.5 and 6.0 % more output in two runs. A single long prompt was not faster.

## Settings

<!-- generated:file -->
The model file is [Muse-Glimmer-1.5-30B-IQ8R.rad](https://huggingface.co/Danielkgr/Muse-Glimmer-1.5-30B-IQ8R-Radiance/blob/dc1fe61cf34d65a9d997602ff489d0d9d219d5a1/Muse-Glimmer-1.5-30B-IQ8R.rad), 34.0 GiB on Hugging Face, a community conversion by Danielkgr: IQ8R weights with a DFlash2 drafter.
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
    placement: expert_tiered
    kv-cache-dtype: bf16_i8
    num-speculative-tokens: 7
    draft-short-from: 2
    draft-hybrid: 'off'
    draft-verify: block
    prefill-interleave: auto:1
    vision-tower-placement: ram
    rope-scaling: none
    p2p: 'off'
    tp-ownership: kv=1,1,1;kvfirst=0,0,1;q=8,8,16;ffn=7424,7424,5120
x-bigcherry:
  description: Muse Glimmer 1.5 30B on 2 x RX 7900 XTX, Radeon AI PRO R9700
  tuning:
    tune-pin: all_reduce:nblocks=4,nthreads=256,ts_pieces=8,ts_fuse=1,ts_once=1,ts_duplex=1,ts_pieces_low=2,ts_pieces_min=524288,ts_coded_min=524288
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

### Without P2P

- **Card-to-card exchange**: Chooses how cards pass results to each other over PCIe.

### Cache and sessions

- **Conversation cache format**: Stores the key-value cache in fewer bytes, so longer conversations fit.
- **Sessions and context length**: Sets how many conversations run at once and how long each may be.
- **Conversations saved in host memory**: Moves a conversation that leaves the card into RAM and brings it back without reading it again.

### Drafting

- **Drafting**: Guesses several tokens ahead and checks them in one step, which makes replies faster.

### Serving and operations

- **Replies keep flowing while a prompt is read**: Shares each step between running replies and new prompts.
- **Where the image encoder lives**: Keeps the vision part on a card or in RAM.

### Kernels

- **Kernel choice by card**: Picks the GPU kernel libraries and where large tables live, for each card type.
<!-- /generated -->

[All features](../BIGCHERRY_FEATURES.md)

## Limits

Eight sessions share the cache, so not all can be at the longest length at once.

# Running one model on several cards without P2P

*Figures are from our own runs; each names its conditions.*

Many PCs cannot let one graphics card read another's memory. Radiance still runs a model across such cards: every
exchange goes through the computer's main memory. This page explains what that costs, what we changed, what we tried
that did not help, and how to set it up.

## Our cards

| Card | Memory | PCIe link |
| --- | ---: | --- |
| Radeon RX 7900 XTX | 24 GB | Gen4 x8 |
| Radeon RX 7900 XTX | 24 GB | Gen4 x8 |
| Radeon AI PRO R9700 | 32 GB | Gen4 x4 |
| Radeon RX 6900 XT | 16 GB | Gen3 x4 through the chipset, about 3.5 GB/s to main memory |

The two XTX share the processor's x16 slot lanes as 2 x8. The R9700 has its own x4 link. The RX 6900 XT is used only as
a helper for experts, never in the split. Your figures will differ with
other links; the order of the effects should not.

## Where the time goes

When a model is split, each card computes a part of every layer. The parts are then added up so that all cards hold the
same sum: an all-reduce. It happens several times a layer. In an early three-card profile of prompt reading, 74 % of the
busy time of the slowest-linked card was exchange, not arithmetic.

Two ways to do it through main memory:

- **One-shot.** Each card writes its whole part to main memory; every card reads the parts of the others. Simple, and
  good for small messages. With three cards each reads two full messages.
- **Two-shot.** The message is cut into shares. Each card adds up one share and publishes it; the others read the
  finished shares. Fewer bytes a link for large messages, but more steps to wait for.

Upstream Radiance has both, and its shares follow link speed at eight cards. Our work is on two and three unequal cards.

## What we changed

All of these give exactly the same numbers as before, bit for bit.

| Change | Idea | Measured |
| --- | --- | --- |
| Shares follow the link | the card on the slow link adds up a small share, or none, so fewer bytes cross that link | time to first token of a 4,096-token prompt −11 % |
| Two-shot for small messages as well | above 32,768 elements the slow card reads about one message instead of two | +5.0 / +3.5 / +6.1 % output at 4 / 6 / 8 clients |
| Pieces, both directions at once | a card sends the next piece while it reads the previous one; a PCIe link carries both directions together | with the next row: time to first token of a 2,048-token prompt −24 % |
| Write once | a finished share is written once and read by all, not once per reader | 32-row exchange on the XTX from 81 to 65 microseconds |
| Two pieces for medium messages (from 49,152 elements) | small enough to overlap, few enough to wait little | 27B, eight clients: 37.0 to 33.1 ms a step; one and two clients unchanged |
| Mixed generations meet in one place | RDNA3 and RDNA4 cards load different kernel libraries; both now use one shared meeting point | makes the mixed split possible |

Conditions: Qwen3.8-27B on the three cards above, November 2026, each against the setting before it, in alternating order.
The first two rows were measured with 4-bit weights, the others with 8-bit. The two-pieces row is from December 2026 and
is compared with one piece.
The gains were measured one after another and do not add up to one figure.

**Is the third card worth it?** For Qwen3.8-27B with the exact exchange, yes: +16 % decode speed at six clients and
+13 % at eight against the two XTX alone (November 2026), besides the extra memory. The three-card setup also read
prompts in overlapping pieces, so not all of it comes from the card.

## What did not help

| Tried | Result |
| --- | --- |
| The processor pushes data into the card, instead of the card reading it | three cards, 10 MiB: 2,889 against 2,887 microseconds. Two cards: 16 to 18 % slower |
| Other kinds of main-memory allocation | no change in the slowdown described below |
| More than four pieces for the 27B | no faster with 8 or 16 |
| One piece instead of four for small messages, 27B | no difference |

The best number of pieces depends on the model. Glimmer reads long prompts fastest with eight, NemoChonk with four
(prompts of 32K and 128K tokens 16 % sooner than with the default).

### Lossless packing

A coded form that packs the exchanged numbers without loss. On Glimmer with eight clients reviewing
code it gave +2.5 % and +6.0 % in two runs. Our Glimmer setup has it on for large
prompt steps. It shortens the steps that read prompts; a single long prompt and plain decoding did not change.

## A trap in the slots

On our board, while the card in the *first* half of the x8/x8 slot reads main memory, the other cards read at half speed:

| Reading card | Alone | While the first card reads |
| --- | ---: | ---: |
| second XTX | 13.4 GB/s | 6.75 GB/s |
| R9700 | 6.74 GB/s | 3.39 GB/s |

Swapping cards showed that it follows the slot, not the card. Writes do not cause it. The first card's reads also halve the other cards' writes. If one of your cards is much slower
than its link, test this before you blame the card.

## Set it up

```yaml
models:
  mymodel:
    tp: 3                 # cards that share the model
    tp-wire: exact        # no rounding in the exchange
    p2p: "off"            # everything through main memory
x-bigcherry:
  tuning:
    tune-pin: "all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1"
```

| Setting | Meaning |
| --- | --- |
| `ts_pieces` | pieces a message is cut into; try 4 and 8 |
| `ts_pieces_min` | size in elements from which `ts_pieces` applies |
| `ts_pieces_low` | pieces for messages below that size |
| `ts_pieces_low_min` | size from which `ts_pieces_low` applies; smaller messages go in one piece |
| `ts_coded_min` | size from which the exchange is sent coded |
| `ts_fuse` | send and read in the same loop |
| `ts_once` | write each finished share once |
| `ts_duplex` | shares chosen for links that carry both directions at once |

The `ts_` settings above act on three cards. With two cards leave `tune-pin` out. `bc-serve` adds the exchange libraries by
itself; if you start `radiance` by hand, name them in the kernel list before the others.

Tips from our runs:

1. Give the card with the slowest link but the most memory a larger part of the cache: holding it needs no exchange.
2. Split the arithmetic unevenly (`tp-ownership`): the exchange waits for the last card to arrive.
3. Measure milliseconds a step, not only tokens a second; tokens a second also move with drafting.
4. Compare answers at temperature 0 with one client before and after a change. They must be identical.

## Helper cards are another way

For mixture-of-experts models a card need not join the split at all. One card runs the model; others compute only
experts and pass results back through main memory. Our Flash-Next setup works this way: see its page.

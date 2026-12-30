# BigCherry Radiance

An inference server for AMD graphics cards, made for PCs with several unlike cards and no P2P between them.

This is a modified build of Radiance 2.14.0, not the original. Radiance supplies the engine, the API and most
of the kernels. BigCherry adds its own kernels, ways to divide a model over mixed cards, a cache that keeps conversations
in main memory, and faster drafting. This branch is BigCherry main at c986db024205, not a release.

## Models

Our best tested setup for each model. Each page has a diagram, settings and limits.

<!-- generated:models -->
| Model | Cards | Decode, t/s | Prefill, t/s | KV cache, tokens | Weights | KV cache type |
| --- | --- | --- | --- | ---: | --- | --- |
| [Qwen3.8-27B](bigcherry/docs/models/qwen3.8-27b.md) | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 802 (8 clients, repetitive text); everyday prompts 566 | 2,594 (1 client, 1K-token prompt) | 931,504 | IQ8R | bf16 keys, int8 values |
| [Qwen3.8-Flash-Next](bigcherry/docs/models/qwen3.8-flash-next.md) | Radeon AI PRO R9700; helpers: 2 x RX 7900 XTX, RX 6900 XT | 391 (8 clients, repetitive text); everyday prompts 388 | 3,236 (1 client, 1K-token prompt) | 947,836 | FP8, IQ4R experts | int8 |
| [Qwen4-35B-A3B](bigcherry/docs/models/qwen4-35b-a3b.md) | 2 x RX 7900 XTX | 1,002 (8 clients, repetitive text); everyday prompts 734 | 6,463 (1 client, 1K-token prompt) | 1,048,688 | IQ8R | int8 |
| [Muse Glimmer 1.5 30B](bigcherry/docs/models/muse-glimmer-1.5-30b.md) | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 710 (8 clients, repetitive text); everyday prompts 486 | 2,613 (1 client, 32K-token prompt) | 2,499,040 | IQ8R | bf16 keys, int8 values |
| [NemoChonk Nano 95B-A7B](bigcherry/docs/models/nemochonk-nano-95b-a7b.md) | 2 x RX 7900 XTX, Radeon AI PRO R9700 | 1,108 (8 clients, repetitive text); everyday prompts 610 | 3,841 (1 client, 34K-token prompt) | 2,674,912 | IQ8R, INT8 head, MXFP4 experts | bf16 keys, int8 values |

Peak figures of the release test of BC Radiance 2140.2.0, 30 December 2026, stock power. Tokens a second; the highest the test measured, with its clients and prompt.
<!-- /generated -->

Figures are taken at stock power; we run the cards on a lower, more efficient power profile day to day.

## What BigCherry adds

| Group | In short |
| --- | --- |
| Splitting across cards | one model over two or three cards, also unequal ones |
| [Without P2P](bigcherry/docs/without-p2p.md) | what the exchange through main memory costs and how we made it faster |
| Experts and helpers | extra cards compute experts for the main card |
| Cache and sessions | longer conversations, and their return from main memory |
| Drafting | several tokens a step, with a depth that adjusts itself |
| Serving and operations | replies keep flowing while prompts are read; clean stop and restart |
| Kernels | kernels chosen for each card |

[All features: what each does and how to turn it on](bigcherry/docs/BIGCHERRY_FEATURES.md)

## Build

You need Linux, the ROCm SDK, CMake, Ninja, a C++20 compiler, Python 3 and the FFmpeg development files. From the root of this
clone:

```sh
bigcherry/build.sh --rocm "$ROCM_PATH" --out ../build
export RADIANCE_HOME="$(realpath ../build/radiance_home)"
```

`--targets` builds for fewer cards and is much faster. We test RDNA4 (gfx1201), RDNA3 (gfx1100) and RDNA2 (gfx1030, as a
helper). [More about the build](bigcherry/README.md).

## Start a model

Copy the settings from a model page to a file, set your paths, check it and start it:

```sh
bc=$RADIANCE_HOME/bin/bc-serve
$bc explain mymodel --native-config mymodel.yaml --model-root /path/to/models
$bc serve mymodel --native-config mymodel.yaml --model-root /path/to/models --run-dir "$PWD/run" --work-root "$PWD/work"
$bc stop --run-dir "$PWD/run"    # when you are done
```

The server listens on this PC only and speaks the OpenAI and Anthropic APIs. `$bc --detect` lists your cards with
their numbers. For everything else, such as other models and converting
checkpoints, see [upstream Radiance's documentation](https://git.stilldeadco.de/radiance/radiance-ro/src/tag/v2.14.0/README.md).

## Changes and licence

This branch is generated at each release from [BigCherry](https://github.com/audiagentic/bigcherry); please send changes there. Radiance is
Apache-2.0, copyright Deadcode and the Radiance contributors; see [LICENSE](LICENSE) and [NOTICE](NOTICE). BigCherry's
additions are Apache-2.0 too. Models keep their own licences.

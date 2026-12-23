# lf0-jax

`lf0-jax` is an open-source research project on looped language models trained from scratch in JAX. Its A2-GALEFORCE transformer reuses one recurrent core across multiple passes. Each pass has a language-model exit, so the same checkpoint can be evaluated at different inference depths.

## A2-GALEFORCE architecture

![A2-GALEFORCE transformer showing the shared recurrent core, fast and laggard attention heads, and gated feed-forward block](docs/lf0_a2_galeforce_arch.svg)

The 52.6M base has **52,637,097 stored parameters**, model width `d=512`, and feed-forward width `d_ff=1536`. Each core block has 8 attention heads. The 6 fast heads attend to the current representation. The 2 laggard heads attend to recurrent traces whose updates depend on attention entropy from the previous pass.

Two prelude blocks feed four core blocks that share their weights across four passes. After each pass, the same two coda blocks and output head produce next-token logits. The deepest exit has an effective depth of `2 + (4 x 4) + 2 = 20` layers.

The architecture diagram labels an earlier `S1+` training objective. The polished base used `S0-Mono` with the `C3-GALEFORCE` curriculum.

## Polished base results

The base processed **4.69B training tokens** from the **2.63B-token deduplicated `v1` corpus**. The evaluation ran on a Modal L4 with a 500-item limit for each zero-shot task. WikiText-103 used a fixed excerpt of the test split. Exit labels `d1` through `d4` count passes through the shared core.

| Benchmark | Metric | Polished base |
|---|---|---|
| WikiText-103 | Bits per byte, lower is better | 1.5016 at d1, 1.4733 at d4 |
| WikiText-103 | Token perplexity | 69.19 at d4 |
| LAMBADA | Final-word exact match | 18.6% at d3, 18.0% at d4 |
| LAMBADA | Final-word perplexity | 278.72 to 211.26 across exits |
| HellaSwag | Accuracy | 34.8% |
| ARC-Easy | Accuracy | 36.4% at d1, 34.0% at d4 |
| SciQ | Accuracy | 33.4% |
| WinoGrande | Accuracy | 47.6% |

The evaluation uses bits per byte (BPB) for WikiText-103 comparisons across tokenizers. Cached reference scores were **1.9988** for Pythia-70M, **1.2470** for GPT-2 124M, and **1.0647** for Qwen3.5-0.8B-Base. The [evaluation job](modal_jobs/lf0_base_eval.py) defines the text sample, task splits, and scoring rules.

## Function-preserving width growth

Two independent growth checks widened the polished base to `1C` and `1A`. Each check measured the mean KL divergence between the parent and widened model's output distributions in FP32 before the first optimizer step. The four-loop equivalent counts each use of the shared core separately.

| Variant | Width | Heads | Stored parameters | Four-loop equivalent | FP32 step-0 KL | Parameters routed to Muon |
|---|---:|---:|---:|---:|---:|---:|
| 1C | 768 | 12 | 99,402,669 | 192.3M | 4.33e-08 | 61.7% |
| 1A | 1024 | 16 | 159,799,729 | 324.6M | 4.37e-08 | 68.2% |

The 1C FP32 `.lfbin` export and reload had a maximum absolute parameter difference of **0.0**. The [growth verification job](modal_jobs/lf0_verify_growth_muon.py) checks the widened models against the parent checkpoint.

The widened models use explicit **Muon + AdamW** routing. Muon applies five Newton-Schulz steps separately to the query, key, and value projections and uses Moonlight RMS scaling. AdamW handles the remaining parameters. Laggard parameters use `0.25x` the base learning rate.

## Repository layout

| Path | Contents |
|---|---|
| [`src/lf0_jax/`](src/lf0_jax/) | JAX model, training signals, width growth, optimizer routing, and `.lfbin` checkpoint I/O |
| [`modal_jobs/`](modal_jobs/) | Modal jobs for base-model evaluation and growth verification |
| [`scripts/`](scripts/) | Streaming `v2` corpus packer, headless multi-GPU trainer, and Colab TPU/GPU pilot notebook |
| [`tests/`](tests/) | Standalone host tests for 8/12/16-head `.lfbin` v1 roundtrips |
| [`docs/`](docs/) | `A2-GALEFORCE` architecture diagram |

## Tests

Run from the repository root:

```sh
PYTHONPATH=src python -m pytest tests
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

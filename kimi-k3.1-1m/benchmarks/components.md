# Isolated component tests

Use the exact [model, draft, software and 16-GPU platform](manifest.json) for the shape definitions and runtime. These tests use synthetic tensors in the pinned ARM64 build with **no model weights loaded**. They measure GPU work and dependencies via CUDA events. They do not measure request latency or tokens per second. Both switches run concurrently. Figures are the median of five trials, taking the slowest rank among all 16 for each trial.

## Causal index selection for an eight-position verification

Each query has 32 FP8 heads of width 128 and selects 2,048 keys from shuffled 64-position pages. The [striped implementation](../experiments/paged_selection.py) assigns every eighth logical page to a rank. The global top-k is contained in the union of the eight local top-k sets, up to ties at the cutoff. Each participant contributes 128 KiB of FP32 score and int32 position pairs. One pass of the final selection resolves the cutoff. Every output is mapped back through the real page table.

Each timed sample uses four sets of 24 graph replays after four warm-ups, divided by four. The first length in the verification is shown, with one additional position for each subsequent query. Re-check the single-rank reference alongside each transport. Times are milliseconds per 24 index selections.

| Transport | First length | Replicated | Striped |
|---|---:|---:|---:|
| Stream-ordered RDMA | 1,045,504 | 27.152 | 6.259 |
| Stream-ordered RDMA | 524,288 | 12.217 | 4.574 |
| Stream-ordered RDMA | 65,536 | 1.385 | 3.461 |
| NCCL | 1,045,504 | 26.560 | 32.580 |
| NCCL | 524,288 | 12.086 | 32.293 |
| NCCL | 65,536 | 1.374 | 30.712 |

Checks included lengths starting at 1, 22, 2,048, 2,049, 8,195 and each timed length. Checks covered validity, causality, uniqueness, counts and sorted selected scores against the full indexer. All tested scores matched. Output order could differ. The portable launcher leaves this experimental selector disabled. Its benefit depends on both context size and transport.

## Grouping attention heads

Each of eight ranks requests six BF16 query heads with a 512-element latent part and 64 rotary elements. The reference sends independent selections plus eight query shards to a layer owner. The [joined kernel adapter](../joined_heads.py) gathers queries only, then processes 48 heads per row against the owner's canonical selection. Use it only for replicated indexing with aligned KV addresses. Cutoff ties and reduction order can change output rounding.

The synthetic bank has 1,048,576 packed FP8 latent rows. Each query has 2,048 sampled indices with missing entries in every fourth row. Both methods ran in the same process on identical inputs. After two warm-ups each sample times four replays of eight sparse layers. The error is the maximum relative L2 norm against unsharded attention across the tested ranks and samples.

| Rows | Separate, ms | Joined, ms | Joined maximum relative error |
|---:|---:|---:|---:|
| 8 | 5.929 | 3.797 | 0.003174 |
| 256 | 158.486 | 72.493 | 0.000621 |
| 1,024 | 622.982 | 278.656 | 0.000605 |

## Portable launcher checks

The base launcher passed CLI argument discovery in the pinned image. A 16-rank test verified installation of the reader and model hooks, synthetic projection slicing, exact reconstruction on each switch and five CUDA graph replays. This covers a subset of the launch path. Full model load and serving speed for the portable recipe remain unmeasured.

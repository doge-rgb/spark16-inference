# Kimi K3.1 Pro DERISKED v2 MXFP4 · 2026-12-26 UTC

## Deployment

- Target checkpoint `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` at `85018f0b8b8724ae033e283a58e4562b7b6e2584` (96 SafeTensors shards, 497,340 tensors, 1,454.07 GiB; 93 backbone layers: 24 Sparse-MLA + 69 KDA linear-attention layers, 92 Latent-MoE layers with 896 routed MXFP4 experts, `top_k=10`, `ActivationType.Situ` with `beta=4.0, linear_beta=25.0`, `1,048,576` context window).
- Speculative draft checkpoint `Inferact/Kimi-K3.1-Pro-DSpark` at `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (5-layer `7168`-dim transformer + Markov head, `gamma=8` greedy lossless target verification).
- Custom SGLang runtime shim layered on `a8ac86595c72cdd2f340a986020bdad69a06b65e`, FlashInfer 0.7.4, `sgl-deep-gemm` 0.2.6, and NCCL 2.31.2. All 16 GPUs run the bit-identical 71-layer OCI image (`RootFS.Layers` SHA-256 `4882dc2b752fce6638da5e7df0705313ce6f50f86822eb53182a359f2c58bd09`; OCI manifest digest `sha256:16bef2335490765c8666db23403d7d588c4425ab1bd6993e6a31e662e57ccc9b` / config blob digest `sha256:81c72045a57882e15b0117138b60c453f090e8c6ee67434732d701d27c84acba`). [Machine-readable results](measurements.json) record the runtime shim SHA-256 for every profile.
- 16 NVIDIA GB10 GPUs (`sm_121a`, 128 GB unified LPDDR5X each) across two 8-port 200 GbE switches connected by **eight** direct 200 GbE cross-island links (`TP=16, EP=8, PP=1`, intra-switch 8-GPU `OwnerCache` allocating `1,049,600` physical FP8 KV tokens at `5,200 B/token`, `max_mamba_cache_size=40`, `mem_fraction_static=0.952`, `max_running_requests=8`, `chunked_prefill_size=2048`, `5.10–6.37 GiB` free unified memory per node after `--disable-multimodal` vision-tower skip and allocator split cap, default reasoning enabled with `reasoning_effort="high"`, `temperature=0`, `seed=42`).
- Upstreamed general SGLang improvements: [`sgl-project/sglang#61622`](https://github.com/sgl-project/sglang/pull/61622) (skip unused vision tower, vision warmup, and VLM cache reservation under `--disable-multimodal`, reclaiming `~1.30 GiB/GPU` on Kimi-K3.1), [`sgl-project/sglang#60993`](https://github.com/sgl-project/sglang/pull/60993) (SM120/SM121 FlashInfer CUTLASS MXFP8×MXFP4 `Situ` MoE + zero-copy output buffer), and [`sgl-project/sglang#60992`](https://github.com/sgl-project/sglang/pull/60992) (Triton Sparse-MLA `<128 KiB` opt-in shared-memory bound for SM121 GB10).

## Context-window scaling

**R6 · 2026-12-26 UTC.** Skipping the unused `MoonViT3d` vision tower under `--disable-multimodal` (`-1.30 GiB/GPU`), capping PyTorch allocator splits (`max_split_size_mb:64,garbage_collection_threshold:0.75`), and routing eager `GroupCoordinator` collectives plus 16-way `MultimemAllGatherer` logits gathers onto 8-lane hierarchical RoCEv2 / 2-hop `PAIR_AG16` `libibverbs` raised minimum free unified memory from `1.58 GiB` to **`5.10–6.37 GiB`** (`0` `NV_ERR_NO_MEMORY` faults), reduced `65K` cold-prefill switch RDMA volume by **`-29.18%`** (`23.30 TB -> 16.50 TB`), and lowered `65K` warm-prefix TTFT from `0.632 s` to **`0.527 s` (`124,246.98 tok/s` effective prefill, `+19.7%`)**.

During the `R6v4` near-1M cold prefill (`1,032,192` target tokens), 5-second telemetry traced the earlier `R5` worker drop to compact-chassis VRM thermal protection (`85.5 °C` on `acpitz`, while GPU die stayed at `70 °C` and unified `MemAvailable` held flat at `4.68 GiB`) after 190 s of unpaced `<128K` `cutlass_fused_moe` chunks (`failed` at `112,640` tokens). `R6v5` adds 2-tier lockstep prefill pacing (`16K..65K` and `>65K`); a full near-1M rerun under `R6v5` is **`not measured`**. **65K remains the longest verified cold and warm pair.**

| Input tokens | Cache state | Cached tokens | TTFT (s) | Effective prefill (tok/s) | Committed decode (tok/s) | Visible decode (tok/s) | End-to-end (s) | Min free mem (GiB) | Peak temp (°C) | Needles verified |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1,032,192 | Cold + Warm (`R6v5` paced) | — | — | — | — | — | — | 5.10 | — | **not measured** |
| 1,032,192 | Cold (`R6v4`, reached `112,640`) | — | — | — | — | — | — | 3.84 | 79.19 | **failed** (VRM `85.5 °C` trip) |
| 65,538 | Warm (`R6v2`, `99.8%`) | 65,408 | **0.527** | **124,246.98** | **30.68** | **48.94** | **18.805** | 4.04 | 75.92 | **Pass (`3/3`)** |
| 65,534 | Cold (`R6v2`) | 0 | **99.164** | **660.87** | 25.94 | 43.86 | 118.558 | 4.14 | 74.75 | **Pass (`3/3`)** |
| 8,194 | Warm (`R6`, `98.4%`) | 8,064 | **0.537** | **15,246.39** | **32.89** | **48.41** | 18.812 | 4.09 | 69.48 | **Pass (`3/3`)** |
| 8,190 | Cold (`R6`) | 0 | **13.554** | **604.26** | **31.28** | **46.82** | **23.753** | 4.04 | 66.00 | **Pass (`3/3`)** |
| 32,770 | Warm (`R4`, `99.6%`) | 32,640 | **0.547** | **59,864.09** | 28.88 | **48.75** | 20.653 | — | 78.04 | **Pass (`3/3`)** |
| 32,766 | Cold (`R4`) | 0 | 50.552 | 648.16 | **32.41** | **57.85** | 66.163 | — | 78.04 | **Pass (`3/3`)** |

### 93-layer `M = 2,048` prefill chunk CUDA-Event breakdown

Measured on Rank 0 (`chunked_prefill_size = 2048`, PyTorch allocated memory flat at `101.460 GiB` across chunks):

| Subsystem across 93 layers | Latency per `2,048`-token chunk (ms) | Share of forward |
|---|---:|---:|
| 92 Latent-MoE layers (`cutlass_fused_moe` MXFP8×MXFP4 `Situ` + front/up projections) | `1,592.02` | `51.9%` |
| 93 `o_proj` + AllReduce + Layer-0 dense MLP + residual norms | `705.52` | `23.0%` |
| 24 Sparse-MLA layers + 1-hop `OwnerCache` + `TP=16` DSA Indexer | `613.62` | `20.0%` |
| 69 KDA linear-attention layers (`b12x.sequence.kda_prefill` subset = `18.95 ms`) | `157.44` | `5.1%` |
| **Total 93-layer chunk forward** | **`3,068.60`** | **`100.0%`** |

## Single-stream matched A/B ablation

All decode rates are committed tokens/s (reasoning + visible tokens; unverified speculative drafts excluded) measured via Server-Sent Events after TTFT across three 3,072-token generation workloads (`long_code_1k`, `deep_math_proof`, `structured_json_spec`) plus four quality gates (`math_reasoning`, `python_codegen`, `chinese_technical_qa`, and 2-turn `multi_turn_tools`). `Visible output` measures user-visible tokens/s after the `<think>` block closes.

| Arm | Profile summary | Direct links | Speculative | Quality gates | Mean committed decode (tok/s) | Peak committed decode (tok/s) | Code / Math visible output (tok/s) | Mean step latency (ms) | Switch RDMA traffic (TB) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| **Arm R6v4 (Winner)** | **`Arm R3-NoSAM` + 2-hop `PAIR_AG16` logits gather + UMA 1M armor + `--disable-multimodal` vision skip + `c2048`** | **8** | **BF16 Greedy DSpark8** | **Pass (`4/4`)** | **28.15** | **32.76** | **43.30 – 46.78** (`37.60` committed) | **126.33** | **6.90** |
| Arm R3-NoSAM | 8-lane `Verbs` + 1-hop `OwnerCache(H=48)` + 16-way sharded proj + SM120 CUTLASS `Situ` + `b12x` KDA | 8 | BF16 Greedy DSpark8 | Pass (`4/4`) | 26.00 | 31.57 | 43.29 – 44.08 | 129.94 | 6.89 |
| Arm R3-SAM | Same kernel stack as Winner + 6-gram circular SAM override | 8 | BF16 Greedy DSpark8 + SAM | Partial (`3/4`) | 24.93 | 29.89 | 38.80 – 41.15 | 130.01 | 7.11 |
| Arm D2-FP8 | 8-lane `Verbs` + Ring `OwnerCache` + FP8 sampling DSpark8 | 8 | FP8 Sampling DSpark8 | Partial (`3/4`) | 24.41 | 30.09 | 37.90 – 40.12 | 134.79 | 8.86 |
| Arm 7-Link | Matched Round-3 stack restricted in software to 7 direct links | 7 | BF16 Greedy DSpark8 | not measured | 22.85 | 27.30 | not measured | 148.58 | 9.92 |
| Arm No-Spec | Full 8-lane Round-3 target stack without speculative decoding | 8 | None | not measured | 12.50 | 12.51 | 12.50 | 79.96 | 3.14 |
| Historical PP15 (2026-12-06) | 15 GPUs · `PP=15` · 3 direct links · Marlin + Triton DSA | 3 | DSpark8 | Pass | 2.68 | 4.60 | 2.68 – 4.60 | — | — |

Key ablation findings:
1. **8th symmetric cross-island 200 GbE link (`Arm 7-Link -> Arm R3-NoSAM`)**: Disabling the 8th direct link forced cross-island collectives onto bridge nodes (`133.25 GB` vs `14.20 GB` symmetric per link — a `9.4x` hotspot), increased switch RDMA volume by **+44.0%** (`6.89 TB -> 9.92 TB`), and slowed each DSpark8 verification step from `129.94 ms` to `148.58 ms` (**+13.8% mean / +15.6% peak decode speedup** with all 8 direct links active).
2. **1-hop Verbs `OwnerCache` + Direct `AG16` + BF16 Greedy DSpark8 (`Arm D2-FP8 -> Arm R3-NoSAM`)**: Replacing 48 per-step 8-rank NCCL Ring `OwnerCache` collectives with 1-hop `OWNER_GATHER` / `OWNER_SCATTER` RDMA WRITEs and switching DSpark8 from FP8 sampling (`20,480 B/step`) to checkpoint-native BF16 greedy drafting (`80 B/step`) reduced switch RDMA traffic by **22.2%** (`8.86 TB -> 6.89 TB`), eliminated FP8 argmax drift across 7-step Markov chains (`4/4` quality gates passed), and raised code/math decode to **33.46–36.25 committed / 43.29–44.08 visible tok/s**.
3. **SAM 6-gram ablation (`Arm R3-SAM` vs `Arm R3-NoSAM`)**: On default long-chain `<think>` reasoning (`2,400–3,500` reasoning tokens per prompt), 6-gram natural-language phrase matches occasionally overrode higher-accuracy neural `DSpark8` drafts (`24.93` vs `26.00 tok/s`). Following matched A/B evidence, `sam_hybrid_draft=False` is selected as the default production winner while keeping `sam_drafter.cpp` available as an opt-in flag.

## Multi-client concurrency (`Arm R3-NoSAM` winner)

Synchronized bursts of independent cold-cache reasoning requests (`1,024` committed output tokens per client, `reasoning_effort="high"`, `99.99988%` ConnectX 200 GbE data-plane share):

| Clients | Wall time (s) | Total committed tokens | Aggregate completion (tok/s) | Median per-stream decode (tok/s) | Median TTFT (ms) | P95 E2E (s) | Min free memory (GiB) | Peak temp (°C) | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 43.794 | 1,024 | 23.38 | 23.59 | 416.36 | 43.793 | 3.78 | 80.07 | Pass (`1/1`) |
| 4 | 89.142 | 4,096 | 45.95 | 14.22 | 1,498.41 | 89.141 | 3.76 | 78.95 | Pass (`4/4`) |
| 8 | 164.200 | 8,192 | **49.89** | 7.86 | 1,543.15 | 164.197 | 3.75 | 78.42 | **Pass (`8/8`)** |

At `C=8`, aggregate committed completion throughput reached **49.89 tokens/s** (**8.14x** higher than historical 15-GPU `PP=15` multi-request throughput at `6.13 tok/s`, and **2.95x** higher than 16-GPU GLM 5.3 NVFP4 `R78` at `16.89 tok/s`, with **39.0x** lower median TTFT: `1.54 s` vs `60.26 s`).

## Measurement boundary

TTFT runs from loopback HTTP request send to the first nonempty SSE delta. Committed decode divides `(completion_tokens - 1)` by `(t_last_delta - t_first_delta)`; visible decode divides `(visible_tokens - 1)` by `(t_last_delta - t_first_visible_delta)`. Effective prefill divides `prompt_tokens` by TTFT; uncached prefill divides `(prompt_tokens - cached_tokens)` by TTFT. Tokenization and HTTP framing are inside E2E and TTFT; external client tool execution is excluded.

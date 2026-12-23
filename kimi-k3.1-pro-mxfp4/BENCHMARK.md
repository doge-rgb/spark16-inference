# Kimi K3.1 Pro DERISKED v2 MXFP4 · 2026-12-24 UTC

## Deployment

- Target checkpoint `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` at `85018f0b8b8724ae033e283a58e4562b7b6e2584` (96 SafeTensors shards, 497,340 tensors, 1,454.07 GiB; 93 backbone layers: 24 Sparse-MLA + 69 KDA linear-attention layers, 92 Latent-MoE layers with 896 routed MXFP4 experts, `top_k=10`, `ActivationType.Situ` with `beta=4.0, linear_beta=25.0`, `1,048,576` context window).
- Speculative draft checkpoint `Inferact/Kimi-K3.1-Pro-DSpark` at `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (5-layer `7168`-dim transformer + Markov head, `gamma=8` greedy lossless target verification).
- Custom SGLang runtime shim layered on `a8ac86595c72cdd2f340a986020bdad69a06b65e`, FlashInfer 0.7.4, `sgl-deep-gemm` 0.2.6, and NCCL 2.31.2. Deployed container image digests are `sha256:16bef2335490765c8666db23403d7d588c4425ab1bd6993e6a31e662e57ccc9b` and `sha256:81c72045a57882e15b0117138b60c453f090e8c6ee67434732d701d27c84acba`. [Machine-readable results](measurements.json) record the runtime shim SHA-256 for every profile.
- 16 NVIDIA GB10 GPUs (`sm_121a`, 128 GB unified LPDDR5X each) across two 8-port 200 GbE switches connected by **eight** direct 200 GbE cross-island links (`TP=16, EP=8, PP=1`, intra-switch 8-GPU `OwnerCache` allocating `1,049,600` physical FP8 KV tokens at `5,200 B/token`, `max_mamba_cache_size=40`, `mem_fraction_static=0.952`, `max_running_requests=8`, `chunked_prefill_size=4096`, default reasoning enabled with `reasoning_effort="high"`, `temperature=0`, `seed=42`).
- Upstreamed general SGLang improvements: [`sgl-project/sglang#60993`](https://github.com/sgl-project/sglang/pull/60993) (SM120/SM121 FlashInfer CUTLASS MXFP8×MXFP4 `Situ` MoE + zero-copy output buffer) and [`sgl-project/sglang#60992`](https://github.com/sgl-project/sglang/pull/60992) (Triton Sparse-MLA `<128 KiB` opt-in shared-memory bound for SM121 GB10).

## Single-stream matched A/B ablation

All decode rates are committed tokens/s (reasoning + visible tokens; unverified speculative drafts excluded) measured via Server-Sent Events after TTFT across three 3,072-token generation workloads (`long_code_1k`, `deep_math_proof`, `structured_json_spec`) plus four quality gates (`math_reasoning`, `python_codegen`, `chinese_technical_qa`, and 2-turn `multi_turn_tools`). `Visible output` measures user-visible tokens/s after the `<think>` block closes.

| Arm | Profile summary | Direct links | Speculative | Quality gates | Mean committed decode (tok/s) | Peak committed decode (tok/s) | Code / Math visible output (tok/s) | Mean step latency (ms) | Switch RDMA traffic (TB) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|
| Arm R3-NoSAM (Winner) | 8-lane `Verbs` + 1-hop `OwnerCache(H=48)` + 16-way sharded proj + SM120 CUTLASS `Situ` + `b12x` KDA | 8 | BF16 Greedy DSpark8 | **Pass (`4/4`)** | **26.00** | **31.57** | **43.29 – 44.08** | **129.94** | **6.89** |
| Arm R3-SAM | Same kernel stack as Winner + 6-gram circular SAM override | 8 | BF16 Greedy DSpark8 + SAM | Partial (`3/4`) | 24.93 | 29.89 | 38.80 – 41.15 | 130.01 | 7.11 |
| Arm D2-FP8 | 8-lane `Verbs` + Ring `OwnerCache` + FP8 sampling DSpark8 | 8 | FP8 Sampling DSpark8 | Partial (`3/4`) | 24.41 | 30.09 | 37.90 – 40.12 | 134.79 | 8.86 |
| Arm 7-Link | Matched Round-3 stack restricted in software to 7 direct links | 7 | BF16 Greedy DSpark8 | not measured | 22.85 | 27.30 | not measured | 148.58 | 9.92 |
| Arm No-Spec | Full 8-lane Round-3 target stack without speculative decoding | 8 | None | not measured | 12.50 | 12.51 | 12.50 | 79.96 | 3.14 |
| Historical PP15 (2026-12-06) | 15 GPUs · `PP=15` · 3 direct links · Marlin + Triton DSA | 3 | DSpark8 | Pass | 2.68 | 4.60 | 2.68 – 4.60 | — | — |

Key ablation findings:
1. **8th symmetric cross-island 200 GbE link (`Arm 7-Link -> Arm R3-NoSAM`)**: Disabling the 8th direct link forced cross-island collectives onto bridge nodes (`133.25 GB` vs `14.20 GB` symmetric per link — a `9.4x` hotspot), increased switch RDMA volume by **+44.0%** (`6.89 TB -> 9.92 TB`), and slowed each DSpark8 verification step from `129.94 ms` to `148.58 ms` (**+13.8% mean / +15.6% peak decode speedup** with all 8 direct links active).
2. **1-hop Verbs `OwnerCache` + Direct `AG16` + BF16 Greedy DSpark8 (`Arm D2-FP8 -> Arm R3-NoSAM`)**: Replacing 48 per-step 8-rank NCCL Ring `OwnerCache` collectives with 1-hop `OWNER_GATHER` / `OWNER_SCATTER` RDMA WRITEs and switching DSpark8 from FP8 sampling (`20,480 B/step`) to checkpoint-native BF16 greedy drafting (`80 B/step`) reduced switch RDMA traffic by **22.2%** (`8.86 TB -> 6.89 TB`), eliminated FP8 argmax drift across 7-step Markov chains (`4/4` quality gates passed), and raised code/math decode to **33.46–36.25 committed / 43.29–44.08 visible tok/s**.
3. **SAM 6-gram ablation (`Arm R3-SAM` vs `Arm R3-NoSAM`)**: On default long-chain `<think>` reasoning (`2,400–3,500` reasoning tokens per prompt), 6-gram natural-language phrase matches occasionally overrode higher-accuracy neural `DSpark8` drafts (`24.93` vs `26.00 tok/s`). Following matched A/B evidence, `sam_hybrid_draft=False` is selected as the default production winner while keeping `sam_drafter.cpp` available as an opt-in flag.

## Context-window scaling (`8K`, `32K`, `65K`, and `1M` boundary)

Each context trial embeds three deterministic multi-digit needles at `12%`, `51%`, and `89%` depths of a synthetic structured archive and verifies exact extraction plus arithmetic sums (`cold`) and differences (`warm`) under `reasoning_effort="high"`, `temperature=0`, `max_tokens=1024`.

| Input tokens | Cache state | Cached tokens | TTFT (s) | Effective prefill (tok/s) | Committed decode (tok/s) | Visible decode (tok/s) | Mean accept len | End-to-end (s) | Peak temp (°C) | Needles verified |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8,190 | Cold | 0 | 19.595 | 417.97 | 29.91 | **56.08** | 3.776 | 32.060 | 72.19 | **Pass (`3/3`)** |
| 8,194 | Warm (`98.4%`) | 8,064 | **0.576** | **14,233.48** | **35.28** | **48.79** | **4.467** | **14.240** | 72.19 | **Pass (`3/3`)** |
| 32,766 | Cold | 0 | 50.552 | 648.16 | 32.41 | **57.85** | 4.123 | 66.163 | 78.04 | **Pass (`3/3`)** |
| 32,770 | Warm (`99.6%`) | 32,640 | **0.547** | **59,864.09** | 28.88 | **48.75** | 3.635 | **20.653** | 78.04 | **Pass (`3/3`)** |
| 65,534 | Cold | 64 | **100.550** | **651.75** | **32.79** | **57.27** | **4.190** | **116.107** | 80.75 | **Pass (`3/3`)** |
| 65,538 | Warm (`99.8%`) | 65,408 | **0.632** | **103,781.14** | **30.51** | **51.77** | **3.926** | **19.768** | 80.75 | **Pass (`3/3`)** |
| 1,032,192 | Cold (pre-cap run) | — | — | — | — | — | — | — | 80.00 | **failed** (see note) |

Compared with earlier 15-GPU `PP=15` (`2.68–4.60 tok/s`) and 16-GPU 7-link `Config C` (`65K` TTFT `150.81 s` and whole-request throughput `2.08 tok/s`):
- Single-stream decode reached **32.41–35.28 committed tok/s** and **48.75–57.85 visible tok/s** (`12.1x–21.6x` over `PP=15`, and **14.1x–27.5x** over `Config C` `65K`).
- Cold `65K` prefill remained flat from `32K` (`648.16 tok/s`) to `65K` (`651.75 tok/s`, cutting cold `65K` TTFT from `150.81 s` to `100.55 s`, while the `8K` cold trial included first-use `b12x.sequence.kda_prefill` CuTe JIT compilation).
- Hybrid Mamba+MLA RadixKV prefix hits (`--mamba-radix-cache-strategy extra_buffer --hybrid-cache-checkpoints-level 2`) compressed `65K` TTFT **159.2x** (`100.55 s -> 0.632 s`, **`103,781.14 tok/s` effective prefill — 238.8x faster than historical `65K` TTFT**).
- **1M unified-memory boundary (`failed` on pre-cap run & patch included)**: Physical KV capacity is verified at **`1,049,600` tokens** (`> 1,048,576`). During the initial `1,032,192`-token cold trial, SGLang's per-rank `torch.cuda.mem_get_info() * 0.5` heuristic (`mqa_logits_utils.py`) assigned one node with `2.04 GiB` `MemAvailable` (including non-evictable Linux page cache) an MQA-logits budget of `1.02 GiB`, skipping row-chunking on `[256, 1,032,192]` FP32 (`1,008 MiB`) and exhausting unified `MemFree` in `NVRM`. [`sglang_sm121_patches.py`](sglang_sm121_patches.py) (`patch_dsa_mqa_logits_budget` + `patch_eager_pynccl_allreduce`) caps the DSA MQA-logits scratch deterministically to `256 MiB` (`64` rows/sub-chunk) across all 16 ranks and keeps eager `all_gather`/`reduce_scatter` on `pynccl_comm` (`+2.48 GiB`/GPU peak headroom). Per repository rules, the interrupted run is recorded as `failed` rather than estimated.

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

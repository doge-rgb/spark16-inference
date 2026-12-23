# DeepSeek V4.1 Flash 1214 UNCENSORED NVFP4 · 2026-12-23 UTC

## Deployment

- Checkpoint `Xylolabs/DeepSeek-V4.1-Flash-1214-Uncensored-NVFP4` at `2908b2e8d08cd7960637447f2b8f2237ccf96592` (48 shards, 188,245 tensors; 40 backbone layers + 3 DSpark MTP layers, 384 routed experts, 104.8 GB MXFP4 Engram tables, 1,048,576 context window).
- Custom SGLang runtime shim layered on `a8ac86595c72cdd2f340a986020bdad69a06b65e`, FlashInfer 0.7.4, `sgl-deep-gemm` 0.2.6, and NCCL 2.31.2. Deployed container image digests are `sha256:16bef2335490765c8666db23403d7d588c4425ab1bd6993e6a31e662e57ccc9b` and `sha256:81c72045a57882e15b0117138b60c453f090e8c6ee67434732d701d27c84acba`. [Machine-readable results](measurements.json) record the exact runtime shim SHA-256 for every profile.
- 16 NVIDIA GB10 GPUs (`sm_121a`, 128 GB unified LPDDR5X each) across two 8-port 200 GbE switches connected by **eight** direct 200 GbE cross-island links (`TP=16, EP=8, PP=1`, FP8 KV cache, `mem_fraction_static=0.82`, `max_running_requests=8`, `1,048,576` configured context length, default reasoning enabled with `reasoning_effort="high"`, `temperature=0`, `seed=42`).

## Single-stream matched A/B ablation

All decode rates are committed tokens/s (reasoning + visible tokens; unverified speculative drafts excluded) measured via Server-Sent Events after TTFT. `Visible output` measures user-visible tokens/s after the reasoning phase completes.

| Arm | Profile summary | Direct links | Speculative | Quality gates | Mean committed decode | Peak committed decode | Mean visible output | 32K cold prefill |
|---|---|---:|---|---|---:|---:|---:|---:|
| Arm 4 (Winner) | `DS16Verbs` + Round-3 SM121 MLA/Indexer + `b12x` + `c8192` | 8 | FP8 DSpark6 + SAM 6-gram | Pass (`4/4`) | **140.59** | **156.20** | 178.74 | **4,270.16** |
| Arm R3 | `DS16Verbs` + Round-3 SM121 MLA/Indexer + `b12x` + `c4096` | 8 | FP8 DSpark6 (sampling) | Pass (`4/4`) | 134.00 | 145.98 | **181.44** | 4,243.78 |
| Arm 5 (7-link ablation) | Same kernel stack as Arm R3, restricted to 7 direct links | 7 | FP8 DSpark6 (sampling) | Partial (`3/4`) | 131.11 | 145.47 | 163.79 | not measured |
| Arm D2 | Pre-Round-3 `DS16Verbs` + `b12x` (padded `H=64`, split `PBS=64`) | 8 | FP8 DSpark6 (sampling) | Pass (`4/4`) | 129.16 | 140.41 | 174.19 | 3,976.54 |
| Arm 1 (No-spec) | `DS16Verbs` + Round-3 SM121 MLA/Indexer + `b12x`, no speculation | 8 | None | Pass (`4/4`) | 51.89 | 51.94 | 51.89 | not measured |
| Arm 0 (Baseline) | Stock NCCL + 7 direct links + `shared_tp1` + `c2048` | 7 | None | Pass (`4/4`) | 14.37 | 14.38 | 14.29 | 1,415.23 |

Pure kernel, collective, and SM121 Sparse-MLA/Indexer optimizations without speculative decoding (`Arm 0 -> Arm 1`) increased single-stream committed decode **3.61x** (`14.37 -> 51.89 tok/s`) while cutting intra-switch RDMA traffic by 51.7%. Adding FP8 DSpark6 + sharded accept + O(1) 6-gram drafting (`Arm 4`) reached **140.59 tok/s mean / 156.20 tok/s peak** (**9.78x–10.87x** over `Arm 0`, and **3.50x–3.89x** over 16-GPU GLM 5.3 NVFP4 `R78` at `40.19 tok/s`). In the matched 7-link vs 8-link ablation (`Arm 5 -> Arm R3/Arm 4`), activating the 8th cross-island direct link with 2-hop `PAIR_AG16` inline vocab gather improved visible throughput by **+10.8%** and committed decode by **+7.2%**.

## Context-window scaling up to 1M (`Arm 4` winner)

Each context trial embeds three deterministic multi-digit needles at early, middle, and tail depths of a synthetic structured log corpus and requires exact extraction plus arithmetic verification under `reasoning_effort="high"`, `temperature=0`. Warm trials reuse the prefix with a distinct arithmetic query at the tail so cached attention states are genuinely exercised.

| Input tokens | Cache state | Cached tokens | TTFT (s) | Effective prefill (tok/s) | Committed decode (tok/s) | Visible decode (tok/s) | End-to-end (s) | Needles verified |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 8,193 | Cold | 0 | 2.049 | 3,998.03 | 159.79 | 180.63 | 3.454 | Pass (`3/3`) |
| 8,193 | Warm | 7,936 | 0.236 | 34,756.63 | 143.38 | 194.19 | 2.191 | Pass (`3/3`) |
| 16,541 | Cold | 0 | 3.950 | 4,188.01 | 139.85 | 161.34 | 5.702 | Pass (`3/3`) |
| 16,541 | Warm | 16,384 | 0.237 | 69,735.70 | 137.68 | 187.61 | 2.063 | Pass (`3/3`) |
| 32,769 | Cold | 0 | 7.674 | 4,270.16 | 152.06 | 170.54 | 9.266 | Pass (`3/3`) |
| 32,769 | Warm | 32,512 | 0.262 | 125,149.82 | 141.09 | 187.36 | 3.483 | Pass (`3/3`) |
| **1,032,193** | **Cold** | **0** | **247.185** | **4,175.79** | **90.46** | **105.55** | **249.974** | **Pass (`3/3`)** |
| **1,032,193** | **Warm** | **1,031,936** | **1.889** | **546,296.99** | **89.76** | **119.89** | **5.001** | **Pass (`3/3`)** |

Unlike earlier 16-GPU GLM 5.3 NVFP4 and Kimi near-1M trials that stopped during prefill due to thermal guards at ~590K positions, `TP=16` query-row sharding + `fast_block_topk` across all 8 sparse indexers kept prefill throughput essentially flat from 8K (`3,998 tok/s`) to **1,032,193 tokens (`4,175.79 tok/s`, peak GPU temperature `83.95 °C`, minimum free unified memory `9.37 GiB`/node)**. With a warm RadixKV prefix (`99.98%` hit), 1M-token TTFT dropped **130.8x** (`247.19 s -> 1.89 s`, **`546,296.99 tok/s` effective prefill — >500x faster than historical 16-GPU GLM long-context prefill**).

## Multi-client concurrency (`Arm 4` winner)

Synchronized bursts of independent cold-cache reasoning requests (`1,024` committed output tokens per client, `reasoning_effort="high"`):

| Clients | Wall time (s) | Total committed tokens | Aggregate completion (tok/s) | Median per-stream decode (tok/s) | Median TTFT (ms) | P95 E2E (s) | Status |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 8.242 | 1,024 | 124.24 | 127.41 | 208.64 | 8.240 | Pass |
| 4 | 16.095 | 4,096 | 254.48 | 66.53 | 480.75 | 16.094 | Pass |
| 8 | 23.846 | 8,192 | **343.54** | 52.13 | 554.57 | 23.843 | Pass |

At `C=8`, aggregate end-to-end throughput reached **343.54 committed tokens/s** (**20.34x** higher than 16-GPU GLM 5.3 NVFP4 `R78` at `16.89 tok/s`, with **108.7x** lower TTFT: `0.555 s` vs `60.26 s`).

## Measurement boundary and limits

TTFT runs from HTTP request send on loopback to the first nonempty SSE delta. Committed decode divides `(completion_tokens - 1)` by `(t_last_delta - t_first_delta)`. Effective prefill divides `prompt_tokens` by TTFT; uncached prefill divides `(prompt_tokens - cached_tokens)` by TTFT. Tokenization and HTTP framing are inside E2E and TTFT; external client tool execution is excluded. In `Arm 5` (`7-link` ablation), one strict schema formatting gate differed while speed prompts completed cleanly; it is recorded as `partial` rather than full pass.

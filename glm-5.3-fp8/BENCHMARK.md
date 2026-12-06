# Benchmark Report — `GLM-5.3-DERISKED-RED-FP8` on 8× NVIDIA GB10 (`SM121`)

- **Test Date**: 2026-12-07
- **Target Model**: `Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8` @ `1f452641878417d5fe261871c68a55e01883f545` (`153` shards, `703.72 GiB` / `755.62 GB` blockwise `[128, 128]` `F8_E4M3` + `BF16`, zero secondary re-quantization)
- **Lossless Speculative Draft**: `incoai/GLM-5.3-DFlash2` @ `425aa615ce320caac34400208b30808c8f14f76c` (`4.92 GB`, 6-layer `sliding_window=2048` parallel block diffusion, `block_size=8, γ=7`, exact target rejection sampling)
- **Container Image**: `lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838` (SGLang `a8ac8659`, CUDA `13.0.3`, `NCCL 2.31.2`, Triton `3.8.0`)
- **Topology & Runtime Profile**: 8× NVIDIA GB10 (`128 GB` LPDDR5X UMA, dual-rail ConnectX-7 200GbE RoCEv2) on Switch A (`MikroTik CRS804-4DDQ`), `TP=8, PP=1`, `--context-length 131072 --max-total-tokens 131200 --mem-fraction-static 0.915 --kv-cache-dtype fp8_e4m3 --cuda-graph-max-bs-decode 4 --chunked-prefill-size 4096 --max-prefill-tokens 8192 --reasoning-parser glm45 --tool-call-parser glm47`
- **Measurement Boundary**: Client-observed OpenAI SSE streaming over LAN against `http://<HEAD_NODE_IP>:8000/v1/{chat/completions,responses}`; **TTFT** = `t_first_token - t_request_sent`, **Pure Decode `tok/s`** = `(completion_tokens - 1) / (t_done - t_first_token)`, **E2E `tok/s`** = `completion_tokens / (t_done - t_request_sent)`.

---

## 1. End-to-End Inference Performance (Newest Production Profile First)

| Profile & Memory Boundary | Workload (Prompt / Output Tokens) | Client TTFT | Single-Stream Decode `tok/s` | Total Throughput `tok/s` | Speculative `accept_len` (Accept Rate) | Status & Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **`TP=8 + 128K + Lossless DFlash2` (`max_total_tokens=131200`, zero swap)** | Python O(1) LRU Cache design & code (`33` / `512`, `T=0, effort=high`) | **`347.2 ms`** | **`39.18 tok/s`** (`38.24` E2E) | **`39.18 tok/s`** | **`5.50`** (`64.3%`) | **`2.24×` over non-speculative baseline**, mathematically bit-lossless distribution |
| **Same (`TP=8 + 128K + Lossless DFlash2`, zero swap)** | Number-theory proof (`42` / `512`, `T=1.0, top_p=0.95` official sampling) | **`809.1 ms`** | **`33.52 tok/s`** (`31.89` E2E) | **`33.52 tok/s`** | **`5.33`** (`61.8%`) | Sustains `>5.3` accepted tokens/step even under stochastic `T=1.0` sampling |
| **Same (`TP=8 + 128K + Lossless DFlash2`, zero swap)** | Rust lock-free SPSC ring buffer (`33` / `512`, `T=0, effort=low`) | **`597.8 ms`** | **`25.26 tok/s`** (engine peak **`35.43`**) | **`25.26 tok/s`** | **`4.65`** (`52.1%`) | Native `<\|system\|>Reasoning Effort: Low` emits concise 1-line thought + full code |
| **Same (`TP=8 + 128K + Lossless DFlash2`, zero swap)** | **4× Concurrent Streams** (`4 × 33 / 256 = 1,024`, `T=0`) | **`697.6–1,146.3 ms`** (avg **`922.0 ms`**) | **`15.25–16.08 tok/s`** / stream | **`63.19 tok/s`** (`57.30` E2E) | **`4.47`** (`49.5%`) | Switch-A RoCEv2 RDMA reaches **`87.09 Gb/s`**, `0.0 Mb/s` cross-island, 0 swap |
| **Same (`TP=8 + 128K + Lossless DFlash2`, zero swap)** | OpenAI `/v1/responses` reasoning (`44` / `168–194`, `effort=low/high`) | **`1,142.6–1,839.1 ms`** | **`25.98–27.86 tok/s`** | **`25.98–27.86 tok/s`** | `~4.8` | Native `low` / `high` / `xhigh` (`Max`) reasoning efforts & `glm47` tool calls verified |
| **Same (`TP=8 + 128K + Lossless DFlash2`, zero swap)** | **`~5K` Long-Context Retrieval + Decode** (warm `4,945` / `15`, `chunk=4096`) | **`28,168.4 ms`** (`175.6 tok/s` prefill) | **`35.97 tok/s`** | **`35.97 tok/s`** | Exact needle match | 100% accurate retrieval across 180 structured records |
| A/B Control ①: `TP=8 + Layer-78 NEXTN MTP-3` (`γ=3`) | Single-stream verify cycle benchmark (`bs=1..4` CUDA Graph) | `~210 ms` | `12.39 cycles/s` (`~31–38 tok/s`) | `~31–38 tok/s` | Capped `≤ 4.0` | Slightly faster cycle time than `DFlash2`, but `γ=3` ceiling (`≤4`) trails `DFlash2` (`5.50`) |
| A/B Control ②: `TP=8` Non-Speculative Baseline (Full Decode CUDA Graph) | Single-stream code generation (`bs=1`) | **`184.1 ms`** | **`17.50 tok/s`** | **`17.50 tok/s`** | `1.00` (non-spec) | Reaches **97.2%** of theoretical memory + 156× RoCEv2 AllReduce roofline (`18.0 tok/s`) |
| A/B Control ③: Uncapped KV (`MEM_FRAC=0.930`, `185,856` KV slots) | Single-stream & 4× concurrent stress | `4,142–10,752 ms` | `9.66–30.66 tok/s` | Degraded | `3.75–5.45` | **`unsafe`**: Leaves only `0.39 GiB` free UMA (`121.2/121.6 GiB`), causing Linux `kswapd` swap stalls under concurrency |

---

## 2. Checkpoint Byte Breakdown & Hardware Roofline Analysis

Exact tensor byte totals parsed across all `153` SafeTensors headers (`GlmMoeDsaForCausalLM`: 3 dense layers `L0..2` + 75 MoE layers `L3..77` with `256` routed experts top-8 + 1 shared expert, MLA `kv_lora_rank=512`, DSA `index_topk=2048`, plus Layer-78 `NextN MTP`):

| Component | Precision | Full Checkpoint | Active Fraction / Token | Total Active Bytes / Token | `TP=8` Active Bytes / GPU |
| --- | --- | --- | --- | --- | --- |
| 75× Routed Experts (`256` experts/layer) | `[128,128]` `F8_E4M3` + `F32` scale | `724.953 GB` (`675.165 GiB`) | `8 / 256` (`3.125%`) | `22.655 GB` | **`2.832 GB`** |
| 78× Sparse MLA + DSA Top-2048 Indexer | `F8_E4M3` + `BF16` | `13.076 GB` (`12.178 GiB`) | `100%` | `13.076 GB` | **`1.635 GB`** |
| Embeddings + `lm_head` + RMSNorms | `BF16` | `3.808 GB` (`3.547 GiB`) | `100%` | `3.808 GB` | **`0.476 GB`** |
| 75× Shared Experts (fused into MoE) | `[128,128]` `F8_E4M3` | `2.832 GB` (`2.637 GiB`) | `100%` | `2.832 GB` | **`0.354 GB`** |
| 3× Dense MLP (`L0..2`) | `[128,128]` `F8_E4M3` | `0.916 GB` (`0.853 GiB`) | `100%` | `0.916 GB` | **`0.115 GB`** |
| Layer 78 Native `NextN MTP` | `[128,128]` `F8_E4M3` + `BF16` | `10.033 GB` (`9.344 GiB`) | `SPEC_MODE=nextn` only | (`+1.53 GB`) | (`+0.191 GB`) |
| **Total Checkpoint / Target Forward** | **`99.42%` FP8 + `0.56%` BF16** | **`755.617 GB` (`703.723 GiB`)** | — | **`43.287 GB` (`40.314 GiB`)** | **`5.411 GB / GPU`** |

- **Non-Speculative Roofline**: On GB10 LPDDR5X (`273 GB/s` theoretical, `245.4 GB/s` measured GEMV), reading `5.411 GB` takes `22.05 ms`, plus `2 × 78 = 156` dual-rail 200G RoCEv2 `AllReduce` operations inside CUDA Graph (`156 × 0.215 ms ≈ 33.54 ms`) = **`55.6 ms/step` (`18.0 tok/s`)**. Measured non-speculative throughput is **`17.50 tok/s`** (**97.2%** efficiency).
- **Why `DFlash2` Breaks the Multi-Node `AllReduce` Bottleneck**: Verifying an 8-token block (`block_size=8`) pays the `33.54 ms` network `AllReduce` cost **once for all 8 positions** instead of 8 times (`268.3 ms`), propelling single-stream throughput to **`39.18 tok/s`** at `accept_len = 5.50`.

---

## 3. Blackwell `NVIDIA_GB10` (`SM121`) Hardware TMA Kernel Autotuning (`gb10_configs/`)

Matched A/B kernel microbenchmarks on GB10 (`SM121`, Triton `3.8.0`) for `E=257, N=256, K=6144, topk=9, block_shape=[128,128]`:

| Batch Tokens `M` | Serving Phase | Default Fallback Latency | Autotuned `USE_TMA=true` Latency | Optimal Tile (`BM×BN×BK, warps, stages, TMA`) | Speedup |
| --- | --- | --- | --- | --- | --- |
| `M = 1` | Non-speculative decode | `214.1 µs` | **`203.1 µs`** | `16×128×128, w=4, s=4, TMA=True` | **`1.054×`** |
| `M = 4` | `MTP-3` verify (`bs=1`) | `475.8 µs` | **`455.2 µs`** | `32×128×128, w=8, s=4, TMA=True` | **`1.045×`** |
| `M = 8` | `DFlash2` verify (`bs=1`) | `751.4 µs` | **`718.6 µs`** | `16×128×128, w=4, s=4, TMA=True` | **`1.046×`** |
| `M = 32` | 4× Concurrent `DFlash2` verify | `1,842.0 µs` | **`1,748.5 µs`** | `16×128×128, w=4, s=4, TMA=True` | **`1.053×`** |
| `M = 512` | Short/medium prompt prefill | `2,498.3 µs` | **`2,366.1 µs`** | `32×128×128, w=4, s=3, TMA=True` | **`1.056×`** |
| `M = 4096` | Chunked long-context prefill | `13,360.4 µs` | **`12,555.0 µs`** | `32×64×128, w=8, s=3, TMA=True` | **`1.064×`** |

---

## 4. Per-Node GPU / Unified Memory Allocation (`TP=8`, `128K` Context)

- Target weights (`L0..77` FP8): `87.28 GB`
- Draft weights (`DFlash2` BF16): `1.44 GB`
- Target FP8 KV pool (`131,200` tokens): `6.59 GB`
- Draft FP8 KV pool (`131,200` tokens): `0.18 GB`
- `target_verify` + `draft_decode` CUDA Graphs (`bs=1..4`): `1.52 GB`
- **Available GPU unified memory after graph capture**: **`7.97 GB`** (steady-state node UMA `119.0–120.7 / 121.6 GiB` across `node01..node08`, zero swap).

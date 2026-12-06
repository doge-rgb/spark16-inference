# Benchmark Report — `Kimi-K3.1-Pro-DERISKED-v2` (`1M` Context + `DSpark` on 15× NVIDIA GB10)

- **Test Date**: `2026-12-06`
- **Target Model**: `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` (`85018f0b8b8724ae033e283a58e4562b7b6e2584`, `96` shards, `1,454.07 GiB`, zero re-quantization)
- **Speculative Draft Model**: `Inferact/Kimi-K3.1-Pro-DSpark` (`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`, `γ = 7`, `8` verification tokens/step, mathematically lossless)
- **Container Image**: `lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838` (SGLang `a8ac8659`, CUDA `13.0.3`, official `NCCL 2.31.2`)
- **Cluster Profile**: `15 × NVIDIA GB10` (`Switch A` `8` nodes + `Switch B` `7` nodes + `3×` 200GbE dual-rail cross-island DAC links), `TP=1, PP=15`, partition `7,7,6,6,6,6,6,6,7,6,6,6,7,6,5`, `--context-length 1048576 --max-total-tokens 1048704 --kv-cache-dtype fp8_e4m3 --enable-linear-replayssm-spec`
- **Measurement Boundary**: Client-observed HTTP SSE stream against `/v1/chat/completions` and `/v1/responses` (`TTFT = t_first_token - t_request_sent`, `decode_tok/s = (completion_tokens - 1) / (t_done - t_first_token)`, `e2e_tok/s = completion_tokens / (t_done - t_request_sent)`), paired with server-side `DSpark` `accept len` logged on `PP14` (`node13`). Ordered newest/optimal configuration first.

---

## 1. End-to-End Inference Performance Summary

| Topology & Context Profile | Workload (Prompt / Output tokens) | Client TTFT | Single-Stream Decode `tok/s` | Aggregate `tok/s` | `DSpark` `accept len` (Rate) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **`PP=15 + 1M Context + Lossless DSpark` (`edge-roce` 200GbE)** | Python LRU cache & algorithm generation (`42` / `224`, `T=0, effort=none`) | **`2,777.8 ms`** (`2.78 s`) | **`4.60 tok/s`** (`4.37` E2E) | **`4.60 tok/s`** | **`5.00`** (`57%`) | **`2.86×` over non-speculative baseline; `2.32×` above `1.98 tok/s` single-GPU roofline** |
| **Same (`PP=15 + 1M Context + Lossless DSpark`)** | `/v1/responses` streaming math reasoning (`165` / `235`, `T=0.6, effort=medium`) | **`5,840.3 ms`** | **`4.48 tok/s`** | **`4.48 tok/s`** | **`5.33`** (`62%`) | `86` reasoning tokens + answer; exact target-distribution rejection sampling |
| **Same (`PP=15 + 1M Context + Lossless DSpark`)** | `/v1/responses` deep reasoning (`165` / `145`, `T=0.6, effort=high`) | **`5,867.8 ms`** | **`4.40 tok/s`** | **`4.40 tok/s`** | **`4.83`** (`55%`) | Native XTML `thinking_effort=high` |
| **Same (`PP=15 + 1M Context + Lossless DSpark`)** | Step-by-step algebra proof (`107` / `224`, `T=0.6, effort=medium`) | **`4,660.7 ms`** (`4.66 s`) | **`4.01 tok/s`** (`3.71` E2E) | **`4.01 tok/s`** | **`4.53`** (`50%`) | Zero health-probe jitter (`SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION=0`) |
| **Same (`PP=15 + 1M Context + Lossless DSpark`)** | `/v1/responses` max reasoning (`164` / `110`, `T=0.6, effort=xhigh`) | **`5,821.9 ms`** | **`3.21 tok/s`** | **`3.21 tok/s`** | **`3.85`** (`41%`) | Native XTML `thinking_effort=max` |
| **Same (`PP=15 + 1M Context + Lossless DSpark`)** | Open-ended protocol spec & stochastic sampling (`41–101` / `224–256`, `T=0 / 1.0`) | **`2,676.6 ms`** (`2.68 s`) | **`2.65 – 2.91 tok/s`** | **`2.65 – 2.91 tok/s`** | **`3.08 – 3.30`** (`30%–33%`) | **`1.8×` speedup** even under `T=1.0, top_p=0.95` |
| **Same (`PP=15 + 1M Context + Lossless DSpark`)** | **2× Concurrent Streams** (FastAPI CRUD + Asyncio TCP, `2 × ~34 / 160`, `T=0`) | **`2,393.3 / 2,581.6 ms`** | **`2.93 / 3.20 tok/s`** | **`6.13 tok/s`** (`5.63` E2E) | **`4.17`** (`45%`) | Engine window peak **`6.47 tok/s`**; `1M` KV pool resident with zero OOM |
| **Same (`PP=15 + 1M Context + Lossless DSpark`, `chunked_prefill=512`)** | **`5K` Long-Context `/v1/responses`** (`5,034` / `87`, `T=0, effort=low`) | **`15,670.0 ms`** (`321 tok/s` prefill) | **`3.00 tok/s`** | **`3.00 tok/s`** | Exact 180-module retrieval | `7`-layer heavy stages hold steady at `121.1–121.2 GiB` with zero swap/OOM |
| Controlled A/B: `TP=2, PP=7` (14 nodes, intra-switch 200GbE TP, non-speculative) | Technical Q&A (`101` / `64`, `bs=1`) | `5,820.0 ms` | `1.04 tok/s` | `1.04 tok/s` | — | Falsified: `186` cross-node `AllReduce` barriers/step (`~400 ms`) outweigh `TP=2` bandwidth |
| Baseline: `PP=15` non-speculative (`edge-roce` 200GbE, `16K` KV) | Technical Q&A (`101` / `64–256`, `bs=1` & `bs=4`) | `4,753.9 ms` | `1.48 – 1.61 tok/s` | `1.61` (`bs=1`) / `6.40` (`bs=4`) | — | Reaches `84%` of `1.98 tok/s` non-speculative single-GPU bandwidth roofline |
| Intermediate A/B: GPU tensors on 200GbE RoCEv2, control `pyobj` on management Gloo | Technical Q&A (`101` / `64`, `bs=1`) | `6,382.5 ms` | `0.21 tok/s` | `0.21 tok/s` | — | Exposed `60` `point_to_point_pyobj` control messages/step over management LAN |
| Initial transport baseline: `mgmt-tcp` (`15`-hop management LAN sockets) | Technical Q&A (`101` / `64`, `bs=1`) | `37,602.6 ms` | `0.16 tok/s` | `0.16 tok/s` | — | Bound by `15`-hop management LAN RTT |

---

## 2. Hardware Memory-Bandwidth Roofline Verification

Inspecting all `96` SafeTensors headers of `Kimi-K3.1-Pro-DERISKED-v2` yields the exact active bytes read per forward pass:
1. **Unquantized `BF16` dense & shared tensors across `93` layers** (`24` MLA + `69` KDA linear attention + `shared_experts` + `routed_expert_{up,down}_proj` + `lm_head`): **`112.5 GB`**.
2. **Active `MXFP4` routed expert gate weights + `E8M0` scales per token (`top-8` experts)**: **`~25.5 GB`**.
3. **Total active weight bytes per forward pass**:
   $$W_{\text{active}} \approx 138.0\text{ GB}$$
4. **Non-speculative `TP=1, PP=15` physical ceiling on GB10 (`273 GB/s` theoretical LPDDR5X peak)**:
   $$T_{\text{min, non-spec}} = \frac{138.0\text{ GB}}{273\text{ GB/s}} = 505.5\text{ ms/tok} \implies \text{Roofline } = 1.98\text{ tok/s}$$
5. **Breaking the single-token roofline losslessly with `DSpark`**:
   - On `node13` (`r14`), `DSparkDraftModel` (`5.14 GiB`, 5 sliding-window layers + parallel block heads) proposes `γ = 7` draft tokens in `~20 ms`.
   - At `bs = 1, verify_tokens = 8`, the target `1T` MoE remains strictly memory-bandwidth-bound: **reading `138.0 GB` once verifies all `8` candidate positions in parallel**.
   - With measured mean acceptance length $\bar{\alpha} = 5.00$ (`4.83–5.33` on code & math), each pipeline pass retires `5` exact target tokens, lifting single-stream throughput to **`4.48–4.60 tok/s` (`2.32×` above the non-speculative hardware ceiling)**.

---

## 3. Native `1M` Context (`1,048,576` Tokens) Per-Rank Memory Footprint

Every stage allocates `1,048,704` `FP8` (`torch.float8_e4m3fn`) KV tokens with zero truncation:

| Rank | `PP.TP` | Node | Stage Layers (`MLA` / `KDA`) | Target `1M` `FP8` KV Pool | Draft `1M` `FP8` KV Pool | Resident Unified Memory | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `r0` | `0.0` | `node01` | `7L` (`1 MLA + 6 KDA + embed`) | `0.77 GB` (`1,048,704`) | — | `113.8 / 121.7 GiB` | `Up` (`:8000` head, 200G NFS RO) |
| `r1` | `1.0` | `node06` | `7L` (`2 MLA + 5 KDA`) | `1.54 GB` (`1,048,704`) | — | `121.4 / 121.7 GiB` | `Up` |
| `r2` | `2.0` | `node08` | `6L` (`2 MLA + 4 KDA`) | `1.54 GB` (`1,048,704`) | — | `108.2 / 121.6 GiB` | `Up` |
| `r3` | `3.0` | `node07` | `6L` (`1 MLA + 5 KDA`) | `0.77 GB` (`1,048,704`) | — | `107.9 / 121.6 GiB` | `Up` |
| `r4` | `4.0` | `node05` | `6L` (`2 MLA + 4 KDA`) | `1.54 GB` (`1,048,704`) | — | `108.2 / 121.6 GiB` | `Up` |
| `r5` | `5.0` | `node03` | `6L` (`1 MLA + 5 KDA`) | `0.77 GB` (`1,048,704`) | — | `108.1 / 121.6 GiB` | `Up` |
| `r6` | `6.0` | `node04` | `6L` (`2 MLA + 4 KDA`) | `1.54 GB` (`1,048,704`) | — | `108.5 / 121.6 GiB` | `Up` |
| `r7` | `7.0` | `node02` | `6L` (`1 MLA + 5 KDA`) | `0.77 GB` (`1,048,704`) | — | `108.4 / 121.6 GiB` | `Up` |
| `r8` | `8.0` | `node14` | `7L` (`2 MLA + 5 KDA`) | `1.54 GB` (`1,048,704`) | — | `121.1 / 121.6 GiB` | `Up` |
| `r9` | `9.0` | `node12` | `6L` (`1 MLA + 5 KDA`) | `0.77 GB` (`1,048,704`) | — | `107.8 / 121.6 GiB` | `Up` |
| `r10` | `10.0` | `node10` | `6L` (`2 MLA + 4 KDA`) | `1.54 GB` (`1,048,704`) | — | `108.2 / 121.6 GiB` | `Up` |
| `r11` | `11.0` | `node09` | `6L` (`1 MLA + 5 KDA`) | `0.77 GB` (`1,048,704`) | — | `107.9 / 121.6 GiB` | `Up` |
| `r12` | `12.0` | `node11` | `7L` (`2 MLA + 5 KDA`) | `1.54 GB` (`1,048,704`) | — | `121.3 / 121.6 GiB` | `Up` |
| `r13` | `13.0` | `node15` | `6L` (`2 MLA + 4 KDA`) | `1.54 GB` (`1,048,704`) | — | `108.8 / 121.7 GiB` | `Up` (zero swap) |
| `r14` | `14.0` | `node13` | `5L` (`2 MLA + 3 KDA + lm_head + DSpark`) | `1.54 GB` (`1,048,704`) | `10.00 GB` (`1,048,704`) | `111.8 / 121.6 GiB` | `Up` (`9.30 GB` free) |

---

## 4. Model-Level 5-Tier `reasoning.effort` & Tool Calling (`/v1/responses`)

| `reasoning.effort` | Native XTML Control Injection | Prompt Tokens | Reasoning Deltas | Reasoning Tokens | Answer Deltas | Decode `tok/s` | Result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `none` | `thinking=False` (disables `<think>`) | `97` | **`0`** | **`0`** | `3` | `2.83 tok/s` | Direct `"5 cents."` (zero thinking overhead) |
| `low` | `thinking_effort=low` | `165` | `12` | `> 0` | `26` | Streaming OK | Derives `2x + 1.00 = 1.10 -> 5 cents` |
| `medium` | `thinking_effort=medium` | `165` | `17` | `86` | `29` | **`4.48 tok/s`** | `"**5 cents**"` with concise derivation |
| `high` | `thinking_effort=high` | `165` | `11` | `50` | `19` | **`4.40 tok/s`** | `"**The ball costs 5 cents.**"` + check |
| `xhigh` | `thinking_effort=max` | `164` | `29` | `98` | `2` | **`3.21 tok/s`** | Deep verification -> `"5 cents"` |
| `low` + Function Call | `thinking_effort=low` + `get_node_temp` | `187` | `9` | `30` | Structured `function_call` | `2.83 tok/s` | Streams `<think>` then emits `get_node_temp({"node": "node13"})` |

---

## 5. Underlying 200GbE RoCEv2 Fabric Benchmarks

| Benchmark | Measured Result |
| --- | --- |
| Switch A (`node01–node08`) `1–8 GiB` NCCL `AllReduce` | **`22.37 GB/s`** average bus bandwidth, bit-exact |
| Switch B (`node09–node15`) `1–8 GiB` NCCL `AllReduce` | **`22.65 – 22.73 GB/s`** average bus bandwidth, bit-exact |
| Cross-island dual-rail DAC `ib_write_bw` (`4 MiB` / `16 B`) | **`108.72–108.80 Gb/s`** single rail, **`184.72 Gb/s`** dual-rail aggregate, **`1.43–1.46 µs`** latency |
| `15`-node GPU pipeline ring (`edge-roce` vs `mgmt-tcp`) | `16 KiB`: **`0.76 ms/lap`** (`50.4 µs/hop`, **`2,825×` faster** than `2,147 ms/lap`); `16 MiB`: **`13.99 ms/lap`** (**`17.99 GB/s`**/hop) |

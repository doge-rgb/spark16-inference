# Inference on NVIDIA GB10

The 2026-12-26 Kimi K3.1 Pro MXFP4, 2026-12-24 GLM-5.4-Uncensored MXFP8, and 2026-12-23 DeepSeek V4.1 Flash 1214 results use two groups of eight GB10 systems (each with a 200 GbE switch) connected by all **eight** direct 200 GbE cross-island links. Earlier 2026-12-20 GLM NVFP4 and 2026-12-19 Kimi runs used seven direct links, and the archived GLM FP8 recipe used eight GPUs on one switch.

| Model | Layout | Setup | Measurements |
|---|---|---|---|
| Kimi K3.1 Pro DERISKED v2 MXFP4 · 2.7T | 16 GPUs · TP16 · EP8 · PP1 · DSpark8 · 1M KV allocated (`8K–65K` verified) | [Architecture & code](kimi-k3.1-pro-mxfp4/README.md) · [Planner](kimi-k3.1-pro-mxfp4/layout_planner.py) · [RoCEv2 collectives](kimi-k3.1-pro-mxfp4/exchange.cu) | [Measurements](kimi-k3.1-pro-mxfp4/BENCHMARK.md) |
| GLM-5.4-Uncensored MXFP8 · 106-slot LoopLM | 16 GPUs · TP16 · EP8 · PP1 · NextN MTP5 · 1M verified (`8K–1.032M` cold + warm) | [Architecture & code](glm-5.4-uncensored-mxfp8/README.md) · [Planner](glm-5.4-uncensored-mxfp8/layout_planner.py) · [RoCEv2 collectives](glm-5.4-uncensored-mxfp8/exchange.cu) | [Measurements](glm-5.4-uncensored-mxfp8/BENCHMARK.md) |
| DeepSeek V4.1 Flash 1214 UNCENSORED NVFP4 | 16 GPUs · TP16 · EP8 · PP1 · DSpark6 + SAM · 1M verified | [Architecture & code](deepseek-v4.1-flash-nvfp4/README.md) · [Planner](deepseek-v4.1-flash-nvfp4/layout_planner.py) · [RoCEv2 collectives](deepseek-v4.1-flash-nvfp4/exchange.cu) | [Measurements](deepseek-v4.1-flash-nvfp4/BENCHMARK.md) |
| GLM 5.3 UNCENSORED NVFP4 · 753B | 16 GPUs · TP16 · EP8 · PP1 · MTP3 · 1M configured | [Expert layout](glm-5.3-nvfp4/README.md) · [Planner](glm-5.3-nvfp4/expert_layout.py) | [Measurements](glm-5.3-nvfp4/BENCHMARK.md) |
| Kimi K3.1 Pro DERISKED v2 (7-link legacy) | 16 GPUs · TP16 · EP2 · PP1 · DSpark · 128K daily / 1M capacity | [Runbook](kimi-k3.1-1m/README.md) · [Wiring diagram](kimi-k3.1-1m/docs/wiring.svg) · [Rank placement](kimi-k3.1-1m/docs/layout.md) | [Single-stream results and GPU activity](kimi-k3.1-1m/BENCHMARK.md) |
| GLM 5.3 DERISKED RED FP8 | 8 GPUs · TP8 · DFlash2 | [Runbook](glm-5.3-fp8/README.md) · [Planner](glm-5.3-fp8/topology.py) | [Benchmarks](glm-5.3-fp8/BENCHMARK.md) |

## Kimi K3.1 Pro DERISKED v2 MXFP4 · 2026-12-26

**Near-1M status · `R6v4` cold failed (compact-chassis VRM `85.5 °C` trip at `112,640` tokens, zero memory leak), `R6v5` 2-tier VRM pacing deployed (`not measured`).** Five-second telemetry during `R6v4` traced the earlier `R5` drop to compact-chassis ACPI VRM thermal protection (`85.5 °C`) after 190 s of unpaced `<128K` `cutlass_fused_moe` chunks while unified `MemAvailable` stayed flat at `4.68 GiB`. Skipping the unused `MoonViT3d` vision tower under `--disable-multimodal` ([`sglang#61622`](https://github.com/sgl-project/sglang/pull/61622), `-1.30 GiB/GPU`) and capping allocator splits raised free unified memory across all 16 nodes to **`5.10–6.37 GiB`** with `1,049,600` physical KV tokens allocated. **65K remains the longest verified cold and warm pair.**

[The Round-6 8-lane `TP16 · EP8` SM121 deployment](kimi-k3.1-pro-mxfp4/BENCHMARK.md) of the 93-layer (24 Sparse-MLA + 69 KDA, 896 routed MXFP4 experts) `Kimi-K3.1-Pro-DERISKED-v2` checkpoint with intra-switch 8-GPU `OwnerCache` (`1,049,600` physical KV tokens at `5,200 B/token`), 1-hop `OWNER_GATHER` / `OWNER_SCATTER`, direct-column `AG16`, and 2-hop `PAIR_AG16` `MultimemAllGatherer` `libibverbs` RC collectives, native SM120/SM121 FlashInfer CUTLASS MXFP8×MXFP4 `ActivationType.Situ` ([`sglang#60993`](https://github.com/sgl-project/sglang/pull/60993)) + SM121 Sparse-MLA ([`sglang#60992`](https://github.com/sgl-project/sglang/pull/60992)), 16-way sharded dense projections, `b12x` KDA prefill, and BF16 greedy `DSpark8` reached **28.15 mean (`+8.27%`) / 32.76–37.60 committed (`37.31` E2E on Python codegen) and 43.30–48.94 visible tokens/s** (`57.27–57.85` peak visible on `R4` `32K`/`65K`, `126.33 ms/step`, `4/4` quality gates and `3/3` needles at `8K`, `32K`, and `65K` verified).

At 65K (`R6v2`), cold prefill took **99.16 s** (`660.87 tok/s`) while cutting switch RDMA traffic by **`-29.18%`** (`23.30 TB -> 16.50 TB`), and the subsequent warm hit took **0.527 s** to first delta (**124,246.98 effective input tokens/s**, `+19.7%` faster than `R4` and **285.9x** faster than historical 16-GPU cold prefill). At 8 concurrent clients, aggregate completion throughput reached **49.89 committed tokens/s** (**8.14x** over historical `PP=15` and **2.95x** over 16-GPU GLM 5.3 NVFP4 `R78`).

```bash
cd kimi-k3.1-pro-mxfp4
python3 -B layout_planner.py --ep 8 --lanes 8
python3 -B -m unittest discover -q
```

## GLM-5.4-Uncensored MXFP8 · 2026-12-24

[The 8-lane `TP16 · EP8` SM121 deployment](glm-5.4-uncensored-mxfp8/BENCHMARK.md) of `OpenUncensored/GLM-5.4-Uncensored` (`GlmLoopForConditionalGeneration`, 78 physical layers + 1 built-in `NextN` MTP layer 78, 2-cycle LoopLM `26..53` -> **106 effective transformer slots**: 78 full Sparse-MLA + 28 dual-bank `loop_swa_window=128` slots, 22 64-head FP8 DSA indexers, 256 routed MXFP8 experts) with intra-switch 8-GPU `Hybrid LoopLM OwnerCache (H=32)` (`1,049,600` physical FP8 KV tokens in `8.68 GiB`/GPU, leaving `47.38–52.92 GiB` unified memory free per node), 1-hop `OWNER_GATHER` / `OWNER_SCATTER` and 2-hop `PAIR_AG16` `libibverbs` RC collectives, SM12x `b12x` dense MXFP8 linear dispatch ([`sglang#61075`](https://github.com/sgl-project/sglang/pull/61075), `6.56x` faster than CUTLASS), SM121 DeepGEMM `MaskedMoE` decode (`M <= 64`), `<128 KiB` packed-FP8 LoopLM Triton sparse decode, `22/22` `TP=16` row-sharded DSA indexers, and lossless `NextN MTP-5` (`6` draft tokens, `4.331` mean accepted) reached **35.35 mean / 37.29 peak committed (`38.68–42.48` on math & tool gates) and 43.39 mean / 47.42 peak (`47.90` warm `8K`) visible tokens/s** under `reasoning_effort="max"` (`4/4` quality gates passed) — **4.49x–4.73x** committed and **5.51x–6.02x** visible speedup over the 7-link NCCL baseline (`7.88 tok/s`).

Full near-1M (`1,032,193` input tokens, `reasoning_effort="max"`) completed single-shot cold prefill cleanly with **`85.66 °C` peak GPU temperature**, **`47.39 GiB` minimum free unified memory**, **`15.84` committed / `21.97` visible tokens/s** decode at `1.034M` sequence length, and all three depth needles + sum verified (overcoming historical 16-GPU GLM 5.3 NVFP4's thermal-protection aborts before 600K tokens despite 35.9% more effective layers). Warm dual-bank RadixKV prefix caching (`99.60%` hit) compressed near-1M TTFT **220.37x** (`2,791.70 s -> 12.668 s`, **`81,479.64 tok/s` effective prefill**, **`19.07` committed / `31.64` visible tokens/s** decode). At 8 concurrent clients, aggregate completion throughput reached **69.12 committed tokens/s** (**4.09x** over 16-GPU GLM 5.3 NVFP4 `R78` at `16.89 tok/s`, with **45.1x** lower median TTFT: `1.34 s` vs `60.26 s`).

```bash
cd glm-5.4-uncensored-mxfp8
python3 -B layout_planner.py --ep 8 --lanes 8
python3 -B -m unittest discover -q
```

## DeepSeek V4.1 Flash 1214 NVFP4 · 2026-12-23

[The 8-lane `TP16 · EP8` SM121 deployment](deepseek-v4.1-flash-nvfp4/BENCHMARK.md) with GPU-resident MXFP4 Engram, `libibverbs` RC collectives (`PAIR_AG16` + fused `c16_pair_wo_a`), native `H=4` / `PBS=256` Sparse-MLA, `TP=16` row-sharded `DenseBlocksBackend`, and FP8 DSpark6 + O(1) circular 6-gram drafting reached **140.59 mean / 156.20 peak committed tokens/s** (`178.74–194.19` visible tokens/s) on single-stream high-reasoning tasks — **9.78x** faster than the 7-link NCCL baseline (`14.37 tok/s`) and **3.50x–3.89x** faster than 16-GPU GLM 5.3 NVFP4 (`40.19 tok/s`).

Full near-1M (`1,032,193` input tokens, high reasoning) completed cold prefill in **247.19 s (`4,175.79 tok/s`)** with **90.46 committed / 105.55 visible tokens/s** decode and all three depth needles verified (`83.95 °C` peak GPU temperature). Warm-prefix 1M TTFT dropped to **1.89 s (`546,296.99 tok/s` effective prefill)**. At 8 concurrent clients, aggregate completion throughput reached **343.54 committed tokens/s** (**20.34x** over GLM 5.3 NVFP4 `R78` at `C=8`).

```bash
cd deepseek-v4.1-flash-nvfp4
python3 -B layout_planner.py --ep 8 --lanes 8
python3 -B -m unittest discover -q
```

## GLM 5.3 NVFP4 · 2026-12-20

[The paired expert layout](glm-5.3-nvfp4/BENCHMARK.md) reached **40.19 committed tokens/s** on one cold 8,192-token input with 256 generated tokens and high reasoning. The EP16 control reached 36.13. The paired layout increased time to first token from 6.99 to 8.11 seconds. The 1M window is configured. Near-capacity prefill stopped on the control, and the paired layout has no full-window measurement.

## Kimi

### 1M session results · 2026-12-19

[Measured deployment](kimi-k3.1-1m/BENCHMARK.md#session-results--2026-12-19) · [Portable session code](kimi-k3.1-1m/README.md#experimental-1m-session)

For one 8,192-position edit with medium reasoning, restoring 7,168 positions reduced time to the first reasoning delta from 18.22 to 2.38 seconds and total latency from 21.84 to 6.00 seconds. The answer matched but reasoning IDs differed. Both near-capacity attempts stopped during prefill. The portable implementation has no measured GPU result.

### D4 · 2026-12-17

On the [D4 partitioned runtime](kimi-k3.1-1m/benchmarks/daily-d4-20261217.json),
one deployment recheck reached **24.35 visible tokens/s**. The earlier
[five matched pairs](kimi-k3.1-1m/benchmarks/tool-rounds-20261217.md)
reached a median **28.26** with six local heads and **27.12** with
gathered verification. Both measurements include one file read and
two model calls from OpenCode CLI 2.5.1 launch to exit, with a warm
prefix and reasoning disabled.

The [portable 128K recipe](kimi-k3.1-1m/docs/daily-runtime.md) has offline
tests only. Its GPU throughput is unmeasured. The 1M profile remains
available for [capacity testing](kimi-k3.1-1m/BENCHMARK.md#near-capacity--2026-12-17).

```bash
cd kimi-k3.1-1m
K3_HEAD_LAYOUT=resident6 ./deploy.sh plan
python3 -B -m unittest discover -q
```

The planner emits all 16 rank assignments with their peer, expert interval and attention-cache layers. The [rank-local launcher](kimi-k3.1-1m/deploy.sh) takes placement information from the caller. Checkpoints, credentials and host inventories stay outside this repository. The benchmark report identifies the measured deployment and the scope of the portable implementation.

## GLM 5.3 FP8 archive

The [GLM setup](glm-5.3-fp8/README.md) continues to use the original eight-rank planner and its own setup files. [Generic fabric guide](docs/fabric-and-switch-setup.md) and the [inventory example](docs/nodes.example.conf) explain how to supply a separate site inventory. Use the [current Kimi layout](kimi-k3.1-1m/docs/layout.md) for the two-switch setup.

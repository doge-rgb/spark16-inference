# `spark16-inference` — Frontier MoE Inference on Dual-Island NVIDIA GB10 (`SM121`) Clusters

Production, zero-recompression SGLang recipes, Blackwell `SM121` kernel configs, RoCEv2 fabric shims, and matched end-to-end benchmark reports for serving **`750B–1,042B` frontier MoE models** on **NVIDIA GB10 (`121.6 GiB` LPDDR5X Unified Memory + ConnectX-7 `200GbE` RoCEv2)** clusters connected via dual **MikroTik `CRS804-4DDQ`** 400G/200G switches.

---

## 1. Repository Index & Headline Results (Ordered Newest First)

| Tested Date | Recipe Directory | Target Checkpoint & Lossless Speculative Draft | Cluster Topology & Context | Client TTFT (Code) | Single-Stream Decode | Concurrent Decode | Native `reasoning.effort` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`2026-12-07`** | **[`glm-5.3-fp8/`](glm-5.3-fp8/)** | `Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8` (`744B` FP8, `703.72 GiB`) + `incoai/GLM-5.3-DFlash2` (`8`-tok block diffusion) | **`8 × GB10` (`TP=8, PP=1`)** on Switch A (`0` cross-island traffic), **`128K` context**, full CUDA Graph + `SM121` TMA Triton MoE | **`347.2 ms`** (`0.35 s`) | **`39.18 tok/s`** (`accept_len = 5.50`, `2.24×` over non-spec `17.50 tok/s`) | **`63.19 tok/s`** (`4×` streams, `87.1 Gb/s` RDMA, `0` swap) | `low` / `high` / `xhigh` (`Reasoning Effort: Low/High/Max`) |
| **`2026-12-06`** | **[`kimi-k3.1-1m/`](kimi-k3.1-1m/)** | `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` (`1,042B` BF16+MXFP4, `1,454.07 GiB`) + `Inferact/Kimi-K3.1-Pro-DSpark` (`γ = 7`) | **`15 × GB10` (`TP=1, PP=15`)** across Switch A (`8`) + Switch B (`7`) + `3×` 200GbE cross-island DACs, **`1M` (`1,048,576`) context** | **`2,777.8 ms`** (`2.78 s`) | **`4.60 tok/s`** (`accept_len = 5.00`, `2.86×` over non-spec, `2.32×` above `1.98 tok/s` roofline) | **`6.13 tok/s`** (`2×` streams, `6.47 tok/s` engine peak, `1M` KV resident) | `none` / `low` / `medium` / `high` / `xhigh` (native XTML) |

### Directory Map
- **[`glm-5.3-fp8/`](glm-5.3-fp8/)** — Single-switch `TP=8` Blackwell `SM121` recipe for `GLM-5.3-DERISKED-RED-FP8` + `GLM-5.3-DFlash2`
  - [`glm-5.3-fp8/README.md`](glm-5.3-fp8/README.md) — Architecture design, UMA memory budget (`7.97 GB` post-CUDA-Graph safety margin), and deployment guide
  - [`glm-5.3-fp8/BENCHMARK.md`](glm-5.3-fp8/BENCHMARK.md) — Full `DFlash2` vs non-speculative `TP=8` benchmarks, `4×` concurrency, `5K` retrieval, and roofline analysis
  - [`glm-5.3-fp8/topology.py`](glm-5.3-fp8/topology.py) & [`glm-5.3-fp8/deploy.sh`](glm-5.3-fp8/deploy.sh) — Planner & orchestrator (`Switch-A` HCA isolation + balanced `200GbE` `nconnect=16` NFS staging)
  - [`glm-5.3-fp8/gb10_configs/`](glm-5.3-fp8/gb10_configs/) — Custom `SM121` (`NVIDIA GB10`) TMA autotuned Triton `3.8.0` `FP8` blockwise (`128×128`) MoE configs (`N=512, K=2048` & `N=2048, K=256`)
- **[`kimi-k3.1-1m/`](kimi-k3.1-1m/)** — Dual-island `15`-node `PP=15` recipe for `Kimi-K3.1-Pro-DERISKED-v2` (`1M` context + `DSpark`)
  - [`kimi-k3.1-1m/README.md`](kimi-k3.1-1m/README.md) — Dual-island Hamiltonian ring design, `1M` hybrid MLA/KDA memory layout, and deployment guide
  - [`kimi-k3.1-1m/BENCHMARK.md`](kimi-k3.1-1m/BENCHMARK.md) — Full `1M` context per-rank memory table, `DSpark` speedups, 5-tier XTML `reasoning.effort` verification, and transport A/B tests
  - [`kimi-k3.1-1m/pp_edge_roce.py`](kimi-k3.1-1m/pp_edge_roce.py) — Zero-patch Python `sitecustomize` shim creating isolated `libnccl.so` DSOs per directed ring hop + `200GbE` TCP control plane + lossless multi-temperature `DSpark` patch
  - [`kimi-k3.1-1m/topology.py`](kimi-k3.1-1m/topology.py) & [`kimi-k3.1-1m/deploy.sh`](kimi-k3.1-1m/deploy.sh) — Byte-accurate minimax stage planner (`7,7,6,6,6,6,6,6,7,6,6,6,7,6,5`) with automatic `link-3-15` hot-spare failover
- **[`docs/`](docs/)** — Shared cluster inventory & MikroTik `CRS804-4DDQ` `200GbE` RoCEv2 switch guide
  - [`docs/nodes.example.conf`](docs/nodes.example.conf) — Generic `node01..node15` inventory template
  - [`docs/fabric-and-switch-setup.md`](docs/fabric-and-switch-setup.md) — `QSFP-DD 400G -> 2×QSFP56 200G` breakout cabling, RouterOS config, and non-overlapping `/24` dual-rail RoCEv2 subnet plan

---

## 2. Physical Hardware & Dual-Island `200GbE` Cabling Topology

Each NVIDIA GB10 node exposes **two physical `200GbE` QSFP56 cages** (`port 0` and `port 1`), where each cage carries **two internal `100GbE` PCIe/RoCEv2 rails** (`enp1s0f{0,1}np{0,1}` -> `rocep1s0f{0,1}` and `enP2p1s0f{0,1}np{0,1}` -> `roceP2p1s0f{0,1}`, `184.72 Gb/s` measured RDMA payload per cage).

Two 4-port `400GbE` **MikroTik `CRS804-4DDQ`** switches (`Switch A` and `Switch B`), each split via passive `QSFP-DD -> 2×QSFP56` DAC breakouts into `8 × 200GbE` host ports, form two switched islands bridged by **three `200GbE` node-to-node direct DAC cables**:

```mermaid
flowchart TB
  subgraph SWA["Switch A — MikroTik CRS804-4DDQ #1 (8 × 200GbE Breakout · 10.20.11.0/24 + 10.20.12.0/24)"]
    direction LR
    A1["node01 (Q4-1)<br/>sw:p0 | dac:p1"]
    A2["node02 (Q4-2)<br/>sw:p0 | dac:p1"]
    A3["node03 (Q3-1)<br/>sw:p1 | dac:p0"]
    A4["node04 (Q3-2)<br/>sw:p1"]
    A5["node05 (Q2-1)<br/>sw:p1"]
    A6["node06 (Q2-2)<br/>sw:p0 · 4TB NVMe"]
    A7["node07 (Q1-1)<br/>sw:p1 · 4TB NVMe"]
    A8["node08 (Q1-2)<br/>sw:p0 · 4TB NVMe"]
  end

  subgraph SWB["Switch B — MikroTik CRS804-4DDQ #2 (7 × 200GbE Breakout · 10.20.21.0/24 + 10.20.22.0/24)"]
    direction LR
    B13["node13 (Q2-1)<br/>sw:p0 | dac:p1"]
    B14["node14 (Q2-2)<br/>sw:p0 | dac:p1"]
    B15["node15 (Q1-1)<br/>sw:p1 | dac:p0"]
    B9["node09 (Q4-2)<br/>sw:p1"]
    B10["node10 (Q4-1)<br/>sw:p0"]
    B11["node11 (Q3-1)<br/>sw:p0"]
    B12["node12 (Q3-2)<br/>sw:p1"]
  end

  A1 <== "link-1-13 (200GbE DAC)<br/>10.20.31.0/24 + 10.20.32.0/24" ==> B13
  A2 <== "link-2-14 (200GbE DAC)<br/>10.20.33.0/24 + 10.20.34.0/24" ==> B14
  A3 <-. "link-3-15 (200GbE Hot Spare)<br/>10.20.35.0/24 + 10.20.36.0/24" .-> B15
```

---

## 3. Parallelism Architecture Comparison: Why Each Model Uses a Different Topology

One physical wiring layout cleanly supports **both** workload classes at near-roofline efficiency without re-cabling:

```mermaid
flowchart LR
  subgraph GLM["Recipe 1: GLM-5.3-DERISKED-RED-FP8 (703.7 GiB -> 87.97 GiB/GPU)"]
    direction TB
    G1["Switch A Only: node01..node08 (TP=8, PP=1)<br/>Switch B (node09..node15) completely free"] --> G2["1-Hop Non-Blocking 200GbE AllReduce (22.37 GB/s)<br/>NCCL strictly pinned to Switch-A HCAs (0 cross-island traffic)"]
    G2 --> G3["Blackwell SM121 TMA Triton FP8 MoE + Full CUDA Graph<br/>+ Lossless DFlash2 (8-tok Block Diffusion, accept_len=5.50)"]
    G3 --> G4["Result: 347 ms TTFT · 39.18 tok/s single · 63.19 tok/s (4x)"]
  end

  subgraph KIMI["Recipe 2: Kimi-K3.1-Pro-DERISKED-v2 (1,454.1 GiB + 1M Context)"]
    direction TB
    K1["All 15 Nodes: Switch A (8) + Switch B (7) (TP=1, PP=15)<br/>Partition 7,7,6,6,6,6,6,6,7,6,6,6,7,6,5 (<= 110.01 GiB/GPU)"] --> K2["pp_edge_roce.py Isolated libnccl.so DSOs per Directed Edge<br/>15-Hop 200GbE RoCEv2 Ring (0.76 ms/lap) + 200GbE TCP Control"]
    K2 --> K3["69 KDA Linear-Attn + 24 MLA Layers -> 1,048,576 FP8 KV<br/>+ Lossless DSpark on node13 (gamma=7, accept_len=5.00)"]
    K3 --> K4["Result: 1M Context Resident · 4.60 tok/s (2.32x non-spec roofline)"]
  end
```

### Key Engineering Rules Verified on NVIDIA GB10 (`121.6 GiB` Unified Memory)
1. **Explicitly Cap `--max-total-tokens` on Unified Memory (`UMA`)**: Because CPU page tables, kernel buffers, NFS read buffers, CUDA Graph workspaces, and GPU tensors share the same physical `121.6 GiB` LPDDR5X pool, leaving `--max-total-tokens` uncapped lets SGLang allocate KV cache up to `mem_fraction_static` (`< 0.5 GiB` OS margin), triggering `kswapd` stalls under multi-stream load. Hard-capping `--max-total-tokens` (`131200` on `GLM-5.3`, `1048704` on `Kimi-K3.1`) preserves **`7.97–9.30 GB` free memory** with **zero swap**.
2. **Pin `NCCL_IB_HCA` Explicitly on Bridge Nodes**: Nodes `node01`, `node02`, `node03` (and `node13`, `node14`, `node15`) have carrier up on **both** their island switch port and their cross-island DAC port. Always pass the exact per-node `NCCL_IB_HCA` list generated by `topology.py` so single-switch `TP=8` collectives never spill onto cross-island cables and dual-island `PP=15` edges bind deterministically.
3. **Never Use System `NCCL 2.28.3` or Mutable Floating Tags**: Both recipes pin `lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838` by immutable OCI digest and dynamically resolve `SGLANG_NCCL_SO_PATH` to pip's bundled `nvidia-nccl-cu13==2.31.2`.

---

## 4. Quickstart

### 1) Prepare Your Cluster Inventory & Switch Subnets
```bash
cp docs/nodes.example.conf docs/nodes.conf
# Edit docs/nodes.conf with your SSH host aliases or management IPs for node01..node15
```
Follow [`docs/fabric-and-switch-setup.md`](docs/fabric-and-switch-setup.md) to configure `2x200G` breakout ports on the two MikroTik `CRS804-4DDQ` switches and non-overlapping `10.20.{11,12,21,22,31..36}.0/24` RoCEv2 subnets.

### 2) Run `GLM-5.3-DERISKED-RED-FP8` (`TP=8` + `DFlash2`, `39.18 tok/s` single / `63.19 tok/s` `4×`)
```bash
cd glm-5.3-fp8
NODES_CONF=../docs/nodes.conf bash deploy.sh plan
NODES_CONF=../docs/nodes.conf bash deploy.sh fabric-check
NODES_CONF=../docs/nodes.conf CLUSTER_API_KEY=<your-token> bash deploy.sh start
NODES_CONF=../docs/nodes.conf bash deploy.sh wait
NODES_CONF=../docs/nodes.conf CLUSTER_API_KEY=<your-token> bash deploy.sh smoke
```

### 3) Switch to `Kimi-K3.1-Pro-DERISKED-v2` (`PP=15` + `1M` Context + `DSpark`, `4.60 tok/s`)
```bash
# Stop GLM-5.3 cleanly first
(cd glm-5.3-fp8 && NODES_CONF=../docs/nodes.conf bash deploy.sh stop)

cd kimi-k3.1-1m
NODES_CONF=../docs/nodes.conf bash deploy.sh plan
NODES_CONF=../docs/nodes.conf bash deploy.sh fabric check
NODES_CONF=../docs/nodes.conf CLUSTER_API_KEY=<your-token> DROP_CACHES=1 bash deploy.sh start
NODES_CONF=../docs/nodes.conf bash deploy.sh wait
NODES_CONF=../docs/nodes.conf CLUSTER_API_KEY=<your-token> bash deploy.sh smoke
```

# `GLM-5.3-DERISKED-RED-FP8` on 8× NVIDIA GB10 (`SM121`) — Single-Switch `TP=8` + `DFlash2`

Use [site-supplied rail ranges](../docs/fabric-and-switch-setup.md) and a private inventory. The planner defaults are documentation examples. Set `MODEL_ROOT` and `CACHE_ROOT` to the prepared absolute paths before launching.

This directory contains the production deployment recipe, topology planner, Blackwell `SM121` hardware TMA autotuned MoE kernel configs, and benchmark report for serving **`Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8`** (pinned revision `1f452641878417d5fe261871c68a55e01883f545`, `703.72 GiB` dynamic blockwise `[128, 128]` FP8) over a single non-blocking 200G RoCEv2 switch (`MikroTik CRS804-4DDQ`).

---

## 1. Architecture & Parallelism Design

```mermaid
flowchart TB
    subgraph SWA["Switch A · MikroTik CRS804-4DDQ (4x 400G -> 8x 200G Breakout · 0 Cross-Island Hops)"]
        direction LR
        N1["node01 (TP0 · API Head :8000)<br/>L0..77 (1/8) + DFlash2<br/>128K FP8 KV · Full CUDA Graph"]
        N2["node02 (TP1)<br/>L0..77 (1/8) + DFlash2"]
        N3["node03 (TP2)<br/>L0..77 (1/8) + DFlash2"]
        N4["node04 (TP3)<br/>L0..77 (1/8) + DFlash2"]
        N5["node05 (TP4)<br/>L0..77 (1/8) + DFlash2"]
        N6["node06 (TP5 · Local NVMe + NFS)<br/>L0..77 (1/8) + DFlash2"]
        N7["node07 (TP6 · Local NVMe + NFS)<br/>L0..77 (1/8) + DFlash2"]
        N8["node08 (TP7 · Local NVMe + NFS)<br/>L0..77 (1/8) + DFlash2"]
    end

    N1 <-->|"Dual-Rail 200G RoCEv2<br/>Rail A0 + Rail A1<br/>AllReduce Bus BW: 22.37 GB/s"| N2 & N3 & N4 & N5 & N6 & N7 & N8
```

### Why Single-Switch `TP=8, PP=1` + `DFlash2`?
1. **Zero Cross-Switch Hops**: `703.72 GiB` FP8 fits cleanly across the 8 GB10 GPUs (`8 × 121.6 GiB` unified memory) cabled to Switch A (`~87.3 GB` target weights + `1.44 GB` `DFlash2` draft weights + `6.77 GB` `128K` FP8 KV cache + `1.52 GB` CUDA graphs = `97.0 GB/node`, leaving `>7.9 GB` free device memory after graph capture).
2. **Strict Switch-Port HCA Isolation**: On bridge nodes (`node01..node03`) that also carry a second 200G DAC to Island B, `topology.py` binds `NCCL_IB_HCA` exclusively to the two Socket-Direct RoCEv2 HCAs facing Switch A (`rocep1s0f{p},roceP2p1s0f{p}`), guaranteeing 100% single-switch non-blocking collectives (`0.0 Mb/s` cross-island leakage, `87.09 Gb/s` measured RDMA throughput).
3. **Blackwell `SM121` Stack**:
   - Native `SM120/SM121` `flashinfer_sparse_mla` (prefill + decode) + `sgl-kernel` hardware Top-2048 DSA indexer;
   - Offline-autotuned `NVIDIA_GB10` `USE_TMA=true` FP8 `[128, 128]` `fused_moe` kernel configs (`gb10_configs/`, up to **`1.064×`** kernel speedup);
   - Full `target_verify` + `draft_decode` CUDA Graphs (`bs=1..4`) with lossless 8-token block diffusion (`incoai/GLM-5.3-DFlash2`, `block_size=8, γ=7`), amortizing all 156 per-step RoCEv2 `AllReduce` operations across up to 8 verified tokens per cycle (**`39.18 tok/s`** single-stream, **`63.19 tok/s`** at 4× concurrency).

---

## 2. Quick Start

### Step 1: Download & Verify Immutable Checkpoints
Download onto your storage/seed nodes (`MODEL_ROOT=/models`):

```bash
# Target checkpoint (153 safetensor shards, 703.72 GiB)
hf download Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8 \
  --revision 1f452641878417d5fe261871c68a55e01883f545 \
  --local-dir /models/GLM-5.3-DERISKED-RED-FP8

# Lossless 8-token block-diffusion draft checkpoint (4.92 GB)
hf download incoai/GLM-5.3-DFlash2 \
  --revision 425aa615ce320caac34400208b30808c8f14f76c \
  --local-dir /models/GLM-5.3-DFlash2
```

*(Nodes without local NVMe space can mount `/models/GLM-5.3-DERISKED-RED-FP8-nfs` read-only over Switch A 200GbE NFS with `-o ro,vers=3,nconnect=16,rsize=1048576` and 64 `nfsd` threads on the NVMe servers.)*

### Step 2: Configure Node Inventory & Verify 200G RoCEv2 Fabric
```bash
cp ../docs/nodes.example.conf ../docs/nodes.conf
# Edit ../docs/nodes.conf with your SSH aliases / management IPs

NODES_CONF=../docs/nodes.conf bash deploy.sh plan
NODES_CONF=../docs/nodes.conf bash deploy.sh fabric-check
```

### Step 3: Launch Cluster & Wait for Readiness
```bash
NODES_CONF=../docs/nodes.conf CLUSTER_API_KEY="$YOUR_API_KEY" bash deploy.sh start
NODES_CONF=../docs/nodes.conf bash deploy.sh wait
NODES_CONF=../docs/nodes.conf bash deploy.sh status
```

To compare against the built-in Layer-78 `NextN MTP-3` head instead of `DFlash2`:
```bash
SPEC_MODE=nextn NODES_CONF=../docs/nodes.conf bash deploy.sh start
```

See [BENCHMARK.md](BENCHMARK.md) for the complete Roofline analysis, Blackwell `SM121` TMA kernel A/B table, and end-to-end latency/throughput measurements.

# Kimi-K3.1-Pro-DERISKED-v2 (`1,042B` Hybrid MoE, Native `1M` Context + Lossless `DSpark`) on 15× NVIDIA GB10

> [!IMPORTANT]
> **Recipe Summary (`2026-12-06` Live Verified)**
> - **Target Model**: `Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2` @ `85018f0b8b8724ae033e283a58e4562b7b6e2584` (`93` layers = `24` MLA + `69` KDA linear attention, `96` shards, `1,454.07 GiB` raw `BF16` + `MXFP4` weights — **zero re-quantization**)
> - **Lossless Speculative Draft**: `Inferact/Kimi-K3.1-Pro-DSpark` @ `50f5a10c9385fb9a225c534dda8f7a1f5ae87110` (`5.14 GiB`, `γ = 7`, exact `8`-token target rejection verification)
> - **Container Image**: `lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838` (CUDA `13.0.3`, official `NCCL 2.31.2`)
> - **Parallelism & Context**: `TP=1, PP=15` across Switch A (`8` nodes) + Switch B (`7` nodes) + `3×` 200GbE cross-island DAC links, **`1,048,576` (`1M`) native context** (`fp8_e4m3` KV cache + `--enable-linear-replayssm-spec`)
> - **Measured Performance**: **`4.60 tok/s`** single-stream decode (`2.86×` faster than non-speculative `PP=15`, **`2.32×` above the `1.98 tok/s` single-GPU non-speculative memory-bandwidth roofline**), **`6.13 tok/s`** 2× concurrent decode (`6.47 tok/s` engine peak), `15.67 s` (`321 tok/s`) `5K` chunked prefill.

---

## 1. Why Dual-Island `PP=15` + `pp_edge_roce.py` + `DSpark`?

### 1.1 Memory Fit for `1,454.07 GiB` + `1M` Context on `121.6 GiB` UMA Nodes
`Kimi-K3.1-Pro-DERISKED-v2` totals `1,454.07 GiB` (`1,561.29 GB`) across `93` transformer layers:
- `14` nodes would average `103.86 GiB/GPU` before KV cache; `15` nodes (`TP=1, PP=15`) with minimax byte-accurate layer partition **`7,7,6,6,6,6,6,6,7,6,6,6,7,6,5`** caps the three `7`-layer interior stages (`node06`, `node14`, `node11`) at **`110.007 GiB`** while keeping the final stage (`r14` on `node13`, `5` layers = **`79.31 GiB`**) light enough to co-host:
  - `DSparkDraftModel` (`5.14 GiB` weights) + `embed_tokens` + `lm_head`,
  - `1,048,704`-token `5`-layer `FP8` draft KV pool (`10.00 GB`), and
  - `1,048,704`-token `2`-MLA target KV pool (`1.54 GB`), leaving **`9.30 GB` free unified memory** with zero swap.
- Because `69` of `93` layers use fixed-state KDA linear attention (`--max-mamba-cache-size 2 --enable-linear-replayssm-spec`), only the `24` MLA layers (`1` or `2` per stage, `0.77 GB` or `1.54 GB` at `1M` `FP8`) allocate token-indexed KV cache!

### 1.2 Why `TP=1, PP=15` Beats `TP=2, PP=7`
Controlled A/B benchmarking on the exact same cluster proved `TP=2, PP=7` (14 nodes, intra-switch 200GbE TP) achieves only **`1.04 tok/s`** non-speculative vs **`1.61 tok/s`** on `PP=15` because `2 × 93 = 186` cross-node `AllReduce` barriers per step add `~400 ms` latency, whereas `PP=15` performs only **`15` point-to-point `14 KB` RoCEv2 transfers (`0.76 ms/lap` total)**.

### 1.3 Overcoming Dual-Island Asymmetric Subnet & NCCL Global-Singleton Limits (`pp_edge_roce.py`)
In a 2-switch topology (`Switch A` `8` nodes + `Switch B` `7` nodes + `3×` direct 200GbE DAC cables without switch-to-switch ISL), a single global `15`-rank NCCL communicator fails IB/RoCE bootstrap because interior Island-A nodes have no L2 route to interior Island-B nodes. Furthermore, `libnccl.so` stores `NCCL_IB_HCA` and `NCCL_IB_DISABLE` in process-global `static pthread_once_t` variables.

[`pp_edge_roce.py`](pp_edge_roce.py) (mounted read-only as `/kimi-shim/sitecustomize.py`) solves three root bottlenecks cleanly without patching container files:
1. **Isolated `libnccl.so` DSO per Directed Ring Edge**: Creates two private hardlink copies of pip's official `NCCL 2.31.2` (`libnccl.so.edge_{prev,next}`) so `dlopen()` assigns each edge communicator its own C static BSS segment — binding `KIMI_PREV_HCAS` (e.g. `Switch A` port) independently from `KIMI_NEXT_HCAS` (e.g. cross-island `link-2-14` DAC port on bridge node `node02`).
2. **200GbE TCP Control Plane (`KIMI_META_BASE_PORT=29620`)**: Replaces `Gloo` management-LAN `point_to_point_pyobj` (`60` Python metadata messages per step that bottlenecked Wi-Fi/LAN to `0.21 tok/s`) with persistent `TCP_NODELAY` sockets bound to the exact per-hop `10.20.*` 200GbE interface (`2,825×` faster ring latency: `0.76 ms/lap` vs `2,147 ms/lap`).
3. **100% Lossless Multi-Temperature `DSpark` Verification**: Fixes `topk_p == topk_q` draft-probability comparison under `temperature > 0` so multi-token speculative rejection sampling remains mathematically exact across `temperature = 0` and `temperature > 0`.

---

## 2. Dual-Island `PP=15` Hamiltonian Ring Topology

```mermaid
flowchart LR
  subgraph SA["Switch A — MikroTik CRS804-4DDQ #1 (10.20.11.0/24 + 10.20.12.0/24)"]
    direction LR
    N01["r0: node01<br/>7L (L00..06 + embed)<br/>200G NFS RO · :8000 API"] --> N06["r1: node06<br/>7L (L07..13)<br/>110.01 GiB"]
    N06 --> N08["r2: node08<br/>6L (L14..19)"]
    N08 --> N07["r3: node07<br/>6L (L20..25)<br/>Island-A Seed"]
    N07 --> N05["r4: node05<br/>6L (L26..31)"]
    N05 --> N03["r5: node03<br/>6L (L32..37)<br/>spare port0"]
    N03 --> N04["r6: node04<br/>6L (L38..43)"]
    N04 --> N02["r7: node02<br/>6L (L44..49)<br/>fwd port1"]
  end

  subgraph SB["Switch B — MikroTik CRS804-4DDQ #2 (10.20.21.0/24 + 10.20.22.0/24)"]
    direction RL
    N14["r8: node14<br/>7L (L50..56)<br/>110.01 GiB · Island-B Seed"] --> N12["r9: node12<br/>6L (L57..62)"]
    N12 --> N10["r10: node10<br/>6L (L63..68)"]
    N10 --> N09["r11: node09<br/>6L (L69..74)"]
    N09 --> N11["r12: node11<br/>7L (L75..81)<br/>110.01 GiB"]
    N11 --> N15["r13: node15<br/>6L (L82..87)<br/>spare port0"]
    N15 --> N13["r14: node13<br/>5L (L88..92 + lm_head)<br/>+ DSpark 5.14 GiB + 1M KV"]
  end

  N02 == "Forward DAC: link-2-14<br/>10.20.33/24 + 10.20.34/24 (184.7 Gb/s)" ==> N14
  N13 == "Return DAC: link-1-13<br/>10.20.31/24 + 10.20.32/24 (184.7 Gb/s)" ==> N01
  N03 -. "Hot Spare DAC: link-3-15<br/>10.20.35/24 + 10.20.36/24 (auto-failover)" .- N15
```

---

## 3. Step-by-Step Deployment Guide

### Step 1 — Configure Node Inventory
Copy [`../docs/nodes.example.conf`](../docs/nodes.example.conf) to `nodes.conf` and map `node01..node15` to your SSH hosts/aliases:
```bash
cp ../docs/nodes.example.conf nodes.conf
python3 topology.py plan --nodes-conf nodes.conf
```

### Step 2 — Apply Non-Overlapping `/24` Dual-Rail RoCEv2 Subnets
See [`../docs/fabric-and-switch-setup.md`](../docs/fabric-and-switch-setup.md) for MikroTik `CRS804-4DDQ` `2x200G` breakout setup, then apply host subnets and verify every hop's RoCEv2 GID (`0000:0000:0000:0000:0000:ffff:0a14:*`):
```bash
NODES_CONF=./nodes.conf bash deploy.sh fabric apply
NODES_CONF=./nodes.conf bash deploy.sh fabric check
```

### Step 3 — Verify `15`-Hop Isolated-DSO 200GbE Ring Latency
```bash
NODES_CONF=./nodes.conf HEAD_ADDR=<node01-mgmt-ip> bash deploy.sh nccl-bench
```
Expected output:
- `16 KiB` : `~0.76 ms/lap` (`50.4 µs/hop`, bit-exact `PASS`)
- `16 MiB` : `~13.99 ms/lap` (`17.99 GB/s` per hop including kernel launch, bit-exact `PASS`)

### Step 4 — Stage Per-Stage Shards (`94–110 GiB/node`) & `DSpark` Draft
Download the pinned checkpoints once onto your Island-A seed (`node07`: `/srv/models/Kimi-K3.1-Pro-DERISKED-v2` and `/srv/models/Kimi-K3.1-Pro-DSpark`), then fan out only the `6–7` required shards per stage over `200GbE` (`node01` mounts read-only `200GbE` NFS with `0 GB` local disk):
```bash
NODES_CONF=./nodes.conf bash deploy.sh stage-weights
```

### Step 5 — Launch `1M`-Context `PP=15 + DSpark` Cluster
```bash
export NODES_CONF=./nodes.conf
export HEAD_ADDR=<node01-mgmt-ip>
export API_KEY=<your-bearer-token>

DROP_CACHES=1 bash deploy.sh start
bash deploy.sh wait
bash deploy.sh smoke
```

### Step 6 — Link-Failover Simulation (Optional)
If either `link-2-14` or `link-1-13` goes offline, pass `DOWN_LINKS=link-2-14` (or `DOWN_LINKS=link-1-13`) to automatically reroute the `15`-node Hamiltonian cycle onto `link-3-15` (`node03 <-> node15`):
```bash
DOWN_LINKS=link-2-14 python3 topology.py plan --nodes-conf nodes.conf
```

---

## 4. Detailed Benchmarks
See [`BENCHMARK.md`](BENCHMARK.md) for complete `1M` KV cache memory tables across all 15 ranks, `DSpark` acceptance rates, 5-tier model-level `reasoning.effort` (`none`/`low`/`medium`/`high`/`xhigh`) verification, roofline analysis, and transport A/B comparisons.

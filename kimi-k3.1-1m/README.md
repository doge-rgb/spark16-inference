# Kimi K3.1 Pro · 16 GB10 systems · 1M context

The target spans all 16 GPUs in one pipeline stage. Expert parallelism splits the routed experts into two groups of eight. An independent group on each switch owns the attention history. The endpoint advertises **1,048,576 total positions** for the rendered chat and its answer.

[Physical layout and memory](docs/layout.md) · [Workloads, timings and GPU activity](BENCHMARK.md) · [Pinned artifacts](benchmarks/manifest.json)

**Last completed single stream** · 32.70 visible tokens/s with 65,792 rendered input tokens and 350 generated tokens. TTFT was 149.74 s. Request-wide SM activity was 40.43% and Tensor Core activity was 7.07% on 28 of 30 valid sample opportunities. The 1,045,504-token input was stopped during prefill. **Near-capacity decode speed is unmeasured.** The three targets remain unmet. See the [results and measurement boundaries](BENCHMARK.md).

## Network wiring

![Sixteen GB10 systems, two switches and seven active direct links. The eighth pair has no cable.](docs/wiring.svg)

[Full-size diagram](docs/wiring.svg) · [Cables, port roles and rank assignments](docs/layout.md)

Each switch serves eight ranks. Two of the seven direct links carry the TP ring between groups. The dashed line marks the open ports on R2 and R9. Breakout positions are illustrative.

## Scope

The portable launcher starts one rank per invocation. The caller supplies placement, the rendezvous and existing model mounts. The measured service also uses a site-specific partitioned loader, custom small-message collectives and seven-pair reductions. Its deployment components stay outside this repository. Benchmark results refer to that service.

Use trusted, immutable snapshots of both checkpoints in the [manifest](benchmarks/manifest.json). The target contains custom model code. The pinned container image must be present by digest on all hosts. It needs ARM64, GB10 and driver support. Provide each rank with read-only access to both full snapshots. Keep weight files and inventories outside the checkout.

| Input | Meaning |
|---|---|
| `RANK_ID` | Integer 0 to 15 following the [layout](docs/layout.md) |
| `RENDEZVOUS` | Same rank-zero host and port for all ranks |
| `TARGET_DIR` and `DRAFT_DIR` | Paths to the two snapshots |
| `K3_SWITCH_HCAS` | Comma-separated devices for the local switch without a leading equals sign |
| `NCCL_IB_HCA` | Rank-specific collective interfaces including any TP crossing |
| `GLOO_SOCKET_IFNAME` | Bootstrap interface reachable by all ranks |
| `K3_HEAD_LAYOUT` | `separate` by default. Use `joined` on every rank for the [grouped attention experiment](benchmarks/components.md) |
| `GID_INDEX` | RoCEv2 GID index for the prepared fabric. Defaults to 3 |
| `LISTEN_ADDRESS` and `SERVE_PORT` | The API defaults to loopback on port 8000 |

## Run

Check placement locally with Python 3.10 or newer. Invoke the launch command on all 16 allocated hosts within one rendezvous window. Inspect container status per rank. Wait for the rank-zero model catalog before timing.

```bash
./deploy.sh plan
python3 -B -m unittest -q test_recipe test_measure test_results
./deploy.sh args
./start.sh
./deploy.sh status
```

Drain active requests, then run `./stop.sh` once per rank. It targets the named, labeled inference container. Keep this unauthenticated listener within a trusted environment.

See [SM121 compatibility](compat.py), [projection sharding](tp_runtime.py) and [cache ownership](owner_cache.py) for the runtime adaptations.

To select the attention layout tested in C, use `K3_HEAD_LAYOUT=joined PREFILL_CHUNK=1024 ./start.sh` consistently on all ranks. The portable default keeps independent selections. The joined option requires replicated index queries and consistent physical page locations on all eight ranks of each switch group. Compare the [component checks](benchmarks/components.md) before changing the layout.

## Time one stream

Provide a private JSON array of text messages outside the checkout. The [client](measure.py) checks the catalog, verifies the expected input size and emits a numeric summary. No message text or generated text is saved. Correct retrieval and output structure need independent validation.

```bash
python3 -B measure.py "$INPUT_FILE" --expect-input 1045504 --max-output 3072
```

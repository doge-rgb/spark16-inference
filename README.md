# Inference on NVIDIA GB10

The 16-GPU GLM NVFP4 and Kimi results use two groups of eight GB10 systems. Each group has a 200 GbE switch. Seven direct links connect the groups. The older GLM FP8 recipe uses eight GPUs on one switch.

| Model | Layout | Setup | Measurements |
|---|---|---|---|
| GLM 5.3 UNCENSORED NVFP4 · 753B | 16 GPUs · TP16 · EP8 · PP1 · MTP3 · 1M configured | [Expert layout](glm-5.3-nvfp4/README.md) · [Planner](glm-5.3-nvfp4/expert_layout.py) | [Measurements](glm-5.3-nvfp4/BENCHMARK.md) |
| Kimi K3.1 Pro DERISKED v2 | 16 GPUs · TP16 · EP2 · PP1 · DSpark · 128K daily / 1M capacity | [Runbook](kimi-k3.1-1m/README.md) · [Wiring diagram](kimi-k3.1-1m/docs/wiring.svg) · [Rank placement](kimi-k3.1-1m/docs/layout.md) | [Single-stream results and GPU activity](kimi-k3.1-1m/BENCHMARK.md) |
| GLM 5.3 DERISKED RED FP8 | 8 GPUs · TP8 · DFlash2 | [Runbook](glm-5.3-fp8/README.md) · [Planner](glm-5.3-fp8/topology.py) | [Benchmarks](glm-5.3-fp8/BENCHMARK.md) |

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

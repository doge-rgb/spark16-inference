# Inference on NVIDIA GB10

This repository contains model-specific inference recipes. The current Kimi deployment spans 16 single-GPU systems and two 200 GbE switch groups. The GLM deployment uses eight systems on one switch. Use the topology and checkpoint instructions in the individual model directory.

| Model | Layout | Setup | Measurements |
|---|---|---|---|
| Kimi K3.1 Pro DERISKED v2 | 16 GPUs · TP16 · EP2 · PP1 · DSpark · 1,048,576 total positions | [Runbook](kimi-k3.1-1m/README.md) · [Wiring diagram](kimi-k3.1-1m/docs/wiring.svg) · [Rank placement](kimi-k3.1-1m/docs/layout.md) | [Single-stream results and GPU activity](kimi-k3.1-1m/BENCHMARK.md) |
| GLM 5.3 DERISKED RED FP8 | 8 GPUs · TP8 · DFlash2 | [Runbook](glm-5.3-fp8/README.md) · [Planner](glm-5.3-fp8/topology.py) | [Benchmarks](glm-5.3-fp8/BENCHMARK.md) |

## Kimi

```bash
cd kimi-k3.1-1m
./deploy.sh plan
python3 -B -m unittest -q test_recipe
```

The planner emits all 16 rank assignments with their peer, expert interval and attention-cache layers. The [rank-local launcher](kimi-k3.1-1m/deploy.sh) takes placement information from the caller. Checkpoints, credentials and host inventories stay outside this repository. The benchmark report identifies the measured deployment and the scope of the portable implementation.

## GLM

The [GLM setup](glm-5.3-fp8/README.md) continues to use the original eight-rank planner and its own setup files. [Generic fabric guide](docs/fabric-and-switch-setup.md) and the [inventory example](docs/nodes.example.conf) explain how to supply a separate site inventory. Use the [current Kimi layout](kimi-k3.1-1m/docs/layout.md) for the two-switch setup.

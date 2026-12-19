# Kimi K3.1 Pro · 16 GB10 systems · 128K and 1M

[128K setup](docs/daily-runtime.md) · [OpenCode client](docs/daily-runtime.md#opencode-client) · [Wiring](docs/layout.md) · [Benchmarks](BENCHMARK.md) · [Experiment ledger](benchmarks/experiments.md)

## Experimental 1M session

The [December 19 measurements](BENCHMARK.md#session-results--2026-12-19) cover a separate partitioned deployment. The new portable path is experimental. It has no end-to-end validation or speed claim. The original default stays unchanged.

Use the [rank inputs and pinned snapshots](#scope). Select the same layout on all 16 ranks. Drain an existing service before switching. This option uses joined attention, one active request, 1,048,576 positions, eight recurrent slots, 1,024-position chunks and the native hybrid cache.

```bash
K3_HEAD_LAYOUT=session ./deploy.sh plan
K3_HEAD_LAYOUT=session ./deploy.sh args
K3_HEAD_LAYOUT=session ./start.sh
python3 -B daily_client.py --session "$PROVIDER" "$MODEL"
```

The client needs OpenCode 2.5.1 and an existing provider pointing to this model. It selects medium reasoning, a 16,384-token output cap and a fresh session scope. [The scheduler adapter](session_runtime.py) restricts reuse to verified native KV and recurrent checkpoints after draft injection. [Edit history](experiments/edit_history.py) keeps up to four input boundary digests. [Grammar exchange](experiments/grammar_exchange.py) uses the TP device group. Its transport differs from the measured deployment. Keep separate deployment controls for cooling and fabric routing.

[Replay](session_replay.py) accepts a local JSON array of three objects with full text `messages`, an `expected` visible answer and integer `budget`. Use an aligned primer, a longer append and an equally long replacement with a different answer. Run `python3 -B session_replay.py "$CASES" --base "$API_BASE"` against a trusted service. The output omits transcripts. Drain and stop each rank with `./stop.sh` before restoring the former layout.

## 128K daily inference

A [functional check with reasoning enabled](benchmarks/experiments.md)
passed a file lookup but failed conversational relevance in Build mode.
The speed tests below used reasoning off.

The [D4 coding recheck](benchmarks/daily-d4-20261217.json) passed retrieval,
a single file read and independent code tests. Its warm follow-up produced
419 visible tokens in 17.209 seconds, **24.35 tokens/s**. The earlier
[five matched pairs](benchmarks/tool-rounds-20261217.md) measured **28.26**
with six local heads versus **27.12** with 48 gathered verification heads.
All five pairs favored local verification. None reached 30.

These figures cover the full OpenCode CLI 2.5.1 follow-up process with
reasoning off. The [daily client](daily_client.py) enables medium reasoning
by default. Speed with reasoning on is unmeasured for this workload.
The portable `resident6` option keeps the 24 latent histories on each GPU
and runs six local heads. Its GPU results are unmeasured. See the
[execution differences](docs/daily-runtime.md#execution-boundary).

## 1M capacity

The default portable layout divides attention history across two groups
of eight GPUs. The limit of 1,048,576 positions includes the answer.

**Near-capacity stream, Dec 17** · Profile C reached SSE DONE on 1,045,504 rendered input tokens. First visible text took 2,481.64 s. The 1,719 visible tokens measured **25.35 tokens/s** after first text and **0.674 tokens/s** over the whole request. Retrieval passed. Code structure failed and unit tests could not run, so this is a **partial** result. Decode-only SM activity reached 51.32% and Tensor Core activity reached 4.53%. [Measurement details](BENCHMARK.md) · [Acceptance criteria](GOAL.md) · [Experiment ledger](benchmarks/experiments.md)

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
| `K3_HEAD_LAYOUT` | `separate` by default. Choose `session` for single-request 1M, `resident6` for [128K](docs/daily-runtime.md) or `joined` for the [1M grouped attention experiment](benchmarks/components.md). Use the same value on all ranks |
| `GID_INDEX` | RoCEv2 GID index for the prepared fabric. Defaults to 3 |
| `LISTEN_ADDRESS` and `SERVE_PORT` | The API defaults to loopback on port 8000 |

## Run the default 1M layout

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

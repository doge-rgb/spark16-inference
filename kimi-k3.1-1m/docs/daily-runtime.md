# Experimental 128K single-request inference

`K3_HEAD_LAYOUT=resident6` selects six local attention heads for both
prompt processing and target verification. The default remains the 1M
layer-owned layout. This opt-in implementation has passed CPU-only tests.
Distributed startup, GPU correctness, output quality, memory headroom and
throughput are **unmeasured** for this launcher.

## Run and roll back

Use the [same immutable model snapshots, image and per-rank inputs](../README.md#scope)
as the 1M launcher. Check the [model and image pins](../benchmarks/manifest.json).
Its historical serving settings describe a separate deployment. Set the
same layout on all 16 ranks. A process cannot switch layouts between requests.

```bash
python3 -B -m unittest -q test_daily_runtime test_recipe test_resident_prefill test_dense_verify test_ordered_index
K3_HEAD_LAYOUT=resident6 ./deploy.sh plan
K3_HEAD_LAYOUT=resident6 ./deploy.sh args
```

Check that every planned rank holds layers 0 through 23 and the arguments
match the table below. Drain and stop any previous instance before starting
the new one. Run these commands on each allocated rank within the same
rendezvous window.

```bash
K3_HEAD_LAYOUT=resident6 PREFILL_CHUNK=1024 ./start.sh
./deploy.sh status
```

Check each rank for `Resident6 layers=24 capacity=131200` and successful
graph capture. Wait for the model catalog to report 131,072 positions.
Use a small, independently verifiable input first. The
[streaming client](../measure.py) checks the catalog, input and output
budget, cache count and stream termination. It leaves quality unmeasured.

```bash
python3 -B measure.py "$INPUT_FILE" --limit 131072 --max-output 768 --cache cold
```

After exercising a prompt longer than one chunk and an eight-position
verification block, look for `Resident6 shape=rows_gt8 layers=24` and
`Resident6 shape=rows8_top2048 layers=24` on every rank. Each marker counts
the first dispatch of that shape on all layers since startup. Capture and
warmup can produce the markers. They cannot establish replay counts or
the results of a particular request.

To roll back, drain requests and run `./stop.sh` on each rank. After all
ranks exit, use `K3_HEAD_LAYOUT=separate ./start.sh` on all ranks to restore
the default. Both layouts use the same rank container names and labels.
Model mounts remain read-only.

## Execution boundary

| Setting | resident6 | Default |
|---|---:|---:|
| Total context including answer | 131,072 | 1,048,576 |
| Pool positions | 131,200 | 1,048,704 |
| Simultaneous requests | 1 | 2 |
| Recurrent state slots | 8 | 2 |
| Prefill chunk | 1,024 fixed | 1,024 configurable |
| Persistent latent layers per GPU | 24 | 3 |
| Cross-request prefix reuse | Disabled | Disabled |

The [runtime adapter](../daily_runtime.py) leaves the native pool allocation
and byte accounting in place. It checks each GPU for 24 non-overlapping
histories, each with 656 bytes per latent row. The [ordered selector](../experiments/ordered_index.py)
resolves cutoff ties by logical position before translating pages.
[Prefill](../experiments/resident_prefill.py) and [eight-row verification](../experiments/dense_verify.py)
use the split count for a 48-head reference while computing only six
heads per rank. Automatic six-head partitioning changed BF16 values in
[verification](../benchmarks/gb10-components-20261217.md#verification-attention)
and [short prompt tails](../benchmarks/resident-prefill-20261217.md).
The original MXFP4 Marlin expert path, BF16 queries, scaled FP8 KV and
DSpark block of seven proposals plus one position remain in use.

The [D4 file-read and coding measurements](../benchmarks/tool-rounds-20261217.md)
used a separate partitioned runtime. Its warm sessions restored prompt
state. This portable profile recomputes the input for each request. It
uses the existing portable loader, collectives and native expert ordering.
It omits experimental routing overrides, snapshot restoration and
per-request graph selection. The D4 measurements cannot establish a
rate or token identity for this implementation.

Before comparing speeds, check output and stop identity against a reference,
including short tails and inputs longer than 2,048 positions. Check per-layer
logical index order and latent replica agreement across the eight ranks in
each switch group independently. The offline tests simulate kernel dispatch
and buffer metadata. They do not validate the contents of device memory.

## OpenCode client

Install OpenCode CLI **2.5.1** and configure a compatible provider outside
this checkout. Check its actual catalog for the model ID and 131,072
positions. Supply the provider and model aliases through the shell.
The [launcher](../daily_client.py) uses the existing provider and tool
permissions in a standalone process. It sets a 16,384-token output limit,
temperature zero, seed 31 and medium reasoning. The first command previews
the settings without reading a provider or starting a client.

```bash
python3 -B daily_client.py --dry-run "$PROVIDER" "$MODEL"
python3 -B daily_client.py "$PROVIDER" "$MODEL"
```

For a server implementing **both** per-request graph selection and
isolated prefix restoration, use the following commands. The portable
`resident6` server above lacks these extensions. On a compatible server
`--d4` selects local heads for prefill and verification and generates a
fresh cache scope for each client launch. Continue within one process
to reuse an append-only prefix. Separate launches use separate scopes.

```bash
python3 -B daily_client.py --d4 "$PROVIDER" "$MODEL"
python3 -B daily_client.py --d4 --benchmark "$PROVIDER" "$MODEL"
```

Only the explicit benchmark option switches reasoning off, matching
the [controlled tool turns](../benchmarks/tool-rounds-20261217.md).
The client alone does not reproduce the timing harness or server build.
Keep private tasks, transcripts and provider configuration outside the
repository. OpenCode's own history and project policies still apply.

# Single-stream measurements

Measurements describe the 16-GPU deployment in the [manifest](benchmarks/manifest.json). The portable launcher uses a different loader and collective implementation. It has no independent end-to-end speed claim.

[Isolated attention and indexer timings](benchmarks/components.md) describe synthetic tests separately.

## Reproduction boundary

- **Checkpoint** · Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2 at `85018f0b8b8724ae033e283a58e4562b7b6e2584`. The Inferact/Kimi-K3.1-Pro-DSpark draft is at `50f5a10c9385fb9a225c534dda8f7a1f5ae87110`.
- **Runtime** · `lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838` with SGLang `a8ac86595c72cdd2f340a986020bdad69a06b65e`.
- **Execution** · 16 GB10 GPUs, TP16, EP2, PP1, layer-owned FP8 sparse attention, Marlin MXFP4 experts, seven draft positions in an eight-position block, greedy target verification and single-request CUDA graphs. Only one request at a time used the shared token pool.
- **Timing** · Temperature zero, reasoning disabled, prefix reuse disabled. Input construction and token-count calibration precede timing. TTFT covers a LAN streaming chat request through its first nonempty visible text. Decode is the output count less one divided by the time from first content to SSE DONE. End-to-end speed includes TTFT. The pinned K3 API subtracts three generation-stub positions in prompt usage. Rendered counts were cross-checked against the server.
- **GPU counters** · SM activity and Tensor Core pipeline activity measure active-cycle fractions. The latter does not measure peak FLOP utilization. Give all 16 GPUs equal weight on a five-second UTC grid starting at least 11 seconds into each phase to exclude spillover from a rolling window. Samples must be at most six seconds old with at least 90% coverage on every card. Gaps are excluded and disclosed. No complete grid point means the metric was unmeasured. A pass requires more than 30 visible tokens/s, over 45% mean SM activity and over 15% mean Tensor Core activity on the same workload.

## Near-capacity runs

**No completed run to date meets all three targets.** Each [archive workload](benchmarks/near-capacity.json) combined label retrieval with code generation, 52,260 generated records, 1,045,504 rendered input tokens and a 3,072-token generation budget. Together they occupy the entire configured context of 1,048,576 positions.

| Profile | Last scheduled positions | Valid prefill samples | SM | Tensor Core | TTFT and decode |
|---|---:|---:|---:|---:|---|
| C | 466,944 | 208/213 | 38.13% | 6.83% | Unmeasured, stopped early |
| B | 577,536 | 318/332 | 33.41% | 5.83% | Unmeasured, worker interruption |

Both measurements are partial. The last observed scheduler count may include in-flight work. The GPU means include only the observed prefill prefix. No valid point exceeded both activity thresholds. There is no long-context retrieval or code-quality result. The 65,792-position results below cannot be extrapolated to the near-capacity workload.

## Paired 65,792-position check

The [redacted observations](benchmarks/ranges.json) use the same synthetic archive of 3,280 records, a label near the 31% position, and an interval-merge task with a 768-token answer budget. All runs recovered the label, passed syntax and structural checks, and had zero cached input tokens. Generated code was never executed. One run per profile cannot establish a speed distribution.

| Profile | Chunk | Output | TTFT s | Visible tokens/s | End-to-end tokens/s | SM | Tensor | Request samples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C | 1,024 | 350 | 149.735 | 32.698 | 2.182 | 40.43% | 7.07% | 28/30, partial |
| B | 1,024 | 350 | 183.482 | 33.991 | 1.8065 | 32.56% | 5.28% | 37/37 |
| A | 256 | 342 | 246.883 | 30.143 | 1.3246 | 41.12% | 4.85% | 49/49 |

Profile C groups 48 attention heads per switch. Against B it shortened TTFT by 33.75 seconds (18.4%). The inputs and generated text matched byte for byte. C needed 81 verification rounds compared with 77 in B, reducing visible output speed by 3.8%. The paired [microbenchmark](benchmarks/components.md) isolates the grouped attention operation.

B compared with A enables the runtime’s 16-way prefill index split by increasing the chunk size. TTFT fell by 63.40 seconds, about 25.7%. A host-memory staging change for large draft tensors applies during startup outside the timed requests.

GPU means cover the whole request. Two points in C failed the all-card sampling requirements. None of the three decode intervals contained a complete isolated sample after the guard interval. The measured activity ratios remain below the targets.

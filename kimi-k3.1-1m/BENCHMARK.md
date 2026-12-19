# Single-stream measurements

Measurements describe the 16-GPU deployment in the [manifest](benchmarks/manifest.json). The portable launcher uses a different loader and collective implementation. It has no independent end-to-end speed claim.

[Isolated attention and indexer timings](benchmarks/components.md) describe synthetic tests separately.

## Session results · 2026-12-19

[Build hashes, exact checkpoint and image pins, client timings and interruptions](benchmarks/session-20261219.json) · [31 completed streams including quality failures](benchmarks/streams-20261219.csv)

C2S used 16 GB10 GPUs, TP16, EP2, PP1, DSpark 7+1, FP8 KV, MXFP4 experts, one request and a 1,048,576-position window. These observations belong to the partitioned deployment. The portable code has no measured GPU result.

| Real CLI, medium reasoning | Read calls | Model calls | Launch to exit | Answer |
|---|---:|---:|---:|---|
| OpenCode 2.5.1, corrected 1M client | 1 | 2 | 20.511 s | Pass |
| Claude Code 2.1.345, including startup check | 3 | 4 | 26.085 s | Pass |

Both used fresh tasks. Claude produced its first reasoning event at 8.059 s. Earlier OpenCode runs inherited a 128K client limit. The separate historical coding replay with reasoning off returned 419 visible tokens in 16.676596 s, or 25.125 visible tokens/s including one read and two model calls. It excludes the initial acknowledgement.

### Interrupted cold inputs

The latest 1,045,504-position primer had a 1,024-position answer budget. The operator ended the run at 421,888 scheduled positions. An earlier attempt lost connectivity at 538,624. Neither produced a first token. The JSON records partial scheduling intervals, aggregate RDMA counters and residual management TCP traffic. Scheduled positions can include work in flight. Full TTFT, decode and quality remain unmeasured. The C2S 129,024-position replacement also lost connectivity. Its preceding warm append took 2.639 s to first delta.

### Editing the last 1,024 positions

One strict sequence followed by one edit-enabled sequence on C2S. Each sent a fresh primer, appended a retrieval question and replaced the last question with a reverse-order retrieval. Both sent full histories, temperature zero, seed 31 and medium reasoning. All three visible answers matched. Times start before HTTP connect and include the entire stream through SSE DONE.

| 8,192-position replacement | Restored | First delta | First visible | DONE | Committed tokens/s after first |
|---|---:|---:|---:|---:|---:|
| Edit enabled | 7,168 | 2.384 s | 5.339 s | 5.995 s | 31.57 |
| Strict append | 0 | 18.224 s | 21.285 s | 21.838 s | 35.70 |

The observed first-delta and whole-turn ratios were 7.64 and 3.64. The three-turn ratio was 1.60. The replacement produced 115 versus 130 committed positions including reasoning. Different token sequences preclude a matched decode speedup. On rank zero the edit arm had a 131.28 ms median step with 120.68 ms median target verification. The medians are independent.

### Reading the CSV

Each row is a single medium request. The first delta was reasoning. Divide committed count minus one by DONE minus first delta for decode. Divide visible count by DONE for effective visible throughput. Visible and reasoning counts use independent tokenization. The prefill timer covers newly computed input on rank zero. Warm rows have a preceding real fill. Cold versus warm ratios do not establish faster decoding.

C2R used earlier pacing. Its long edit passed but the strict control stopped on a thermal guard. C1 used strict extension. Chinese structure, math and code passed, while long prose missed the minimum length. D4 used the earlier 128K layout. Its prose missed the length requirement and its math output violated the strict JSON format. Failed rows retain their timings.

## D4 · 128K file read and coding · 2026-12-17

[Model, image, runtime and numerical results](benchmarks/daily-d4-20261217.json)
cover a single active client with a reusable prefix. OpenCode CLI 2.5.1
used greedy sampling, seed 31 and reasoning off. The timer starts at
process launch and ends at exit, including transport, one file read and
both model requests. Count only the final visible answer. The cold
acknowledgement is a separate process.

| Sample | Visible tokens | Cold acknowledgement | Follow-up | Visible tok/s |
|---|---:|---:|---:|---:|
| Recheck, six local heads, single run | 419 | 25.417 s | 17.209 s | 24.35 |
| Original five pairs, local verification, median | 447 | 25.458 s | 15.820 s | 28.26 |
| Original five pairs, gathered verification, median | 447 | 25.480 s | 16.483 s | 27.12 |

The recheck had different rendered inputs and a different answer length.
Verification took 18 and 99 rounds, versus 16 and 94 in the original
pairs. All 16 ranks restored 12,864 and 13,056 positions on the two
follow-up requests. Three retrieval checks, the file marker and code
tests passed. An earlier attempt lacked a streaming timer delta during
the cold turn and remains **partial**.

The [matched comparison](benchmarks/tool-rounds-20261217.md) recorded
a median paired improvement of 4.20%. The [separate 8K coding workload](benchmarks/daily-six-heads-20261217.md)
had no file read. Its 34.12 visible tokens/s use a different timing
boundary. Neither rate predicts throughput with reasoning enabled.

## Reproduction boundary for the 1M series

- **Checkpoint** · Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2 at `85018f0b8b8724ae033e283a58e4562b7b6e2584`. The Inferact/Kimi-K3.1-Pro-DSpark draft is at `50f5a10c9385fb9a225c534dda8f7a1f5ae87110`.
- **Runtime** · `lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838` with SGLang `a8ac86595c72cdd2f340a986020bdad69a06b65e`.
- **Execution** · 16 GB10 GPUs, TP16, EP2, PP1, layer-owned FP8 sparse attention, Marlin MXFP4 experts, seven draft positions in an eight-position block, greedy target verification and single-request CUDA graphs. Only one request at a time used the shared token pool.
- **Timing** · Temperature zero, reasoning disabled, prefix reuse disabled. Input construction and token-count calibration precede timing. TTFT covers a LAN streaming chat request through its first nonempty visible text. Decode is the output count less one divided by the time from first content to SSE DONE. End-to-end speed includes TTFT. The pinned K3 API subtracts three generation-stub positions in prompt usage. Rendered counts were cross-checked against the server.
- **GPU counters** · SM activity and Tensor Core pipeline activity measure active-cycle fractions. The latter does not measure peak FLOP utilization. Give all 16 GPUs equal weight on a five-second UTC grid starting at least 11 seconds into each phase to exclude spillover from a rolling window. Samples must be at most six seconds old with at least 90% coverage on every card. Gaps are excluded and disclosed. No complete grid point means the metric was unmeasured. A pass requires more than 30 visible tokens/s, over 45% mean SM activity and over 15% mean Tensor Core activity on the same workload.

## Coding replay · 2026-12-17

A fresh run of [profile C](benchmarks/manifest.json) with the [same 65,792-position archive and interval-merge task](benchmarks/ranges.json) recovered the marker, passed four assertions and passed independent isolated checks for empty, inverted, unsorted, adjacent and iterable inputs. The input SHA-256 was `92b9456be7f870f862a6701bb2b56b429db0847a7c5d0dd3ce43dd329772b471`. The deployed runtime hash was the same as in the [capacity trial](benchmarks/capacity-c-20261217.json). No prefix tokens were cached.

| Usage / visible | TTFT | Last text | DONE | Visible after first to DONE | Visible whole request |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 342 / 335 | 150.809 s | 160.786 s | 160.986 s | 32.82 tokens/s | 2.08 tokens/s |

The legacy usage count gives 33.51 tokens/s after first text. There were 77 verification graph replays. Median and p95 gaps between text events were 133.42 and 213.25 ms, with a maximum of 242.96 ms. Whole-request SM and Tensor Core activity averaged 38.64% and 6.82% over 29/30 valid grid points. Decode lasted about 10.18 s and produced no isolated five-second grid samples after the clearance interval. This single repetition does not establish an improvement over the earlier run.

## Near capacity · 2026-12-17

[Profile C data](benchmarks/capacity-c-20261217.json) use the pinned runtime above and the same cold archive input as the earlier attempts. All 1,021 chunks were scheduled, the target verification graph ran 388 times, and the client received SSE DONE. The answer stopped naturally at 1,726 usage tokens from a budget of 3,072. The input and budget together filled the configured window. Actual generation stopped before the limit.

| Boundary | Result |
| --- | ---: |
| First visible text | 2,481.641 s |
| Last visible text | 2,549.013 s |
| SSE DONE | 2,549.405 s |
| After first text through DONE, legacy usage count | 25.46 tokens/s |
| After first text through DONE, 1,719 re-tokenized visible tokens | 25.35 tokens/s |
| Whole request through DONE, re-tokenized visible text | 0.674 tokens/s |
| Gaps between text chunks, p50 / p95 / max | 175.81 / 246.92 / 620.91 ms |

The independently tokenized text omits invisible output. The streaming calculation subtracts one visible token from its numerator. Chunks can contain multiple tokens. This frozen profile provided no per-token emission timestamps. The release label was correct. The required Python structure failed, and the syntax or import-policy gate prevented isolated unit testing. **Quality remains unverified and the trial is partial.**

| Phase | Complete grid points | Mean SM | Mean Tensor Core |
| --- | ---: | ---: | ---: |
| Decode | 11 / 11 | 51.32% | 4.53% |
| Prefill | 486 / 494 | 37.17% | 6.92% |
| Request | 499 / 508 | 37.53% | 6.86% |

Average transmit rates per attached port during decode were 4.60 Gb/s on the switched links and 0.23 Gb/s on direct links. Both rails were counted and the direct average excludes the unconnected pair. These interval averages do not exclude short stalls or synchronization costs. No adapter retransmissions were observed in the enclosed samples. Prefill scheduling slowed from 435 to 410 tokens/s across the input. This is a single workload, with no evidence yet of a daily follow-up speedup.

## Earlier near-capacity attempts

**No completed run to date meets all three targets.** Each [archive workload](benchmarks/near-capacity.json) combined label retrieval with code generation, 52,260 generated records, 1,045,504 rendered input tokens and a 3,072-token generation budget. Together they occupy the entire configured context of 1,048,576 positions.

| Profile | Last scheduled positions | Valid prefill samples | SM | Tensor Core | TTFT and decode |
|---|---:|---:|---:|---:|---|
| C | 466,944 | 208/213 | 38.13% | 6.83% | Unmeasured, stopped early |
| B | 577,536 | 318/332 | 33.41% | 5.83% | Unmeasured, worker interruption |

Both measurements are partial. The last observed scheduler count may include in-flight work. The GPU means include only the observed prefill prefix. No valid point exceeded both activity thresholds. Neither earlier attempt produced an answer to validate. The 65,792-position results below cannot be extrapolated to the near-capacity workload.

## Historical 65,792-position comparison · 2026-12-14

The [redacted observations](benchmarks/ranges.json) use the same synthetic archive of 3,280 records, a label near the 31% position, and an interval-merge task with a 768-token answer budget. All runs recovered the label, passed syntax and structural checks, and had zero cached input tokens. Generated code was never executed. One run per profile cannot establish a speed distribution.

| Profile | Chunk | Output | TTFT s | Visible tokens/s | End-to-end tokens/s | SM | Tensor | Request samples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C | 1,024 | 350 | 149.735 | 32.698 | 2.182 | 40.43% | 7.07% | 28/30, partial |
| B | 1,024 | 350 | 183.482 | 33.991 | 1.8065 | 32.56% | 5.28% | 37/37 |
| A | 256 | 342 | 246.883 | 30.143 | 1.3246 | 41.12% | 4.85% | 49/49 |

Profile C groups 48 attention heads per switch. Against B it shortened TTFT by 33.75 seconds (18.4%). The inputs and generated text matched byte for byte. C needed 81 verification rounds compared with 77 in B, reducing visible output speed by 3.8%. The paired [microbenchmark](benchmarks/components.md) isolates the grouped attention operation.

B compared with A enables the runtime’s 16-way prefill index split by increasing the chunk size. TTFT fell by 63.40 seconds, about 25.7%. A host-memory staging change for large draft tensors applies during startup outside the timed requests.

GPU means cover the whole request. Two points in C failed the all-card sampling requirements. None of the three decode intervals contained a complete isolated sample after the guard interval. The measured activity ratios remain below the targets.

# Real client throughput with one tool round

A later [deployment recheck](daily-d4-20261217.json) reached **24.35 visible
tokens/s** on a different rendered input. The [timing breakdown](../BENCHMARK.md#d4--128k-file-read-and-coding--2026-12-17)
keeps that one run separate.

## Original D4 comparison

**28.26 visible tokens/s** was the median of five warm file-read and
code turns. All five ran faster than their controls. None cleared 30.
The [full-window test](capacity-c-activity-20261217.md) is separate.

## What changed

Use the exact [runtime and model pins](verified-experts-20261217.md#reproduction-boundary)
with the same partitioned build, 131,072 positions and one active session.
Keep six local heads during prompt processing. During verification compare
48 gathered heads (A) with six local heads (B). Keep the original expert
arithmetic and seven proposed tokens. The alternative arithmetic and
variable-width controls in the binary stayed inactive. Both paths had the
same identity and response-timing instrumentation.

OpenCode CLI 2.5.1, greedy seed 31, reasoning off, 8,192 synthetic base
positions plus a 128-position task extension before client wrapping.
Each arm starts a new isolated session and primes it with a short acknowledgement.
The timed follow-up requires one file read and a tested code answer. Serial
request lengths after rendering were 12,887, 13,069 and 13,166. The two
follow-up calls restored 12,864 and 13,056 positions. The timer runs from
process launch to exit, including the read, model requests, and transport.
Only the final visible 447 tokens count. Every pair matched rendered inputs,
retained IDs, stops, tool arguments and quality checks. This repeats one
task to measure variability. It does not establish general coding quality.

| Pair in run order | Execution | A visible tok/s | B visible tok/s |
|---:|:---:|---:|---:|
| 1 | AB | 27.121 | 28.293 |
| 2 | BA | 26.400 | 27.988 |
| 3 | AB | 27.059 | 28.040 |
| 4 | BA | 27.120 | 28.256 |
| 5 | AB | 27.130 | 28.270 |

Median paired gain was 4.20%. Medians below are independent. Response
intervals cover the first application body send through DONE. Other time
includes both prefills, tools, process, and transport. The CLI can buffer a
whole response, so it cannot establish first visible text latency here.

| Seconds | A | B |
|---|---:|---:|
| Cold acknowledgement, separate turn | 25.480 | 25.458 |
| Whole follow-up | 16.483 | 15.820 |
| Tool request response interval, 16 rounds | 2.033 | 1.936 |
| Answer response interval, 94 rounds | 12.718 | 12.108 |
| Outside both response intervals | 1.764 | 1.800 |

To reach 30 at this answer length the turn must take at most 14.900 s.
The residual gap was 0.920 s, equivalent to 8.36 ms per verification
round if all other costs hold. Median slowest-rank answer step times
fell from 135.16 to 128.68 ms. A different workload needs its own budget.

## Counters

For each device, match only pairs with observations on both arms, average
within device first, then weight all devices equally. Use raw five-second
observations inside clock-bracketed phases with additional guard time.

| Phase | Matched device pairs | A SM / Tensor % | B SM / Tensor % |
|---|---:|---:|---:|
| Prompt processing | 80/80 | 44.07 / 8.14 | 43.76 / 8.10 |
| Answer after first visible send | 55/80 | 49.29 / 1.89 | 50.31 / 2.01 |

Only 2–5 answer pairs contributed per device. This partial sample cannot
certify the utilization targets. In B, eight device means exceeded 50% SM.
The Tensor range was 1.53–2.67%. Per-device variation and time spent in
non-matrix operations warrant component timings before changing kernels.

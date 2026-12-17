# Where a single coding request spends time

The strongest measured user-facing change in this diagnostic was reuse.
The two 8,320-position code requests produced identical visible and
retained token IDs, stop decisions and test results. Reusing 8,192
positions reduced first visible text from 16.61 s to 0.85 s. This is
one cold run and one warm run. Treat the [five matched CLI pairs](tool-rounds-20261217.md)
as the more representative evidence for tool use.

## Measurements

Use the [exact target, draft and runtime revisions](verified-experts-20261217.md#reproduction-boundary)
with six local heads in both phases. The timed build SHA-256 was
`7e9deb8afa77459427d0549fdc0dde1b74927a62bae33ff78cae9a81bbcf6afd`.
The separate 131,072-position daily profile used original expert arithmetic,
stable prefill ordering, 1,024-position chunks, TP16 / EP2 / PP1, two
eight-device groups, seven direct pairs, seven proposed tokens, greedy
sampling with seed 31 and reasoning off. No weight, tokenizer or template
changes. Instrumentation added GPU events on all devices and can wait on
the final event when a request closes. Times include diagnostic overhead.

| Workload | Visible tokens | First text s | First text to DONE tok/s | Whole request tok/s | Verification rounds |
|---|---:|---:|---:|---:|---:|
| Code, cold | 398 | 16.606 | 34.15 | 14.10 | 85 |
| Chinese prose, cold | 156 | 16.380 | 11.41 | 5.21 | 100 |
| JSON, cold | 85 | 16.612 | 37.22 | 4.50 | 16 |
| Tool call, cold | No text | N/A | N/A | N/A | 18 |
| Code, warm | 398 | 0.846 | 33.42 | 31.28 | 85 |

All five single requests passed their functional checks. Inputs contained
three retrieval markers. Whole-request time starts at submission and ends
at SSE DONE. Post-first-text rates exclude the first visible token.
Tool selection ended at 29.36 s and passed argument checks. A separate
20-visible-token short test passed byte-level state and replica checks.
Its added state reads exclude it from performance comparisons.

## GPU events

Each column reports an independent median across complete groups of 16.
At each observation select the device with the longest target span and
inspect its component spans. The four prompt observations were early
full chunks. The nine sampled final replays include acknowledgement and
tool stages. A final replay may contain uncommitted work. Standard
in-flight verification observations were unavailable. Timers can nest,
include peer waits or overlap. The rows cannot be added.

| Component | Prompt, ms per 1,024 positions | Final replay, ms per 8 positions |
|---|---:|---:|
| Entire target | 1,964.16 | 119.21 |
| MoE forward | 1,266.84 | 74.31 |
| Routed experts | 558.81 | 34.75 |
| Linear attention | 74.62 | 20.30 |
| Sparse attention block | 147.33 | 11.02 |
| Reduction of 7,168 columns | 259.97 | 11.52 |
| Reduction of 10,752 columns | 406.24 | 13.95 |

A separate OpenCode CLI 2.5.1 file-read and code turn in this build
returned 447 visible tokens at 25.70 tokens/s from launch to exit.
Do not compare that timing directly with another build or a server-only
request. For a fixed application workload, measure communication waits
and expert execution on committed steps before picking a new kernel.

## Draft diagnostics

In prose, 58 of 100 rounds accepted no proposed token. In coding that
count was 9 of 85. The [causal history replay](../experiments/round_history.py)
tested 28 rules on the actual round starts. It retains the first 0–6
proposed tokens then attempts a continuation from committed history with
a minimum match of 4, 6, 8 or 12 positions. The best fixed rule yielded
zero net extra positions for code and JSON and three for prose. Counts
are conditional on baseline boundaries and cannot predict elapsed time.
Tool traces were ineligible for this diagnostic. No history proposal
was sent to the verifier.

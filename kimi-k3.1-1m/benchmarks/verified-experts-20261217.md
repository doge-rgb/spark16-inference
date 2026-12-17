# Does verifying fewer expert rows help single-stream coding?

**Decision** · Keep the original serving defaults. Reducing the verification
width added a step on this workload. With identical rendered input, the two
ways of accumulating projection sums also led to different completions.

## Reproduction boundary

Use the [pinned manifest](manifest.json), target
`85018f0b8b8724ae033e283a58e4562b7b6e2584`, draft
`50f5a10c9385fb9a225c534dda8f7a1f5ae87110`,
SGLang `a8ac86595c72cdd2f340a986020bdad69a06b65e` and image
`lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838`.
The experiment used a partitioned runtime with SHA-256
`0348cd0720e4577c8827dad6ad88504143eaa6a38ff879db6caf6a7c25a54b54`.
The portable launcher has separate execution paths.

Use the [daily layout](daily-six-heads-20261217.md), with six local heads for
both prefill and verification, deterministic prefill routes and a 131,072
context limit. Retain MXFP4, FP8 latent storage, original recurrent states,
seven drafts and eight physical verification positions. The test used one
greedy client with reasoning off, TP16, EP2, PP1 and seven links between two
groups of eight GPUs.

Each five-pair diagnostic built a single 8,192-position coding prefix. The
ten readers each appended 128 positions, alternating AB, BA, AB, BA, AB.
All restored the original boundary on every rank. No reader was allowed to
replace the original. The synthetic prompt used seed 31, budget 768 and
rendered ID digest `14ef0f2ca31475b08a670ebfc7bcbdc885dc1a4576f4b04c3cab95a35ff74062`.
Each arm verified generated IDs, stop boundaries, retrieval and code tests.
The diagnostics include these checks and streaming instrumentation. They
cannot establish uncached performance, generalization to new prompts or
full-window capacity.

## Dynamic width with the same arithmetic

Both arms ran the [confidence head](confidence-window-20261217.md),
an expert mask and complete K reductions. A recorded the recommendation
but used all positions. B applied the recommendation. Generation IDs,
termination and visible output matched on all five pairs. Each generated
405 positions and 398 visible tokens. Times and rates below are within-arm
medians. Streaming counts visible tokens after the first through SSE DONE.
The entire follow-up covers client dispatch through DONE.

| Width | Rounds | First text (s) | Streaming (tok/s) | Entire follow-up (tok/s) | Slowest device per round p50 / p95 (ms) |
|---|---:|---:|---:|---:|---:|
| Always eight | 82 | 0.648 | 37.36 | 35.24 | 127.72 / 134.16 |
| Dynamic | 83 | 0.740 | 37.15 | 34.77 | 127.51 / 134.32 |

At widths 2, 4, 6 and 8, plan counts were 0, 2, 4 and 76 on the control.
One decision would have removed two valid positions. The dynamic run then
used 0, 2, 4 and 77 rounds. The median paired throughput ratio was 0.984,
with one win in five. The smaller amount of work in six rounds could not
reliably cover the extra verification step.

Across these ten requests, the median of the longest text gaps was 148 ms
at application send completion and 272 ms at client receipt. At each
request's worst client gap, the corresponding interval grew by a median
143 ms. Matching the same message ordinal avoids subtracting independent
wall clocks. Buffering, transport and scheduling remain possible contributors.

## Accumulation order

In the earlier five pairs, one graph used native Marlin reductions and the
other accumulated each small projection across K in one block. Both kept
the same precision and input. Each produced internally repeatable answers
that passed the workload checks. Native generated 394 visible tokens and
the candidate generated 398. All five pairs failed token identity, so
there is no matched speed comparison.

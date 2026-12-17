# GPU and host synchronization for small reductions

## Decision

Keep the existing separate launches. One cooperative grid did not improve
any paired interval. Letting the last producer block notify the host had
mixed results, including a regression at the most common verification width.

## Measurement

Single GB10, SM121, in the [pinned container](manifest.json)
`lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838`.
Synthetic BF16 tensors, no checkpoint or network. A host thread exchanges
mapped-memory buffers in the original three phases. CUDA events enclose
92 pairs of reductions with 10,752 and 7,168 elements per row. Each timed
graph replay follows a warmup. Rotate the first arm and reverse the order
in adjacent rounds. Use the same inputs within each pair.

[Cooperative kernel](../experiments/cooperative_fold.cuh) uses grid barriers
and system visibility fences. The separate last-block experiment uses a
system fence and a completion counter in each selected stage. The final
producer publishes the request. In both cases check the initial staging
buffer, FP32 sum in sender order rounded to BF16, BF16 pair sum, and
reassembled output with the same two rounding points. The participant
without a direct partner still enters all handshakes.

| Trial, newest first | Width and response | Samples | Paired result |
|---|---|---:|---|
| Last block, seed 1928 | 8 rows, host copy, three simulated positions | 72 per arm | Publishing all stages with 128 threads lost 0.076–0.116 ms at the three medians |
| Cooperative, seed 1405 | 8 rows, host copy, eight logical lanes | 32 per arm | 48 blocks × 256 threads lost 1.66 and 1.71 ms |
| Last block, seed 281 | 8 rows, host copy, two positions | 32 per arm | The same all-stage rule lost 0.111 ms and saved 0.001 ms |
| Cooperative, seed 917 | 8 rows, host copy, seven logical lanes | 24 per arm | 48 blocks × 256 threads lost 1.72 ms on a paired position and 1.00 ms on the extra participant |

Across the two last-block trials, only merging the pair sum and publication
came close to neutral at width eight with copies. It won 46 of 104 pairs,
with a median loss of 0.0025 ms. Applying all three mergers with 64 threads
sometimes helped width one. That does not justify changing width eight.

Untimed mixed shapes checked 100,638,720 BF16 output words at widths 1–8.
Additional correctness runs checked each captured graph before and after
timing. A preloaded diagnostic omitted incoming copies, so only its
timing was used. The cooperative variant won 0/552 across all timed
controls, including width one and the preloaded diagnostic. The eight-lane
case simulates arithmetic on one GPU. Actual interconnect traffic,
end-to-end latency and token rates were unmeasured.

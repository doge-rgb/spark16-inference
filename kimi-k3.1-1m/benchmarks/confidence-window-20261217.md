# Adaptive expert work with a static attention graph

## Status

[Device policy and reference arithmetic](../experiments/confident_window.py)
for a single greedy client using the [pinned Kimi K3.1 Pro target,
DSpark draft, runtime and container](manifest.json). The trial keeps
TP16 / EP2 / PP1, a 131,072-position daily profile and a physical window of
eight. Only isolated SM121 components have run. No serving default changed.

## Hypothesis and control

The frozen draft carries a trained confidence projection. Enable that
projection in an isolated build while keeping the static target layout.
Estimate survival through draft j as the product of the first j conditional
probabilities, matching the scheduler convention. Expected committed
positions at width w equal one target token plus survival through each
of the first w−1 drafts. Maximize this sum divided by assumed step time.

The screen uses 119, 126, 131 and 134 ms for widths 2, 4, 6 and 8. Starting
with a rounded 134 ms from [one client workload](verify-cost-20261217.md),
subtract 15, 8, 3 or 0 ms. These discounts round down the smallest
per-map median gains from the two prior [local expert runs](verification-limits-20261217.md).
They are assumptions for a falsifiable test. Overlap, communication,
acceptance and changing round starts could invalidate all of them.

One TP root chooses the width. Broadcast one int32 on the device before
replay. Keep the same graph on all ranks. Invalid scores retain all eight
positions and disqualify the report. The acceptor masks comparisons and
scores after the boundary, then applies the native cutoff. A full-width
control records suggested widths but always executes eight rows. Record a
4 × 8 joint histogram and a digest of ordered proposed widths, applied
widths and accepted counts. Check the digest on all ranks. A pending last
step receives no output credit.

## Component observations

- With seed 997, the generated trial exercised 96 variable-width replays
  across three synthetic routing maps and four controls. All 229,490,688
  checked BF16 expert words matched their own ungated whole-K reference.
  Masked suffixes were zero. Synthetic target logits were verified separately
  and included invalid tail values. Final in-flight steps were exercised.
- Independent fixed-width timings within the same build reused the
  [six-map, 60-pair CUDA event protocol](verification-limits-20261217.md).
  The control took 45.554 ms per 92 local expert calls. At widths
  8, 6, 4 and 2 the median paired savings were −0.112, 8.586, 18.323 and
  30.012 ms. These timings exclude the policy and acceptance.
- With seed 1617, 20 rotating, alternating groups of 24 eager steps at
  vocabulary 163,840 gave wall medians of 0.052 ms for native acceptance,
  0.182 ms for the full-width policy control and 0.195 ms for dynamic
  decision and acceptance. Paired dynamic overhead was 0.142 ms. The
  FP32 score mask added about 5 MiB of temporary allocation. No confidence
  projection, TP traffic, draft, full target or client was timed here.
- With seed 681, the two original BF16 confidence tensors (15,362 bytes)
  were loaded into the native FP32 projection. On synthetic hidden features
  and Markov embeddings, 128 graph replays agreed with eager evaluation.
  Of 128 calls through the planning hooks, 64 used the head outputs and
  64 used forced probabilities. These features cannot establish calibration.
- Other deterministic checks matched 1,253 scalar decisions and 552
  greedy commit cases. In 128 additional steps across 69 KDA layers,
  committed BF16 outputs, FP32 recurrent state and convolution histories
  matched the original cutoff control. Emulated rank disagreement and
  four invalid score inputs were tested locally.

## Required before selection

1. Run the full-width shadow and verify each rank. Report lost positions
   at the same starts separately for tools and answers.
2. Compare full and capped acceptance with identical expert work, then
   compare capped acceptance with and without gating. Repeat with the
   masked graph held fixed. Start with five interleaved pairs per workload.
3. Reject any target-only greedy mismatch, stop or tool discrepancy, cache
   inconsistency or unstable rank behavior. Compare whole client turns,
   cold and warm TTFT, and late stalls. Measure actual head and broadcast
   cost. Real traffic, acceptance, client throughput, long-context quality
   and hardware utilization are all unmeasured for this candidate.

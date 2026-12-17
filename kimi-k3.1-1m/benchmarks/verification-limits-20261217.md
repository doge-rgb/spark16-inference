# How much work can a shorter verification window avoid?

## Scope

The [pinned Kimi K3.1 Pro runtime](manifest.json) has a confidence head in
the draft configuration. In a dry 128K TP16 / EP2 / PP1 launch with seven
drafts, the linear attention backend accepts ragged graphs while the sparse
attention backend declines them. The combined graph eligibility check failed
for both the static and compact settings. These are configuration checks.
No checkpoint was loaded.

The [experimental mask](../experiments/verify_gate.py) keeps eight physical
target positions, the entire input, seven draft proposals, and the original
communication shapes. For a chosen width w, ignore expert assignments on
rows w through 7. The [greedy verifier](../experiments/prefix_accept.py)
inspects only the first w score rows, so it can accept at most w−1 drafts
plus one target token. Commit still uses the original eight-slot stride.
This leaves attention, other projections and draft work on the full window.
The test excludes sampling, grammar constraints, simulated acceptance and
acceptance folded into a graph.

## Measured on one SM121

Six synthetic top-16 maps, 448 local EP2 experts, 3,584 BF16 channels,
signed MXFP4 words, E8M0 exponents 116–123. A graph reuses a synthetic
weight bank for 92 independent pairs of projections, including activation
and combination. The common routing logit deviations are 0.78, 0 and
1.65, twice each. Rotate and reverse the order over ten pairs per map.
CUDA events include two forced device copies in the masked runs. The
control uses all eight positions without a mask. All timings are GPU ms
for local expert work only. Paired savings are the median of differences.

|Seed and implementation|Live positions|Control|Masked|Saved per pair|Wins / 60|Earlier BF16 words changed|
|---|---:|---:|---:|---:|---:|---:|
|907, integrated whole K|8|45.697|45.589|−0.211|19|0|
|907, integrated whole K|6|45.697|37.127|8.466|60|0|
|907, integrated whole K|4|45.697|27.104|18.675|60|0|
|907, integrated whole K|2|45.697|15.443|30.344|60|0|
|703, whole K|8|44.641|44.958|−0.183|15|0|
|703, whole K|6|44.641|36.713|7.903|60|0|
|703, whole K|4|44.641|27.055|17.566|60|0|
|703, whole K|2|44.641|15.403|29.142|60|0|
|703, original|8|45.234|45.314|−0.254|15|0|
|703, original|6|45.234|37.373|7.881|60|13,940|
|703, original|4|45.234|27.586|17.641|60|10,339|
|703, original|2|45.234|15.802|29.365|60|5,714|

Earlier words compare each kernel against its own unmasked output.
Every masked suffix was zero. Only [whole K](expert-causality-20261217.md)
is retained as a candidate for a controlled test. Its arithmetic differs
from the original. No model-level token equivalence is established.

## Acceptance and recurrent state

With synthetic logits the native cutoff and the sliced greedy path agreed
with an independent oracle on all 512 cases at vocabulary 4,096 and all
40 at 163,840. Checks include the bonus, committed tokens, sequence
lengths and slot mapping. The synchronizer only counted sites. Two runs
with 69 KDA layers and widths 4, 8, 2, 6, 8, 6, 4, 2 repeated in 32-step
sequences matched committed BF16 output, FP32 recurrent state and
convolution history in 128 of 128 steps, including perturbed suffixes.
These are component fixtures with synthetic projections.

## Decision

In the previous [single greedy agent turn](verify-cost-20261217.md),
a four-position limit would have needed to save about 3.35 ms per tool
step and 37.44 ms per answer step at the same starting positions.
Those positions can change after the first shortened step. Test the tool
phase and answer separately. Keep eight positions as a control.

First compare the original acceptance to the eight-row slice, then a fixed
slice with and without gating. Compare short and full windows separately.
Require matched token IDs against target-only greedy decoding, stop and
tool arguments, all ranks, cache lifetime, measured latency and at least
five interleaved pairs. TP traffic, full decode time, client speed and
1M behavior of this candidate remain unmeasured. Defaults are unchanged.

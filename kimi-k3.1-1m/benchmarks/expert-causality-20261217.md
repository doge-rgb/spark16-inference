# Can later expert choices change the first verification position?

The [complete K experiment](../experiments/whole_k.py) assigns every small
output tile to a CTA that traverses the whole reduction dimension. The pinned
Marlin implementation can split that dimension depending on the active
experts. Changing where FP32 partial sums meet can change BF16 rounding on
earlier rows. This experiment keeps the original weight format, scales, bias,
activation and accumulator precision.

## Signed MXFP4 control

One SM121 GPU, [pinned container and SGLang commit](manifest.json), synthetic
weights from signed 32-bit words, E8M0 exponents 116 through 123, seed 9123.
The workload is one local half of an EP2 routing map with 448 local experts
and 16 choices per token. Each graph contains 92 independent calls sharing
a synthetic weight bank. Each call includes both Marlin projections, SiTU
and combining. Inputs have eight positions and 3,584 BF16 channels. No
checkpoint, interconnect, prefill, drafting or complete model is timed.

At each of six inputs, compare 10 paired CUDA event observations, reversing
order every other sample and warming each replay first. The common expert
logit offset has standard deviation 0.78, 0, 1.65, then the same three
settings again. A scoped capture verified 92 up and 92 down projections.
The unselected path retained the original graph.

|Measure over 60 pairs|Stock|Whole K|
|---|---:|---:|
|Median GPU ms per 92 calls|45.613|45.149|
|Faster member of pair|4|56|
|Prior BF16 words changed after rerouting later positions|51,431|0|
|Prior BF16 words changed after masking later positions|67,187|0|
|Prior BF16 words changed after permuting later slots|0|0|
|Prior BF16 words changed after editing later inputs and gate weights|0|0|

Each mutation keeps the first 1 through 7 rows in turn, with 55,394,304
checked BF16 words per mutation across the six inputs. After rerouting there
were 2,245 affected layer comparisons out of 3,864, including 78 with
unchanged active expert count. With all routes absent both paths returned
zero. The median paired decrease was 0.717 ms. The two medians in the table
are calculated separately.

**Numerical limit.** The new 8-position path differs from stock in 10,834
of 15,826,944 BF16 words on unchanged full inputs. The largest relative L2
over these six comparisons is 0.000104. Zero differences under suffix edits
are a property observed within this synthetic candidate only.

## Width control

Seed 617, nonnegative packed words and E8M0 byte 120, otherwise the same
single-shard geometry. The first width rotates and the order reverses for the
second measurement of each pair. Compare each graph with its own first rows
at eight positions. Counts include one comparison per input at each width.

|Positions|Stock ms|Whole K ms|Faster out of 60|Stock changed words|Whole K changed words|
|---:|---:|---:|---:|---:|---:|
|8|45.412|45.005|51|0|0|
|6|36.801|36.367|56|4,545|0|
|4|26.788|26.250|57|3,465|0|
|2|15.263|14.949|54|2,747|0|
|1|8.632|8.355|54|911|0|

The [two-shard control](expert-demand-20261217.md) also lost all observed
width-dependent differences when repeated with complete reductions. The
two-shard runs were separate, so use only the interleaved single-shard
results above for paired timing.

## Decision

Keep this as an isolated candidate. Compare against the same target and
draft using the ordered control, greedy target-only IDs, stop behavior,
prefix restore, rollback and tool arguments on the full model before any
serving change. No causal claim about client errors follows from one
operator. Compiling and discarding the test process leaves the installation
unchanged.

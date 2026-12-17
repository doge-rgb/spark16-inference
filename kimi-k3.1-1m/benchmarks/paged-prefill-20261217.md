# Direct FP8 index reads for single-sequence prefill

## Integrated operator check

Use one idle SM121 GPU and the [pinned SGLang build](manifest.json). Synthetic
inputs only. The [candidate](../experiments/paged_prefill.py) reads 64-token
physical pages with 128 FP8 bytes per key and one FP32 scale per token.
Each query has 32 heads of dimension 128, FP8 E4M3 and FP32 gates.
The original gathers K and its scales once per layer before scoring. Both
use the same causal lengths, unmodified deterministic top-2,048 operator,
logical ordering and final page conversion. A compact tile uses the largest
multiple of eight within the native row allowance. Smaller or unsupported
shapes fall back. This experiment leaves the decode algorithm unchanged.

Run the pinned indexer and its original weighted CPU row split for a single
extension of 1,024 rows. Emulate the 16 rank positions sequentially on one
device. Local copies replace the all-gather. The table reports median CUDA
event time per 64 local rows, including the local copy, and paired wins.
Each input has 16 slices. Each pair uses identical keys, pages, queries and
gates. Reverse the execution order by rank and input. The packed result
includes translation to physical positions. The ragged result contains
logical positions. Seven inputs per length, seed 804, longest first.

|Columns|Native packed ms|Compact packed ms|Wins /112|Native ragged ms|Compact ragged ms|Wins /112|
|---:|---:|---:|---:|---:|---:|---:|
|1,048,576|9.009|7.444|112|8.390|6.885|112|
|1,045,504|8.787|7.256|112|8.259|7.031|112|
|786,432|6.128|5.721|96|5.622|5.233|100|
|524,288|4.367|3.664|111|4.275|3.494|112|
|294,912|2.178|2.038|100|2.072|1.938|103|
|262,144|1.946|1.833|101|1.851|1.740|95|

The previous five-input trial, seed 269, included 262,144, 524,288 and
1,045,504 columns. At 1,045,504 the packed median was 8.999 to 7.483 ms,
and ragged was 8.568 to 7.020 ms. Every one of the 80 pairs per path
favored compact. Across both trials all 239,075,328 selected slots matched.
With room for seven score rows the original path ran and produced the same
result. The first harness attempt tried to mutate a frozen metadata object
and failed before comparison. The measured harness creates each instance
with the requested transform at construction.

## Independent selection check

For each of 12 lengths from 262,144 to 1,048,576, use seven independent
page permutations and gate patterns, 64 rows each. Seeds 811 and 1123
cover aligned and partial pages, including 1,045,503 and 1,048,575. Compare
the selected set to a stable descending FP32 sort of all valid scores,
preferring earlier logical positions on ties. No mismatches among 11,010,048
slots. There were 315 rows tied at the cutoff. This checks prefill only.

## Scratch and timing controls

A separate synthetic test uses one native key gather per 64 rows and a
78,356,412-byte score budget derived from the device capacity and static
fractions 0.997 and 0.2. At 1,045,504 columns the original row blocks
are 18, 18, 18, 10 and compact uses four blocks of 16. All 18 alternating
pairs across seeds 469 and 918 favored compact. The median time changed
from 8.376 to 7.108 ms and from 8.458 to 7.416 ms. Additional peak PyTorch
allocation fell from 212.85 to 65.02 MiB and from 213.07 to 64.83 MiB.
All 5,181,864,736 valid FP32 score words and 20,054,016 selected positions
matched across the 17 length trials. Expanding the tile to spend some
of the freed memory slowed the 786,432 case. Retain only compact for
full-model testing.

No network transfer, model weights or user-visible generation participated
in these checks. Require rank coverage, memory and swap observations,
prefix and token equality, task checks and paired full-request timing before
considering a serving change.

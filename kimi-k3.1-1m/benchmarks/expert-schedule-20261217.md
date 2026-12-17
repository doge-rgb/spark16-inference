# Scheduling eight-position MXFP4 experts on SM121

## Result

Retain automatic scheduling. Increasing the maximum number of resident blocks
from three to four did not shorten the median paired time. A wider output
tile gave a small gain for the up projection. Its benefit depended on routing.
The fastest reduction tile in the first sweep changed BF16 results.

|Run, newest first|Change to one projection|Pairs|Median paired saving, ms|Wins|Changed BF16 words|
|---|---|---:|---:|---:|---:|
|1807, four stages|Up, N256, 1 block|42|0.302|35|0|
|1807, four stages|Down, N256, 1 block|42|0.280|28|0|
|1807, four stages|Up, N128, 4 blocks|42|−0.108|18|0|
|1807, four stages|Down, N128, 4 blocks|42|−0.106|19|0|
|925, four stages, follow-up|Up, N256, 1 block|30|0.095|20|0|
|925, four stages, follow-up|Down, N256, 1 block|30|0.063|17|0|
|925, four stages, follow-up|Up, N128, 4 blocks|30|−0.127|12|0|
|925, four stages, follow-up|Down, N128, 4 blocks|30|−0.094|11|0|
|925, two stages|Up, N128, 1 block|30|−4.563|0|0|
|925, two stages|Down, N128, 1 block|30|−3.840|0|0|
|925, first sweep|Up, K128 N128, 1 block|18|0.486|18|13,421|
|925, first sweep|Down, K128 N128, 1 block|18|−0.391|4|533|
|925, first sweep|Up, duplicate control|18|0.049|13|0|

## Measurement

One isolated SM121 GPU in the [fixed runtime](manifest.json). K3 shapes only.
No model weights, clients, drafting or networking. One local EP2 half, 448
experts, top 16, synthetic signed MXFP4 with E8M0 exponents 116 through 123.
Each timed CUDA graph contains 92 independent fused calls reusing the same
synthetic bank. Each includes up, SiTU, down and combining. Each observation
uses CUDA events following a warm replay. For every seed, routing uses three
shared logit offset scales of 0.78, 0 and 1.65. Orders rotate and reverse on
successive pairs of rounds. The pairs measure repeatability on these inputs.

The [whole K control](expert-causality-20261217.md) uses K64 N128, 128
threads, three blocks per SM at four pipeline stages or four blocks at two
stages. All changes use K64 unless specified. N256 and K128 N128 use 256
threads. Block counts are the launch setting and CUDA occupancy limit.
They do not measure execution unit activity. Compare only against the control
within each run. Median control times were 45.144, 44.308, 44.057 and 43.895
ms in table order. Savings are per-pair differences, positive when faster.

Each arm checks 7,913,472 BF16 words against its own run's control plus a
second replay and an inactive routing case. The K64 comparisons do not
establish equality to the original split reduction. An application trial
needs actual routes, a common target output check and interleaved requests.
No schedule override enters a serving profile.

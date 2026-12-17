# Expert activity under measured routing

The [daily workload](daily-matrix-20261217.md) and [manifest](manifest.json)
pin the model revisions, template and image. A separate diagnostic cold
request used the same 8,320 coding positions, seed 31, with 7+1 verification.
It captured the two masked EP2 assignment maps on steps 1, 2, 3, 4, 8,
16, 32 and 64 of 83, each with 92 routed layers. Only aggregate results
are included here.

For eight positions the median number of distinct experts per layer was 72.
The larger shard had a median of 39. Occupied assignments accounted for
22.23% of padded slots. The sum of larger per-layer counts had a median
of 3,705 across frames, corresponding to 8.13 GB of logical packed weights
and scales per partition. This [count](../experiments/expert_demand.py)
does not include cache reuse or measure DRAM traffic.

## Repeatability

The following windows used one device and a single process. We seeded
activations by row count and kept the measured assignments and the
synthetic weight bank fixed. Each 29 s window had a separate graph capture
and warmup. Timing includes both EP shards and is normalized to one layer
on one shard. The activity means exclude 11 s at the start and 1 s at
the end. Order within this table follows execution.

| Window | Rows | Five-second samples | ms | SM % | Tensor % | L2 GB/s |
|:---|---:|---:|---:|---:|---:|---:|
| A1 | 8 | 3 | 0.37971 | 89.33 | 4.89 | 245.85 |
| B1 | 1,024 | 3 | 6.16852 | 74.43 | 18.07 | 317.70 |
| B2 | 1,024 | 4 | 6.17400 | 65.86 | 15.73 | 317.45 |
| A2 | 8 | 4 | 0.38010 | 54.97 | 3.08 | 245.67 |

On A the sampled final warmup output matched. Time changed by 0.10%,
while activity changed by over 34 percentage points. On B the output
digests differed. This rules out treating B as a numerically matched pair.
Neither shape was checked on every replay. Both A windows averaged
about 2,195 MHz. These short windows cannot explain the activity drift
or demonstrate a change in available compute capacity.

An additional independent process repeating seed 745 and the original
order measured 0.37948 ms, 60.32% SM and 3.13% Tensor at eight rows.
It measured 6.1786 ms, 67.33% SM and 14.95% Tensor at 1,024 rows.
Compare only the same shapes with the original trial below. No changes
to model precision, serving defaults or monitoring were made.

## Replaying one component

An isolated SM121 used the pinned Marlin implementation with synthetic
MXFP4 parameters, BF16 activations and the recorded assignment IDs. Two
EP2 shards ran serially, sharing a weight bank. The eight-row case replays
all eight frames. For 128 and 1,024 rows only the first, 46th and 92nd
expert layers were captured. Each shape ran for about 29 seconds. Wall
time per call includes launches and changing assignment maps. Exclude
11 seconds at the beginning and one at the end of each counter window.
Inspect the five-second averages with at least 90% coverage and a maximum
age of six seconds. No inter-device traffic or other model layers.

| Run, in execution order | Rows | Valid points | ms/call | SM active | Tensor active | L2 GB/s |
|---|---:|---:|---:|---:|---:|---:|
| Second, seed 2783 | 1024 | 4 | 6.145 | 82.68% | 20.30% | 318.88 |
| Second | 128 | 4 | 3.017 | 83.74% | 4.46% | 262.04 |
| Second | 8 | 3 | 0.380 | 80.99% | 4.25% | 245.81 |
| First, seed 745 | 8 | 4 | 0.377 | 51.11% | 2.92% | 247.39 |
| First | 128 | 4 | 3.010 | 53.84% | 2.98% | 262.78 |
| First | 1024 | 4 | 6.155 | 52.82% | 13.05% | 318.30 |

Clocks averaged approximately 2,195 MHz. All 23 points had 100 samples each
and no recorded overflows. Larger prompt blocks had a higher tensor duty
cycle in both processes. Between processes the absolute ratios moved sharply
despite comparable latency and L2 rates. The random inputs and execution
order also changed. This comparison cannot determine the cause. Preserve
the observed means and assess end-to-end latency separately. See the
[CUPTI PM Sampling guide](https://docs.nvidia.com/cupti/main/main.html).

## Width and tile probes

For identical route prefixes, take the median of ten rotated GPU event
measurements per shard, then the slower shard, then the median of eight
frames. At 8, 6, 4, 2 and 1 positions, 92 expert calls took 35.420, 28.677,
21.536, 13.760 and 8.532 ms. Every narrower shape changed some retained
BF16 outputs relative to the full shape. Keep the full shape for now.

At 1,024 rows a 64-row tile saved a paired median of 0.350 ms per layer
against the default 48. At 128 rows a 32-row tile saved 0.391 ms against
the default eight. This covered two sides, three sampled layers and twelve
rotated repetitions. Both alternatives and repeated default calls showed
some numerical differences. No change to serving defaults or acceptance
status follows from these isolated results.

# Projection layout in the eight-position verifier

## Fixed K3 projection check

The [pinned runtime and model pair](manifest.json) define the target shapes.
All numbers below are from one SM121 GPU with synthetic inputs. The actual
K3 BF16 GEMM helper used its AUTO backend. Each graph runs 92 calls using four
repeated sets of synthetic weights. An isolated worker reads previously
filled peer slots in mapped memory. There is no network wait. The router
stays FP32 and dense expert inputs keep the original conversion to BF16.
The output projection stays BF16. No target or draft weights are loaded.

For each position, alternate the order of the controls across ten inputs and
time four replays per observation by CUDA events. Test positions 0 and 7,
seed 1712. Times are per graph. P95 is the nearest rank. A win means the
candidate took less time on the same input. The two front comparisons share
one baseline and must be interpreted separately.

|Change|Baseline p50 ms|Trial p50 ms|Trial p95 ms|Median paired saving ms|Wins|
|---|---:|---:|---:|---:|---:|
|Permute the up projection during unpack|2.505|2.271|2.455|0.184|20/20|
|Move the existing cast to the sender, relative to fused front|8.445|8.503|8.671|−0.043|7/20|
|Fuse front staging and unpack, original wire type|8.923|8.445|8.640|0.458|20/20|

All 260,014,080 compared scalar results matched bit for bit. All candidate
graphs captured exactly 92 changed calls. Seven and eight direct-pair
transport builds compiled. Neither was exercised across devices in this test.

## Isolated staging

Two seeds, 1705 and 2081, all eight local positions, alternating receive
banks, ten paired samples per position and seed. Each sample averages 16
CUDA graph replays. Each graph handles 92 independent inputs of eight rows.
Matrix products and transport are excluded. Every value in 1,899,233,280
scalar comparisons matched. Separate one-to-eight-row tests covered finite
rounding boundaries and arbitrary router and up-projection bit patterns.
The first invalid-input test mistakenly supplied a legal shape. It failed
the harness and was excluded. The corrected test rejects nine rows.

|Variant|Median ms|P95 ms|Median paired saving ms|Wins|
|---|---:|---:|---:|---:|
|Up unpack|0.185|0.191|0.169|160/160|
|Up reference|0.354|0.363|—|—|
|Front with sender conversion versus fused front|0.212|0.223|−0.013|3/160|
|Fused front versus original|0.199|0.208|0.412|160/160|
|Front reference|0.611|0.633|—|—|

A reduced front message at eight rows would carry 10,752 bytes per peer,
down from 17,920. This is payload arithmetic. The speed of the smaller
message over the switch remains unmeasured. Keep it separate from the
direct layout comparisons. No default changed. No interconnect, model
throughput, engagement counters or client latency claim follows from this.

## Reproduce the portable subset

Use the [source](../experiments/projection_layout.cuh) with the standalone
[device test](../experiments/projection_layout.py) on an idle GB10 in the
pinned build with nvcc. From the recipe directory run

```sh
python3 -B -m unittest -q test_projection_layout
python3 -B -m experiments.projection_layout
```

The test selects each source slot, poisons its incoming copy, and alternates
bank selection over all three wire formats. Seed 711 produced 192 successful
checks across 5,160,960 output elements. This self-test uses device buffers.
The timing harness needs a separate mapped-buffer transport implementation
with ordered completion and double buffering. Neither the self-test nor this
header registers a transport or changes the launcher. Verify the original
request, state restoration, greedy outputs and five or more paired client
runs before considering an enablement decision.

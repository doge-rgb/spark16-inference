# Common-prefix replay of two expert shards

These are isolated operator results from the [pinned SGLang / Marlin
build](manifest.json) on one SM121. Use synthetic 3,584-wide BF16 inputs,
3 × 3,584 × 384 MXFP4 coefficients per expert, E8M0 scales and the original
SiTU, top-16 combination and FP32 reduction settings. The two complementary
448-expert halves execute serially using a single synthetic weight bank.
Five maps, seed 294, each contain 92 independent top-16 selections for
eight positions. Selection uses independent normal noise plus a per-layer
expert offset with standard deviation 0.78. Narrower inputs keep the same
first positions, hidden states, selected expert IDs and coefficients.

Each graph contains 92 calls. Rotate the first width across five pairs of
orders and reverse the order between observations. Also alternate which
shard runs first. For each sample take the larger of the two separate shard
times. The table reports the median across ten samples then the median
across the five maps. The demand column instead sums the larger **per-layer**
distinct expert count and takes the median across maps. The heavier side
can change from layer to layer. Neither statistic times distributed execution.

|Positions|Heavier experts over 92 calls|GPU ms per 92 calls|Different BF16 elements vs 8|Fraction|
|---:|---:|---:|---:|---:|
|8|4,737|46.013|0|0%|
|6|3,863|37.162|8,236|0.04163%|
|4|2,811|27.105|6,910|0.05239%|
|2|1,605|15.200|4,263|0.06464%|
|1|882|8.668|2,571|0.07797%|

The difference count is the sum over the two shards and five maps, taken
once per input. The denominator is 2 × 5 × 92 × positions × 3,584 BF16
elements. The count repeated across all ten samples. Each narrower shape
took less time than the eight-position control in all 50 comparisons.
The operator can change prior outputs when the work partition changes.
No model-level output comparison was possible in this test. Carry the
discrepancy into any acceptance, causal-prefix or rollback test.

[Expert demand accounting](../experiments/expert_demand.py) validates
complementary masked maps and rejects duplicate experts, missing entries
and double ownership. The packed payload per local expert is 2,193,408 bytes,
excluding bias tensors. The count measures distinct weights touched. Actual
DRAM traffic, cache hits, interconnect traffic and overlap need separate
instrumentation. A bounded synthetic capture control also recovered two
prefill samples and eight decode samples with exact assignments under CUDA
graph replay. A real checkpoint routing trace remains outstanding.

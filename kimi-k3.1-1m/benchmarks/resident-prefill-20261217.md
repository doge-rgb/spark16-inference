# Six local heads during eager extensions

## Scope and decision

Advance to a distributed correctness check only. This [experimental CUDA
path](../experiments/resident_prefill.py) needs the daily profile with full
copies of all 24 sparse attention layers. It reuses the ordered selection,
the 656-byte scaled FP8 layout, BF16 queries and the reduction tree chosen
for 48 heads. A full model run and a TTFT comparison are pending.

The [pinned container and SGLang revision](manifest.json) were used for all
four tests. These are component checks with synthetic data and no target
or draft checkpoint. Each run used one otherwise idle GB10. Two devices
were used independently. The tests involved no network or distributed
scheduler. Timing covers one eager layer on a single stream.

## Dispatch and fault tests

The daily test adapter ran 24 layers on eight sequential slices of six heads.
Both trials used fresh page permutations, first with seed 453 and then 2291.
The four extensions had 64 initial positions or 128, 13 and 1 positions after
an 8,192-position history. All 243,007,488 BF16 values agreed with the joined
48-head call. The adapter also compared timed and diagnostic dispatch on the
last slice. Each case detected a single corrupted latent byte, a repeated key
and a key from a future row.

For a distributed test, compare a digest of newly written latent rows and
a digest of all selected **logical** positions in each eight-way group.
Resolve physical slots separately on each rank. Require complete causal
coverage through 2,048 positions, chronological order and 24 layers for
every chunk, including the first 8,192 tokens and the restored extension.
Keep all copies, synchronization and hashing out of the speed test.

## Eager component measurements

Two independent seeds, 1631 and 1987. Each length has 16 paired CUDA event
observations per seed. The six-head slot rotates and each pair reverses
order on the next repetition. Warm each path before recording. A physical
page permutation and a fresh stratified causal selection are generated
per case. Report pooled p50 and nearest-rank p95 in milliseconds.
Saving is the median within-pair difference.

|History|Added positions|48 heads p50 / p95|6 heads p50 / p95|Saving|Wins|
|---:|---:|---:|---:|---:|---:|
|0|1,024|11.147 / 11.607|3.577 / 3.770|7.563|32/32|
|8,192|128|1.377 / 1.462|0.509 / 0.581|0.866|32/32|
|32,768|512|6.606 / 7.272|2.212 / 2.760|4.393|32/32|
|65,536|1,024|16.587 / 18.238|5.539 / 6.255|10.956|32/32|
|65,536|769|12.454 / 13.650|4.240 / 4.270|8.200|32/32|
|130,048|1,024|18.837 / 20.384|6.339 / 7.071|12.502|32/32|

The baseline measures a single owner with a previously assembled query. The
candidate measures one local slice. Serving would execute eight slices on
eight devices and depend on the slowest. The timings omit query exchange,
result distribution, tokenization, cache restoration, other layers and
client time. The additional PyTorch allocation for a 1,024-row output fell
from 48 to 6 MiB per measured call. These measurements exclude the cost
of keeping all latent layers resident.

Across the two tests, 227,082,240 BF16 values matched, including 49, 48,
17, 16, 8 and 1-row cases. Using the native six-head heuristic as a negative
control in the second run changed 372,833 values on short tails. The
six-head path therefore requests the split count for the joined query
explicitly. A cold 1,048,576-position profile requires a different
placement, since 20 more full layers would consume about 12.8 GiB per device.

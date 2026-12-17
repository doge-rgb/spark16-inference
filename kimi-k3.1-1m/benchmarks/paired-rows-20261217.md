# Full-window prefill with two copies per sparse layer

## Decision

Keep the [two-copy design](../experiments/paired_rows.py) as a separate
experiment. The complete 1M pool has yet to pass runtime admission. All
numbers below are isolated checks on SM121 using the [pinned SGLang
revision and image](manifest.json). Each test used a single device with
synthetic data. No target or draft checkpoint, collective, loaded service
or client request was measured.

## How the parts fit

Each group has eight participants with six heads each. For sparse layer
`i` the primary stays at `i % 8`. A second participant at
`2 + ((i + 1) % 6)` has the opposite parity and keeps a complete copy of
that layer. Positions zero and one retain three layers. The other six
retain seven each. All positions also have a write scratch and all 24 index
banks. This placement is a candidate for groups with less free memory in
the first two positions.

At 1,048,704 slots plus one page of 64, adding four layers of 656 bytes
per slot consumes 2,624.48 MiB on each of the six helpers. Size the pool
conservatively for the largest allocation. Reject a reduced context or
an incomplete allocation. Historical headroom alone cannot guarantee room
for transient buffers, graph capture and allocator overhead.

For at least 64 added positions, split the contiguous query rows in half
after gathering. The primary takes the extra row for an odd length. Both
participants compute all 48 heads for their own rows using the original
kernel, top-k and mask. Non-producers contribute zeros. The original
reduce-scatter still has exactly one contribution for each row. Smaller
extensions and verification remain on the primary. The matching control
allocates the same extra copies and leaves all computation on the primary.

## Adapter checks

Two trials used seeds 135 and 1835 with 1,024 and 65 consecutive input
rows on 24 layers. Eight participants were executed serially. The full
pool sizing and scratch offsets were checked symbolically. Device buffers
held only the test history. Each trial checked 642,318,336 BF16 values
per mode plus all unused positions, across single, paired, diagnostic and
unselected paths. All contributions matched the reference. The receive
was simulated. The two independent trial logs also exercised a host-side
replay of the proposed two groups, including rank, extent and digest
mismatch controls.

Before a timed distributed trial, require a short cold diagnostic in which
each layer pair independently resolves physical slots into logical order.
Check the new latent bytes, causal ordered top-k and the helper's entire
output against the corresponding half of the primary output. Also verify
the first half against an unsplit call. Exclude the diagnostic from timing.

## Component timing

One pair of full-size latent banks with independent physical layouts, one
joined query already gathered, stratified causal positions. Both tests
ran the same inputs within each group of observations, with warmup,
rotation and reversal. Pool 12 observations at seed 2301 with 18 at
seed 1813. Times in ms include query rearrangement, attention and preparing
the zero-padded contribution. The halves were timed **separately on one
GPU**. The larger of the two observations is a compute estimate. Network
waits, concurrent execution, host scheduling and cache contention are
unmeasured. Do not infer TTFT or generation speed from these figures.

|History|Added|Whole p50 / p95|Larger half p50 / p95|Median paired difference|
|---:|---:|---:|---:|---:|
|1,044,480|1,024|24.448 / 25.499|12.686 / 13.723|11.968|
|1,044,480|769|18.597 / 19.873|9.502 / 9.997|8.919|
|523,264|1,024|23.415 / 24.299|12.044 / 12.779|11.406|
|261,120|1,024|21.856 / 22.745|11.427 / 12.103|10.576|
|65,536|1,024|17.314 / 18.899|8.924 / 11.518|8.388|
|8,192|1,024|12.809 / 13.260|6.695 / 7.115|6.128|
|0|1,024|12.059 / 12.397|6.332 / 6.648|5.727|

The larger half was faster in all 30 observations per row. Additional
correctness cases include lengths 1, 8, 63, 64, 65 and 128. Across both
tests 355,958,784 BF16 values matched exactly. At 1,024 rows the incremental
peak torch allocation for the whole contribution was 150 MiB compared with
99 MiB for the first half, excluding the resident banks.

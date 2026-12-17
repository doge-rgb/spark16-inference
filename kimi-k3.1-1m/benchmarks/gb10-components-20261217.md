# Exact index and attention controls

All numbers on this page use the [pinned image and runtime](manifest.json)
on GB10 SM121 with synthetic data. No target or draft weights were loaded.
Eight devices share one physical switch, with two RoCE interfaces per device.
The single-device checks below use no interconnect. Keep these components
disabled in the standard launcher. They have no end-to-end acceptance yet.

## Independent oracle and candidate merge

A complete FP32 stable sort exposed **20 wrong physical slots** in one
16,384-slot batch of the replicated reference. This occurred on one of
eight devices with live lengths 0–7 and a single active score channel.
A second attempt lost a participant and returned no usable timing. Neither
run qualifies. Earlier agreement between two paths alone was insufficient.

On one GPU, emulate the eight senders sequentially and compare each result
with the full sort. For 25 length groups, five score and page configurations,
eight queries and 2,048 slots per row, each of five paths had 0 errors in
2,048,000 slots. Include all ties, partial pages, page reassignment,
shortening, the end of the window and temporary verification slots. An
additional seven short-length cases repeated 128 times showed no logical
or physical differences in 14,680,064 slots per variant when changing
length copies or offset initialization. Neither check resolves the
distributed failure.

[CUDA source](../experiments/ordered_merge.cu) and
[stream wrapper](../experiments/ordered_merge.py) are experimental.
Recompile for SM121 using the pinned image, C++17, -O3, -fPIC and --shared.
Initialize the library outside capture. The fixed input layout is
8 senders × 8 rows × 2,048 pairs, each carrying the FP32 score bits and
a unique logical index. Invalid slots use index −1. Finite scores are
required. Each sender owns every eighth 64-token page in logical order.
Use aligned, contiguous int32 records and valid device lengths at most
1,048,583, with a physical page table covering every live position.

Inject selected records without scoring or transport, and time 24 merges
using CUDA graph events. Five alternating orders per length, median ms.
Across twelve test lengths the baseline and both new methods each agreed
with full sorting in all 983,040 physical slots.

| Positions | Baseline | Score and position key | Position key and native selector |
|---:|---:|---:|---:|
| 1,045,504 | 3.8326 | 1.8393 | 1.6704 |
| 524,288 | 3.8190 | 1.8466 | 1.6707 |
| 65,536 | 3.7858 | 1.8179 | 1.6706 |

The complete key uses three bits for the row, 32 for the sortable score and
21 for the logical position. The compact alternative packs the sender-local
11-bit slot into the low bits and recovers the sender from its logical page.
It requires 67,584 bytes of dynamic shared memory. Both paths order selected
logical IDs before physical lookup. Rows with at most 2,048 valid positions
are generated directly in chronological order.

## Where striped selection became faster

This earlier test compared two deterministic paths with one another.
Both completed 16,384,000 slot checks per run without a disagreement.
For the timed positions, measure 96 graph replays divided by four, including
the index query, any local all-gather, tie selection and page translation.
After a barrier and four warmups, use the slowest of eight CUDA event times
for each pair. Each run has five alternating pairs. The two runs used seed
92181 and the same source. All times are medians in ms per 24 layers.

| Positions | Run 2 replicated | Run 2 striped | Run 1 replicated | Run 1 striped | Striped wins |
|---:|---:|---:|---:|---:|---:|
| 1,045,504 | 27.365 | 10.278 | 27.155 | 10.213 | 10/10 |
| 524,288 | 13.056 | 7.882 | 12.988 | 7.766 | 10/10 |
| 294,912 | 7.807 | 6.833 | 7.711 | 6.947 | 10/10 |
| 262,144 | 6.986 | 6.914 | 6.936 | 6.829 | 8/10 |
| 196,608 | 5.060 | 6.506 | 5.169 | 6.700 | 0/10 |
| 65,536 | 2.151 | 6.035 | 2.179 | 6.027 | 0/10 |

Keep 294,912 as a candidate admission threshold. Retest against independent
sorting across all ranks before testing a graph choice on a real request.

## Verification attention

One switch group, eight queries, FP8 KV, BF16 outputs, 2,048 keys and six
heads per rank. Each of five trials averages eight graph replays of 24
layers after four warmups. Report the median of the slowest rank per trial
and the median of the largest BF16 difference count among ranks. There
are 589,824 output elements per rank in each comparison.

| Method | ms | Changed elements |
|---|---:|---:|
| Joined 48 heads | 9.3143 | 0 |
| Local six heads with matching partition count | 1.9796 | 0 |
| Directed owner transfers | 3.6399 | 0 |
| Local six heads with automatic partitioning | 1.0536 | 264,528 |
| Separate heads | 14.3514 | 227,304 |

Only matching arithmetic or directed transfers qualify for further trials.
Duplicating latent pages has a per-rank memory cost. This test does not
establish a full-window memory budget or a generation speedup.

## Program fingerprints

| Test | SHA-256 |
|---|---|
| Length and offset controls | fdbd5c2b6b145202feeec3a5979c8f9790735a14abd3fadc26eceeaf63f39afc |
| Emulated senders | c3030a6e5df2ddce16d38b3f7a6de961fce5609b8f5cd49bb740292b002d22a3 |
| Isolated merge | d02eeccf39a758bc83bc41ca19858e94bcf7d3bf8d323290611c8f04ce92bb20 |
| Two selection runs | dc5aebc4caa4f985feead388ee40b54167fa51e21e21cc6254118d8ed1432db3 |
| Verification attention | a3971991d87c4da1915029a2d2028b38f5d808230180cb57c4fef06f72572a74 |

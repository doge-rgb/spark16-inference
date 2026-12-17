# Daily follow-ups with ordered sparse attention

Use the exact [target, draft, tokenizer, SGLang revision and image](manifest.json).
This test ran on the partitioned runtime, TP16 / EP2 / PP1, seven direct
pairs, one client, 131,072 context, 131,200 cached positions, eight state
slots, DSpark 7+1, and 1,024-position prefill chunks. Each rank holds the
24 FP8 latent layers in this daily pool. No change to precision, prompt
template or output budget. Deployed module SHA-256
`9779bf0baa4d371ba9ee42feb01bd4c18139027c4a18f5f5acfeb82816373e03`.
The launcher in this repository has separate performance characteristics.

## Matched requests

Each experiment used AB BA AB BA AB order, one independent 8,192-position
cold primer per arm, a 128-position extension and 8,192 restored positions.
Reported rates count independently tokenized visible text through SSE DONE.
Streaming subtracts one visible token and the time to first text. Each
step uses the slowest device before taking per-request medians. Table entries
are medians of five requests. All checks used temperature zero and reasoning
off. All 30 replies passed task checks. A paired timing comparison additionally
requires equal output token sequences.

| Test | Arm | First text (s) | Streaming (tok/s) | Full request (tok/s) | Step (ms) | Identical pairs |
|---|---|---:|---:|---:|---:|---:|
| Coding, stable expert alignment | Stable | 0.854 | 34.39 | 31.83 | 134.29 | 0/5 |
| Same task | Joined | 0.763 | 33.57 | 31.48 | 134.06 | |
| Short retrieval | Local | 0.800 | 26.21 | 13.11 | 124.51 | 5/5 |
| Same task | Joined | 0.766 | 20.22 | 12.24 | 129.92 | |
| Coding, attention layout | Local | 0.832 | 36.55 | 32.75 | 128.30 | 0/5 |
| Same task | Joined | 0.690 | 33.09 | 31.37 | 134.20 | |

Joined collects 48 query heads in each eight-device group. Local computes
six heads on each verifier with the original reduction partition. Both use
canonical top-k ordering. The five short retrieval pairs used seeds 31–35
and produced 18–22 visible tokens. The median paired full-request ratio
was 1.0903. This evidence applies to short retrieval only.

The coding fixture, seed 31, has rendered ID digest
`14ef0f2ca31475b08a670ebfc7bcbdc885dc1a4576f4b04c3cab95a35ff74062`.
It tests three markers and a Python interval operation with empty, reversed
and iterator inputs. The joined control produced five different sequences
in each experiment. Stable changes only the [prefill route order](../experiments/ordered_routes.py)
for blocks with more than eight rows, with the checks included in latency.
It reproduced all 367 output positions including the stop boundary, 360
visible tokens and 78 verification rounds in each of five independent
trials. The two coding comparisons remain **partial**. Repeatability on
one prompt cannot establish target-only equivalence or a speedup.

## Client measurements

OpenCode CLI 2.5.1 in a fresh synthetic project used the local attention arm,
greedy sampling, seed 31 and reasoning off. Each case started with a nominal
8K history plus the actual CLI template. The cold starts returned three visible
tokens and took 30.446 s for coding and 38.197 s for the tool case. On the
follow-up, count time from starting the process through exit, including
tool invocation, the second model call and rendering. Count only final
text. CLI JSON events can combine the entire response.

| Follow-up | Restored / recomputed positions | Rounds | Visible | Seconds | Visible tok/s |
|---|---|---:|---:|---:|---:|
| Coding | 12864 / 178 | 69 | 323 | 9.803 | 32.95 |
| Read one file, then code | 12864 / 203 and 13056 / 108 | 17 + 76 | 359 | 13.620 | 26.36 |

Both passed once. The tool case still needs a 1.653 s reduction at this
output length to reach 30 visible tok/s. No isolated 16-device decoding
activity estimate is available for these brief stages. Preserve independent
primers and run [read-only controls](fixed-prefix.md) separately. The
[near-capacity results](capacity-c-activity-20261217.md) use a different pool.

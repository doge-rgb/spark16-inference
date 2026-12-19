# Experiment ledger

## 2026-12-19 · 1M single-session deployment

[Full results](../BENCHMARK.md#session-results--2026-12-19) · [Aggregate counters](session-20261219.json) · [Completed streams](streams-20261219.csv). The two real client checks passed. Near-capacity requests remain partial. The 8K edit reduced repeated prefill work. No matched decode acceleration was established.

## 2026-12-18 · D4 with reasoning enabled · partial

The [same partitioned build and model pins](daily-d4-20261217.json)
served a functional check with medium reasoning, temperature zero and
seed 31. Two short direct requests completed with reasoning and final
text. In a separate OpenCode 2.5.1 Build session, a conversational turn
attempted two unrelated tools. A temporary test policy denied both.
This turn failed the relevance check. The follow-up retrieved the
expected marker with exactly one permitted read. All 16 ranks used
local verification across the five model requests. No user text, tool
arguments, response text or reasoning traces are included.

An earlier test with the baseline graph and reasoning off timed out.
The runs differ in more than one setting. There is no causal conclusion
or matched speed estimate for reasoning on. Keep these functional checks
separate from the controlled benchmark below.

## 2026-12-17 · D4 deployment recheck

[One complete file-read and coding follow-up](daily-d4-20261217.json)
passed at 24.35 visible tokens/s. An earlier timer precheck remains
partial. The [five-pair comparison](tool-rounds-20261217.md) retains
its original sample size. The [portable launcher](../docs/daily-runtime.md)
has only offline checks.

## 2026-12-17 · 1M single-session candidate

An indexed, paced 1M candidate failed during target verification graph
capture before the service became ready. No client throughput or answer
quality was measured. A separate single-device probe did not reproduce
the failure. The cause remains unresolved. The older [profile C capacity
run](capacity-c-20261217.json) used a different configuration.

## 2026-12-17 · P0/P3 · local heads and stage timings

[Target component timings](target-components-20261217.md) cover four early
prompt chunks and nine final replays. Decoding varied substantially
between Chinese prose, code and JSON. In-flight sample coverage is pending.

## 2026-12-17 · P0/P4 · complete client follow-ups

[Five matched read-and-code pairs](tool-rounds-20261217.md) improved
from 27.12 to 28.26 visible tokens/s at the process boundary. All five
local-head runs remained below 30. Answer counters have partial coverage.

## 2026-12-17 · P3 · verifying a variable number of expert rows

[Five identical-output pairs](verified-experts-20261217.md) on a shared
read-only prefix showed an extra verification round and one win for
dynamic width. Five earlier arithmetic comparisons failed ID matching.

## 2026-12-17 · P4 · repeatability of expert activity

[Within-process repetitions](route-replay-20261217.md#repeatability)
showed a 34.36 percentage point change in eight-row SM activity at
roughly 0.380 ms per layer and shard. The large-row output checks differed.

## 2026-12-17 · P1/P2 · local prefill and verification

[Two five-pair screens](daily-six-heads-20261217.md) measured lower cold
first-text latency and 34.12 visible tok/s on the 8K coding follow-up.
The CLI file-read task achieved 25.61 visible tok/s once.

## 2026-12-17 · P4 · replayed routing

[Expert replay](route-replay-20261217.md) found that the same route
shapes could have similar times and different average activity readings
in two processes. Narrower verification and alternative tiles still need
an output equivalence check.

## 2026-12-17 · P1 and P4 · daily verification and alignment

[Follow-up trials](daily-matrix-20261217.md) found a reproducible
prefill order on one coding task. The file-reading CLI turn still took
13.620 seconds for 359 visible tokens. Only short retrieval yielded five
matched attention pairs.

## 2026-12-17 · P0 · near-full counter analysis

[Activity by phase](capacity-c-activity-20261217.md) reuses the existing
cold run. Nine of sixteen SM averages exceeded 50% during decode. Tensor
activity ranged from 2.97% to 5.58% across the same cards.

## 2026-12-17 · P4 · GPU reduction synchronization

[Cooperative launch and last-block handoff](cooperative-fold-20261217.md)
passed the single-GPU arithmetic checks. The cooperative grid lost all 552
timing comparisons. Keep the original launches.

## 2026-12-17 · P3 · causal lookup and width sensitivity

[Exact history lookup](history-lookups-20261217.md) predicted the next token
on 522 of 26,289 possible code boundaries at minimum suffix eight. Keep it
offline. The width analysis uses accepted counts retrospectively.

## 2026-12-17 · P2 · paired full-window prefill

[Two copies per sparse layer](paired-rows-20261217.md) kept exact BF16
outputs at the component boundary. With 1,044,480 previous positions the
whole layer took 24.448 ms and the larger individually timed half took
12.686 ms. Full pool admission and real distributed execution are pending.

## 2026-12-17 · P1/P2 · daily prefill with resident latent history

[Six-head eager prefill](resident-prefill-20261217.md) matched joined
arithmetic across long chunks and short tails. A single device needed
5.539 ms for one slice after 65,536 positions, compared with 16.587 ms for
the combined owner. Eight-way replicas and client latency remain unverified.

## 2026-12-17 · P4 · expert scheduling

[Four isolated launch sweeps](expert-schedule-20261217.md) found a small
routing-dependent gain at N256. The K128 up projection changed 13,421 BF16
values. No change to serving.

## 2026-12-17 · P0/P3 · generated token identity

[Reconciled 110 historical finalizations](verification-identity-20261217.md).
All ranks agreed within each request. Repeated cold coding outputs differed.
Two isolated scheduler checks passed the same 106 boundary cases. Greedy
model parity and exact tool workflow comparison remain open.

## 2026-12-17 · P4 · shared expert overlap

[A same-stream split gather](front-pipeline-20261217.md) hid 0.348 ms per
92 calls in the local seven-copy fixture, winning 47/48 pairs. The host
responder did no network I/O. No deployment or client result is implied.

## 2026-12-17 · P4 · projection gather layouts

[Local K3 projection tests](projection-layout-20261217.md) with synthetic
weights showed median paired savings of 0.458 ms for front layouts and
0.184 ms for up layouts over 92 calls, tested separately. Sender-side BF16
conversion reduced payload by 40% and lost time locally. Distributed
execution and client effects are open.

## 2026-12-17 · P0 · long-input checks

[Two independent CPU renders](depth-20261217.md) agreed on 20 new multi-depth
inputs and two historical controls. All 100 distinguishing label positions
were located in the rendered token streams. No new model run is claimed.

## 2026-12-17 · P3 · confidence-guided validation

[Single-GPU checks](confidence-window-20261217.md) exercised the trained
projection, static target geometry and 96 changing-width expert replays.
The local decision and commit path added 0.142 ms over native acceptance,
excluding the head and traffic. Rank agreement, full-model quality and
visible throughput require a distributed trial.

## 2026-12-17 · P3 · fixed verification limits

[Eight physical positions and fewer expert rows](verification-limits-20261217.md)
preserved the earlier BF16 expert results with whole K. Four live rows saved
18.675 ms per 92 calls in the integrated single-GPU trial. Original expert
arithmetic failed the prefix check. Full-model acceptance, rank agreement
and client performance remain open.

## 2026-12-17 · P2 · direct paged prefill

[Two isolated indexer trials](paged-prefill-20261217.md) matched every
selected logical and physical slot. At 1,045,504 columns the latest packed
median fell from 8.787 to 7.256 ms per 64 local rows. TP16 transfer and
full-model TTFT remain unmeasured for this candidate.

## 2026-12-17 · P3 and P4 · verification prefix stability

[Controlled suffix edits](expert-causality-20261217.md) changed early BF16
results on the original expert kernel. Complete FP32 reductions per tile
removed the observed prefix drift and saved a median 0.717 ms per 92 calls
in the signed synthetic trial. The two arithmetic orders differ. Whole-model
greedy parity and client acceptance remain open.

## 2026-12-17 · P3 and P4 · common-prefix expert replay

[Five synthetic route maps](expert-demand-20261217.md) show progressively
less work for narrower drafts. Small BF16 differences also appear in unchanged
positions. Check arithmetic and full-model acceptance before selecting a width.

## 2026-12-17 · P4 · KDA verification and batched state commit

[Three isolated comparisons](chain-verify-20261217.md) measured about 0.49 ms
per 69-layer verification saved by a one-warp variant, with exact synthetic
rollback checks. Larger warp counts introduced differences. Keep this graph
experimental pending a full-model comparison.

## 2026-12-17 · P3 · client turn budgets

[Measured steps, width bounds and parser checks](verify-cost-20261217.md)
put the 30 visible tok/s target at 102–107 ms per round for the two
read-and-code turns, holding output and other work fixed. The pinned
runtime parsed five widths. Whole-client width comparisons remain open.

## 2026-12-17 · P4 · deterministic expert placement

[Two synthetic route controls and an operator check](moe-order-20261217.md)
showed reproducible BF16 outputs when each expert consumes tokens in a fixed
order. CUDA costs stayed close to the original. The frozen original and the
new canonical ordering can differ. Require target IDs, prefix equivalence and
end-to-end acceptance before considering a change to a serving profile.

## 2026-12-17 · P3 and P4 · independent selection and attention

[Eight-device and isolated controls](gb10-components-20261217.md) found a
promising index crossover and a faster six-head attention path that preserves
the joined reduction order in this workload. Independent sorting also caught
a replicated reference mismatch. A repeat lost a participant. All serving
changes remain opt-in. There is no new model throughput result.

## 2026-12-17 · P1 · extension size

[First append in each of nine cells](daily-grid-d1-20261217.csv) uses the
[D1 runtime](prefix-d1-20261217.json) and the pinned [model and image](manifest.json).
One client, seed 31, greedy, reasoning disabled. The coding task combines
three retrieval markers with a behavioral check on interval merging. Input
counts are rendered positions. Prime TTFT is separate from the timed append.
For each append, first and last mark visible text since send. The stream
column is (visible − 1) / (DONE − first), and whole-request throughput is
visible / DONE. Hashes show the leading 64 bits of each SHA-256 digest.

Eight checks passed. Only the 32K and 64K cases with a 128-token extension
passed above 30 visible tokens/s including TTFT. The 8K + 128 append spent its
full 768-token budget and failed. It is the first warm result in the five-pair
screen below. All passing replies contained 351–459 visible tokens. The three
512-token extensions finished at 29.49–29.95 visible tokens/s and the 2,048-token
extensions at 22.58–25.28. One observation per cell cannot establish a sustained
rate or a paired speedup.

## 2026-12-17 · P1 · append-only prefix

[Profile D1](prefix-d1-20261217.json) uses a separate 128K context with the
same pinned target and draft. Five short-retrieval pairs agreed on final token
IDs. Reusing 8,192 positions cut median time to first visible text from 19.34 s
to 0.68 s and total time from 20.19 s to 1.51 s. The short answer had 18–22
visible tokens. Draft acceptance histograms varied.

Coding follow-ups measured a descriptive median of 32.12 visible tokens/s
through DONE. **Zero of five pairs qualified** for a speed decision. One
append exhausted the budget and four pairs had different output IDs despite
passing the tests. Cold repeats also differed with identical inputs. In the
installed client, one passing text-only turn reached 31.19 visible tokens/s.
Two successful read-and-code turns reached 24.61 and 23.44. A separate tool
primer invoked the tool early and failed, while the single-turn argument
check passed. Keep the experiment opt-in.

## 2026-12-17 · P4 · reduction controls

[Decode-shaped collectives](reductions-20261217.md) favor retaining the small-message path. Eight-link hardware results are unavailable.

## 2026-12-17 · P0-D · single-client cold controls

The [client and SSE controls](daily-c-20261217.json) ran on profile C. The real two-turn text-only client reached **11.54 visible tokens/s** on the follow-up. Its single text event cannot establish a streaming rate. The SSE fixture used the same underlying coding task with a different chat envelope.

| Rendered positions | First visible s | Stream visible tokens/s | Whole request visible tokens/s | Output checks |
|---:|---:|---:|---:|---|
| 65,664 | 150.60 | 34.57 | 2.20 | Missing assert examples |
| 32,896 | 75.40 | 36.25 | 4.12 | Passed |
| 8,320 | 20.16 | 36.60 | 11.62 | Missing assert examples |

All nine marker checks and twelve independent behavior checks passed. Keep both quality failures and the initial failed client primer. Each length has only one completed stream. The next test isolates reuse of a matching hybrid checkpoint.

## 2026-12-17 · P0-C · near-capacity stream

[Cold profile C](capacity-c-20261217.json) reached DONE and retrieved the marker. Code structure failed and unit execution remained unmeasured. Decode-only SM exceeded 45% while Tensor Core activity and output speed missed their thresholds. Keep this as a partial control and repeat the exact input hash with finer quality diagnostics.

## 2026-12-17 · P1 · prompt publication policy

[AppendOnly](../experiments/session_prefix.py) authorizes a hybrid lookup only for
a strict extension of the last completed rendered input under the same session
nonce and immutable layout. The backend keeps sole ownership of pages, indices,
draft slots and convolution/recurrent state. Only a matching device checkpoint
at one token boundary can become visible after successful release. Stale
tickets, cancellations, edits, truncations and cross-session attempts miss.
An unscoped request is cold and also invalidates the previous publication.

The CPU suite covers the policy, including an edit in the uncheckpointed tail.
Run `python3 -B -m unittest -q test_session_prefix`. Device restore, actual skipped
tokens, speculative rollback, quality and latency require a separate live A/B.
The default launcher is unchanged.

## 2026-12-17 · P0 · baseline registration

The reference tree is `0204b222ce157746e6297d3a71b0eb526e8dde0f`. The [manifest](manifest.json) fixes both checkpoints, software and deployment geometry. The [previous ranges measurement](ranges.json) and [interrupted capacity attempt](near-capacity.json) are historical references. No new result has been inferred from them.

| ID | Hypothesis | Change and control | State |
|---|---|---|---|
| P0-C | The measured runtime can complete the original capacity test | C, 1024 prefill, joined heads, seven links, cold, greedy, no reuse | Stream complete, quality partial |
| P0-D | First-text latency materially affects daily throughput | Compare first-text, last-text and DONE intervals on identical requests | Cold control measured, paired test pending |
| P4-8 | One additional link improves exposed communication time | Seven vs eight lanes with identical workload and placement | Physical test blocked by open pair |

Each entry records the source revision, immutable artifacts, flags, input hash, cache state, timing boundaries, actual lengths, quality checks and failure or retention reason. Do not mix a component timing, a portable-launcher run or a partial stream into a completed deployment series.

# What one client turn costs

## Scope and evidence

These are calculations on three successful, single-client follow-up turns in
[profile D1](prefix-d1-20261217.json), using the [pinned model pair, tokenizer,
template, image and TP16 / EP2 / PP1 execution](manifest.json). OpenCode CLI
2.5.1 ran once per follow-up, after priming an isolated 8K fixture. Each
measurement includes process startup, prefill, any tool cycle and exit.
The numerator includes only the independently counted visible answer. The
7-draft verifier used the static eight-position graph. No thinking tokens were
charged as visible output. Each workload here has one observation. None
qualifies as a five-pair speed test.

## Fixed-work budget

|Follow-up|Visible tokens|Client seconds|Visible tok/s|Rounds|Observed ms/round|Budget for 30|Budget for 40|Budget for 50|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Read then code, client sampling|413|17.619|23.44|117|134.58|101.65|72.24|54.59|
|Code, greedy|345|11.060|31.19|76|133.57|139.36|101.53|78.83|
|Read then code, greedy|419|17.025|24.61|115|133.72|107.13|76.77|58.55|

For each round take the largest CUDA step time over the 16 workers and
average over all rounds. Hold output, number of rounds and residual wall
time fixed. The per-round limit for rate R is the observed mean minus
1,000 × (wall seconds − visible tokens / R) / rounds. The residual includes
clock skew as well as all work outside those step events. The slowest worker
can change across steps. Do not sum nested spans or interpret the residual
as pure client overhead. On the greedy read phase the first rank measured
9.27 ms drafting, 123.39 ms in target verification and 0.30 ms in commit.
Eliminating commit alone cannot bridge the observed gap.

## How much faster must narrower verification be?

The following columns give break-even milliseconds at each hypothetical
draft width, conditional on identical round starts. For accepted count i
and cap c, count 1 + min(i, c) positions. Multiply the observed mean time by
the ratio of capped to uncapped positions. The histograms start at zero
accepted drafts. They count backend work, including tool output. They do
not measure visible client throughput.

|Workload phase|Rendered length|Accepted histogram|0|1|3|5|7|
|---|---:|---|---:|---:|---:|---:|---:|
|Client sampling, read|13,067|4 6 3 1 1 1|53.84|94.21|124.49|134.59|134.59|
|Client sampling, answer|13,164|15 15 16 17 8 7 8 15|32.44|60.06|100.53|122.37|134.58|
|Greedy, code|13,040|8 11 11 11 6 5 7 17|28.84|54.64|93.73|118.01|133.57|
|Greedy, read|13,069|5 7 4 1 1|60.24|103.74|130.51|133.86|133.86|
|Greedy, answer|13,166|14 11 18 11 10 8 7 18|30.52|56.63|96.26|120.17|133.70|

The one additional reported position in each post-tool response stays
outside the acceptance histogram. Only ordinals with a completed step count
toward timings. Each request had one additional draft timing without a
matching step. A live change of width affects subsequent start positions,
draft acceptance and sometimes the emitted sequence. These arithmetic bounds
are useful for choosing tests, and cannot rank live configurations.

## Pinned argument check

The pinned server argument resolver and DSpark runtime resolver ran with
read-only model configuration and no checkpoint tensors. The no-spec
control has neither speculative decoding nor block verification. Draft widths
1, 3, 5 and 7 resolved to 2, 4, 6 and 8 target positions respectively, with
block verification and the Triton draft backend. The test used the daily
131,072-position layout, 1,024-position chunks, TP16 / EP2 / PP1. No
distributed worker started. The next screen is target-only correctness then
five matched, alternating pairs for each challenger, separating read and
answer phases and retaining the whole turn. Check emitted IDs, EOS, tool
arguments, rollback, replay and subsequent state before acting on speed.

Reproduce the calculations with [verify_budget.py](../experiments/verify_budget.py).

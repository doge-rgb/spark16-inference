# Retained tokens and stop decisions

Use the [pinned model pair, tokenizer, template and build](manifest.json).
These checks separate greedy correctness from speed. Neither the new hook
nor the CPU hashes belong in latency comparisons.

## Runtime exercise

Two isolated launches used the pinned SGLang classes SamplingParams, Req
and the stream accumulator. The second included the candidate verification
graph hooks. The input alphabet was synthetic. Output tokens were prescribed.
No sampling, model weights, network or service were involved. Each launch
ran the same 106 paired controls. We compared an accepted block against
delivery through the identical stop condition. Widths were 1, 2, 4, 6 and 8.

|Stop kind|Pairs per launch|
|---|---:|
|EOS, including a reasoning count past the stop|22|
|Other token terminator|42|
|Text spanning two blocks|21|
|Length cap|21|

Both paths retained the same 475 tokens per launch. The longer blocks
contained 306 further tokens which the accumulator correctly omitted.
The checks included the stop position, normalized greedy flag and the
actual stream accumulator output. The code uses the retained length to
cap reasoning accounting in a diagnostic record. It never reclassifies
hidden work as visible text. This does not test model acceptance.

## Audit of the earlier daily experiment

On the [daily profile](prefix-d1-20261217.json), a retrospective check
of 23 trace sets matched 110 request finalizations on all 16 ranks. The
requests include cache tests, a cancellation, two length exits and real
CLI controls. The 18,566 retained positions include non-visible tokens.
Each worker agreed on output digest, retained count, termination class,
cache count and acceptance histogram. Scheduler bursts reconciled to the
retained count. Across requests the retained count minus verification
rounds minus accepted proposals was −4 once, −1 in 21 cases, zero in 58,
and +1 in 30. The old trace lacks the specific stop condition and pre-cut
length, so a cause cannot be assigned to each difference.

The five cold versus warm short pairs had identical retained IDs. None
of the five coding pairs did. Three cold repetitions of one coding input
also produced three different sequences. This leaves a repeatability
question independent of the cache. No historical no-speculation parity
is asserted.

## Prospective controls

Use [the diagnostic module](../experiments/verification_identity.py) to
hash rendered input IDs, retained output IDs including the stop, the stop
decision, delivered text and canonical tool arguments. Recognize a stop
token only when the last retained ID matches and appears in the request's
stop policy. Reject duplicate argument keys. Do not export the tokens,
the matched string, tool arguments or raw output.

Run the no-speculation target at least three times on each identical greedy
input. Repeat with each candidate using the same rendering and output budget.
Check termination, function name, arguments, reasoning, tests, retrieval
and next-turn state. A failed quality check, missing evidence, different
input or length cap is ineligible for strict parity. A first-stage pass
only qualifies a separate five-pair interleaved performance screen.

```sh
python3 -B -m unittest -q test_verification_identity
```

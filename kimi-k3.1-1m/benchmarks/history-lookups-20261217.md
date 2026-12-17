# Can prompt lookup extend the greedy draft?

## Decision

Keep [the causal index](../experiments/history_replay.py) offline. It found
too few dependable continuations on the coding, prose and tool references
to justify an active change. The amount of repetition in JSON also varied
with formatting. No served proposals or acceptance rules changed.

## Causal study

Use the tokenizer and template from the [pinned profile](manifest.json).
The CPU study renders the complete chat, including the assistant terminator.
At every reference position after the first token, give the index the prompt
and only the already observed prefix. Use the longest exact suffix up to 24
tokens from the last eight earlier occurrences of its four-token ending,
preferring the most recent on a tie. Read at most seven tokens from known
history. A hit is a proposed continuation. The next-token and three-token
columns count successful continuations among those hits.

|Task|Boundaries|Hits at 4|Next correct|Hits at 8|Next correct|At least 3 correct at 8|
|---|---:|---:|---:|---:|---:|---:|
|Code with assertions|26,289|4,599|2,844|783|522|270|
|Inventory JSON|1,305|470|360|150|120|80|
|Tool arguments|316|48|33|2|0|0|
|Short retrieval|130|68|53|6|1|0|
|Prose|645|45|30|0|0|0|

Seeds 31 through 35. Coding covers 8,192, 32,768 and 65,536 initial
positions and additions of 128, 512 and 2,048. The other tasks use 8,192
plus 128. Two code implementations and two JSON formats were used. The
same references recur across several prompt lengths. No duplicate
input/reference pair is counted twice. The boundaries overlap. These are
authored reference continuations, with no model execution. They cannot
measure speculative acceptance or changes in client latency.

## Width sensitivity

For the previously recorded 419-visible-token greedy tool turn, there
were 115 completed verification rounds. Suppose each round knew its actual
accepted count in advance. The smallest cap that retains that count and
its bonus would be 2, 4, 6 or 8 in 37, 34, 19 or 25 rounds respectively.

Holding all other time fixed would require 26.59 ms per round to reach
30 visible tokens/s. Repricing only the [expert portion](verification-limits-20261217.md)
with the pooled paired medians from two synthetic studies yields a hypothetical
16.49 ms per round. Using the smallest and largest per-input median savings
at each width gives 7.76 and 22.89 ms. This sensitivity calculation uses
information unavailable before verification and assumes full transfer
of savings. It is neither a measured speedup nor a bound on model speed.

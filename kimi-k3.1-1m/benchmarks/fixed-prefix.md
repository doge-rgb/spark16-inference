# Isolating decoder effects from a fresh prefill

The optional [policy](../experiments/fixed_prefix.py) wraps the
[append-only cache](../experiments/session_prefix.py) in a test process.
Pass a dictionary of explicitly equivalent prefill layouts and a bound on
readers. A 128-bit random, per-experiment value distinguishes one fill
from unrelated requests. Members of the same comparison see only a
read-only checkpoint at the approved page boundary. Another layout,
a changed prefix, a cancelled reader, an actual miss, eviction without a
complete restored state or a flush invalidates the chain. There is no
additional page pin or reference count.

The serving adapter must deny insertion when a ticket is read-only,
copy recurrent state before advancing and release each private suffix.
Every reader needs the same restored count on every rank, a completed
copy, no publication and the same rendered prompt. Include the first
cold fill separately. A reader trial helps explain differences between
decoder graphs. Daily timing still requires independent cold primers and
append trials. Never use one shared prompt checkpoint to compare prefill
layouts.

Run `python3 -B -m unittest -q test_fixed_prefix` for the standalone checks.
The tests cover the state machine with simulated positions. They do not
allocate KV pages or run inference. No launcher defaults are changed.

## Two fields in the native key

A first integration attempt was **partial**. The policy expected a full
prefix, yet the first pair restored zero positions. The storage backend
compares its salt as well as the namespace. The fill and read commands
use different incoming salts, even when both commands refer to the same
experiment. No timing from that pair qualifies as a hit.

The [native salt adapter](../experiments/native_prefix.py) runs immediately
after admission, before the first lookup. Use the admitted ticket namespace
as the backend extra key and call `native_cache_salt(ticket, incoming_salt)`
for its salt. Retain the original request identity at the API boundary.
Rejected readers keep a separate namespace and their original salt.
The adapter is only for the bounded, text-only diagnostic. Test with
`python3 -B -m unittest -q test_native_prefix test_fixed_prefix`.
A passing key comparison alone cannot demonstrate GPU cache reuse.

# Single-warp chain verification on SM121

## Result boundary

One isolated GB10, synthetic inputs, six local heads, K=V=128, 69 independent
layers, one sequence, seven proposed positions plus one bonus position,
Triton KDA and a 16-position ReplaySSM ring. The [pinned SGLang build and
image](manifest.json) ran its real target verification method and one batched
commit across all layers. A test backend supplied state and layer tensors
directly. No checkpoint, tool client, communication or model forward was
involved. The [opt-in adapter](../experiments/chain_verify.py) binds only
the pinned implementation. Its single-warp dispatch uses a four-value tile,
BF16 activations, FP32 convolution and recurrence, and the original safe gate.
Everything outside the supported chain keeps the original dispatch.

|Control, newest first|Verify ms, stock / candidate|Commit ms, stock / candidate|Combined ms, stock / candidate|Paired savings ms|Faster pairs|
|---|---:|---:|---:|---:|---:|
|Generated startup hooks, seed 492|1.618 / 1.131|0.249 / 0.246|1.870 / 1.382|0.490|16/16|
|Wide projection view, distinct ring, seed 481|1.620 / 1.123|0.243 / 0.245|1.868 / 1.371|0.496|16/16|
|Contiguous projection, slot ring, seed 480|1.617 / 1.130|0.246 / 0.243|1.865 / 1.376|0.488|16/16|

Each entry is the median of 16 interleaved samples. A sample averages ten
timed CUDA graph replays after three warmups. Each replay uses an untimed
reset to the same starting state. Accepted lengths cycle from one to eight.
The combined event spans both graphs. The median of within-pair differences
is computed separately. The startup-hook test exercises the bound verifier
and graph scopes using the same process bootstrap as the experimental worker.
Construction of a real serving worker and multi-rank capture remain untested.

## Numerical checks

* Each control captured 69 distinct candidate layers and zero candidate calls
  in the reference graph. Each ran 32 additional state comparisons, resetting
  every fourth round and including alternate tracked checkpoints. Output,
  convolution windows, committed convolution and recurrent tensors, raw keys
  and values, gates and beta had zero unequal bytes.
* For every accepted length 1 through 7, perturb only the rejected suffix.
  Accepted outputs and committed state matched the unperturbed case on both
  paths. This covers synthetic state rollback, without checking model token IDs.
* Repeating a single hot layer is a separate control. At width eight, two
  warps changed four output bytes and four warps changed five. Reject both.
  Early overlapping-window controls used a layout the pinned KDA pool excludes.
  All figures above use dense independent windows.

At approximately 0.49 ms per round this cannot close the
[client budget gap](verify-cost-20261217.md) alone. Compare the same
canonical selection graph with and without this one change. Require capture
evidence, accepted IDs, EOS, subsequent state and matched complete client
turns on all workers. No default change.

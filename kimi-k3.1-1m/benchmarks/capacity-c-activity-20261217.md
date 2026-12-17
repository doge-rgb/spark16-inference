# What did the GPUs do during a cold, near-full request?

This is a second analysis of [the original profile C run](capacity-c-20261217.json).
The [manifest](manifest.json) pins both model revisions, serving image and
runtime. One client sent 1,045,504 rendered positions with a 3,072-token
budget, an empty prefix cache, greedy decoding and reasoning disabled.
The response ended naturally. Retrieval passed and code validation failed.

| Phase | Complete grid points | SM active | Tensor active | Warp occupancy | Instruction rate vs peak |
|---|---:|---:|---:|---:|---:|
| Decode | 11/11 | 51.32% | 4.53% | 8.77% | 5.74% |
| Prompt processing | 486/494 | 37.17% | 6.92% | 11.60% | 4.49% |
| Request | 499/508 | 37.53% | 6.86% | 11.53% | 4.53% |

Use five-second grid points at least eleven seconds into each phase.
Retain a point only when all sixteen cards report, each with at least
90% coverage and samples at most six seconds old. Give cards and retained
points equal weight. Prompt processing and whole-request windows are
partial. The short decode window needs independent repeats.

During decode, 9 of 16 per-card SM averages exceeded 50%, 13 exceeded
45%, and no card reached 15% Tensor activity. Ranges across cards were
33.40–59.58% SM and 2.97–5.58% Tensor. During prompt processing they
were 33.92–39.33% SM and 6.03–7.83% Tensor.

The CUPTI measurements are normalized over elapsed cycles. An active
SM may have a resident warp waiting on a memory transaction. Warp
occupancy, instruction rate and tensor-pipe activity measure different
things. None of these alone identifies a limiting resource. See the
[NVIDIA metric descriptions](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html).

Waiting for the first text accounted for 97.34% of the cold request.
Halving the following generation phase would save about 34 seconds.
At the observed yield of 1,719 visible tokens in 388 rounds, the
amortized time budgets for 30 and 40 visible tokens/s are about 148
and 111 ms per round respectively. The original average was 175 ms.
These budgets include the first visible token. The measured streaming
rate excludes it. Test prompt processing and generation separately,
then check correctness and send-through-DONE speed together.

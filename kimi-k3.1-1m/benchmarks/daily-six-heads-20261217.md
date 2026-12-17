# Local attention on a replicated daily cache

**Scope** · These are experimental results on a partitioned runtime. The
[manifest](manifest.json) pins the model, draft, tokenizer, template and image.
Target revision `85018f0b8b8724ae033e283a58e4562b7b6e2584`,
draft revision `50f5a10c9385fb9a225c534dda8f7a1f5ae87110`,
SGLang `a8ac86595c72cdd2f340a986020bdad69a06b65e`,
image `lmsysorg/sglang@sha256:56e4024e21c35266192fd4c3313f39960156fcee1bee6aa8aab293e65131d838`.
Runtime SHA-256 `441a7502f8b60b6af15f6725910d5939992193e61dab2a57c12e47396785f998`.

Use one sequence, TP16, EP2, PP1, two eight-device groups with seven direct
links, 131,072 context, 131,200 cache positions, eight recurrent slots and
a 1,024-position prefill chunk. Keep the original quantization, top-k and
DSpark 7+1. Each GPU stores all 24 latent attention layers. Use canonical
index order and stable expert routing during prefill on both sides. This
memory layout is limited to the daily pool. The portable launcher and
the [full-window test](capacity-c-activity-20261217.md) are separate runs.

## Application and length checks

SSE rates use independent visible text token counts. Streaming excludes the
first token, from its arrival to DONE. End-to-end includes the first token
and all time from send to DONE. Each cold primer requests a short
acknowledgment. The follow-up extends it by 128 positions for a synthetic
code repair. All expected release markers and code tests passed. Each row
in the next table is a single run.

| Restored positions | Cold first text, s | Follow-up first text, s | Visible tokens | Streaming tok/s | End-to-end tok/s |
|---:|---:|---:|---:|---:|---:|
| 65,536 | 129.60 | 0.861 | 382 | 32.35 | 30.23 |
| 32,768 | 64.48 | 0.858 | 382 | 33.87 | 31.55 |

The OpenCode CLI trials timed process launch through exit for the complete
follow-up, with greedy generation, reasoning disabled and the real CLI
template. The 8,192-position synthetic fixture grew to about 13K positions
with client context. The coding-only run returned 345 visible tokens in
10.306 s, or **33.48 tok/s**. Reading one file before coding took 14.020 s
for 359 visible tokens, or **25.61 tok/s**. This included 17 verification
rounds for the tool invocation and 77 for the answer. The tool stage
contributed no visible text tokens. Both tasks passed once. The agent
target remains open.

## Factor screens

Each comparison used five pairs in AB BA AB BA AB order. Every arm built
an independent cold 8,192-position primer and then extended it by 128
positions. One deterministic input, greedy sampling, reasoning disabled,
768 output budget. All 20 coding replies had 394 visible tokens, 84
verification rounds and matching generated ID digests and stop reasons.
These are repetitions of one example. Each table entry is a median.
The step column takes the slowest device per step and then the per-request
median. The two controls were collected separately.

| Change | Heads per prefill / verification invocation | Cold first text, s | Follow-up first text, s | Streaming tok/s | End-to-end tok/s | Step ms |
|---|---|---:|---:|---:|---:|---:|
| Local prefill | 6 / 48 | 16.10 | 0.651 | 34.22 | 32.46 | 134.88 |
| Control | 48 / 48 | 19.02 | 0.712 | 33.98 | 31.87 | 134.71 |
| Local verification | 6 / 6 | 16.17 | 0.664 | 36.04 | 34.12 | 128.51 |
| Control | 6 / 48 | 15.88 | 0.680 | 33.86 | 32.05 | 134.99 |

The prefill change improved cold first text in all five pairs. The
verification change improved follow-up throughput in all five pairs,
with a median ratio of 1.0666. The largest client text gap in that arm
was 600 ms. The corresponding scheduler's largest burst gap was 181 ms.
The two boundaries cover different parts of the path. In separate
non-timing checks, 16 devices agreed on replicated cache contents within
their groups and on snapshot restoration. An attempted shared read-only
diagnostic missed the stored prefix. Its timing is excluded.

## Activity

The 64K and 32K cold prefill windows had 22/23 and 11/11 valid simultaneous
five-second samples after an eleven-second guard. Their mean SM/Tensor
percentages were 45.41/8.30 and 43.34/7.95. Only one complete decode tick
was available for 64K and none for 32K. The short-window results cannot
establish either sustained decode utilization threshold.

A separate exploratory prefill comparison used real scrape timestamps,
a 7.5-second guard, complete matched device/arm pairs and equal device
weight. Each of 80 device-pairs had valid prefill samples. SM rose from
37.47% to 43.47%, Tensor from 6.70% to 7.97%, with a mean clock change
under 2 MHz. The corresponding comparison of local verification had
only 44 of 80 matched device-pairs during streaming. No fleet decode
activity claim is made from it.

## Synthetic rendered input digests

| Positions before append | Primer SHA-256 | Follow-up SHA-256 |
|---|---|---|
| 65536 | `5f968a95bacc432efd363cdea77cdf2f8f9a86921f46777175b0137db31a4a85` | `f7c454131a332533ccc262fe8f5f7a607d12d33975d340a01b3cc3fa7207c548` |
| 32768 | `ed64bd9e4aa58e0691acce0688f1c020cfd2afacd79b08d27d6e20db4c3ef3d3` | `b0dee2c3a269b0108ece2dfc2454a1ce70a0b0d54d21b29b473cb6e561fc096c` |
| 8192 | `73d6327996c1b19688e7a0044a7522aaf5409528cb7189669850f7b0875d53bb` | `14ef0f2ca31475b08a670ebfc7bcbdc885dc1a4576f4b04c3cab95a35ff74062` |

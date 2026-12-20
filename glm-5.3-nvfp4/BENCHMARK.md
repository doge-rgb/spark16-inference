# GLM 5.3 UNCENSORED NVFP4 · 2026-12-20 UTC

## Deployment

- 753B checkpoint `dealignai/GLM-5.3-UNCENSORED-NVFP4` at `409ddf484d16cb7b13d390e8b30942890164d5af`.
- Custom SGLang based on `a8ac86595c72cdd2f340a986020bdad69a06b65e`, FlashInfer 0.7.4 and NCCL 2.31.2. The two deployed image digests are `sha256:16bef2335490765c8666db23403d7d588c4425ab1bd6993e6a31e662e57ccc9b` and `sha256:81c72045a57882e15b0117138b60c453f090e8c6ee67434732d701d27c84acba`. [Machine-readable results](measurements.json) give the runtime SHA-256 for each row group.
- 16 GB10 GPUs, TP16, PP1, 16 request slots, chunked prefill of 1,024, FP8 E4M3 KV, 1,048,576 configured positions with 4,096 extra pool positions. R78 uses [EP8 with two-way expert slicing](README.md). R75 uses EP16. Both use three prediction steps. R3 is an earlier EP16 baseline without prediction and includes other runtime differences.
- One synchronized arrival per client, no replacement requests. Each request has 8,192 input and 256 committed output tokens, high reasoning, temperature zero, seed 41, independent cold cache keys. The workload uses synthetic logs and language, code and reasoning tasks. The runtime was warm. Each row is one observation.

## Results

All rates are tokens/s. TTFT is the mean in seconds. Committed tokens include reasoning and visible output. Unverified drafts are excluded.

| Profile | Clients | Prefill total | TTFT | Common decode total | Common per client | Full stream mean | End-to-end total |
|---|---:|---:|---:|---:|---:|---:|---:|
| R78 | 8 | 618.59 | 60.26 | 140.81 | 17.60 | 6.38 | 16.89 |
| R78 | 4 | 723.78 | 28.91 | 98.67 | 24.67 | 12.69 | 18.35 |
| R78 | 1 | 1015.54 | 8.11 | 40.19 | 40.19 | 40.19 | 17.71 |
| R75 | 8 | 680.78 | 53.56 | 128.53 | 16.07 | 6.43 | 18.03 |
| R75 | 4 | 885.23 | 23.00 | 88.11 | 22.03 | 12.29 | 20.94 |
| R75 | 1 | 1183.79 | 6.99 | 36.13 | 36.13 | 36.13 | 18.22 |
| R3 | 1 | 893.73 | 9.21 | 15.52 | 15.52 | 15.52 | 9.98 |

Prefill divides total input by the server interval from earliest forward entry through last prefill completion. TTFT runs from request send to first nonempty packet. Full stream rate excludes the first packet and includes all subsequent gaps through the last nonempty packet. Common decode counts increments after the latest first packet through the earliest last packet, with at least two seconds and 32 increments in tokens per client. End-to-end covers first send to last completion. Tokenization, connection setup and desktop tool execution are outside the timing boundary.

## Interpretation and limits

Single-stream decode improved 11.2% over R75. Both runs took 99 verification rounds. The slower prefill reduced end-to-end throughput on this short output. At eight clients, the longest R78 inter-packet gap was 92.51 seconds. Common decode alone overstates the interactive rate.

Output digests differed. On 12,285 fixed next-token targets, mean negative log likelihood was 2.74161 on R78 and 2.80332 on R75. Mean absolute paired difference was 0.65358 and maximum absolute difference was 14.40728. Two R78 scoring runs agreed. Quality equivalence remains unverified.

The R75 near-capacity trial requested 1,048,316 input positions, 256 output positions and four reserved positions. The thermal guard stopped prefill. The last recorded progress was 589,824 positions. There is no decode rate for that trial and no full-window result for R78.

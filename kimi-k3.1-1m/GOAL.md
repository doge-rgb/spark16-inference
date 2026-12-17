# Single-session Kimi K3.1 Pro on 16 GB10 GPUs

## What counts as success

1. **Daily use.** On representative coding and agent follow-ups, reach at least 30 visible tokens/s from the client sending the request through SSE completion, with 40–50 tokens/s streaming as a working target. Report separate cold and append results at 8K, 32K and 64K. Include short replies, time to first visible text, last text, DONE, p50/p95/max text gaps and CLI rendering time where measured. Separate reasoning, tools and accepted output. Count all waiting time. An SSE chunk can contain multiple tokens.
2. **Long context.** At 256K, 512K and near capacity, measure decode and check retrieval at multiple depths and code correctness. Track the original >30 tokens/s decode target separately.
3. **Capacity.** Finish the original cold 1,045,504-input request with a 3,072-token output budget and confirm usage, SSE DONE and the retrieval/code checks. A budget is not a generated length. Record any failure with its last observed phase.
4. **Efficiency.** Report SM activity above 45% and Tensor Core activity above 15% as separate goals. Show coverage and phase boundaries. Exclude mixed windows from decode-only claims.

## Controls

Use the [pinned manifest](benchmarks/manifest.json), the same tokenizer, template, target, draft, precision and one client. Start with B/C on the measured partitioned runtime, TP16/EP2/PP1, seven direct links and two switch groups. Identify the exact runtime, image, layout and sample hashes for each run. Portable and site-specific runs belong to separate series. No production rollout, weight edits or network tuning.

Run the replay with reasoning disabled first, then exercise the actual agent path separately. Use synthetic or scrubbed workloads and keep input/output text out of the ledger. Group by actual visible length. For a timing decision require at least five matched pairs per comparison with alternating order, equivalent correctness and cache state, followed by tail validation. Report failed and partial runs. Discard unproven defaults.

## Experiment order

- **P0** Freeze the live runtime and measure the client, server and slowest rank separately. Attribute scheduler, tokenization, draft, verify, replay, linear attention, DSA index, owner MLA, MoE and communication without serializing the hot path. Record HCA bytes/retries, allocator peaks, OS memory, swap, clocks and power. Keep the long cold run independent.
- **P1** Try a versioned single-session append checkpoint. Restore owner pages, index pages, recurrent and convolution state and the draft at the same accepted boundary. Reject unsafe matches, test edit/truncate/cancel/evict/rebuild and ensure isolation. Measure skipped tokens and restore cost at +128/+512/+2048. Keep daily and 1M configurations distinct.
- **P2** Isolate 512/1024/2048/4096 prefill chunks, split-index use, and joined vs separate head layouts. Require page/top-k equivalence and stable graph addresses. Retain eager fallback. Track progress and marginal speed by input position.
- **P3** Compare no draft and 1/3/5/7 candidates with target-greedy checks, stop and tool correctness, accepted-length histograms, replay cost and effective visible output per round. Test exact striped index only with verified stream-ordered transport and long-context crossover.
- **P4** Optimize the measured bottleneck one change at a time. Check owner exchange, small collectives, striping and overlap before changing kernels. Validate rank alignment, GPU execution and rollback. Physical eight-pair tests require the eighth link and a separate A/B.

See the [experiment ledger](benchmarks/experiments.md). Only completed, quality-checked full requests count toward acceptance.

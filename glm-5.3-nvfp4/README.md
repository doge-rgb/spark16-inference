# GLM 5.3 NVFP4 on 16 GB10 GPUs

[Measured profiles and limits](BENCHMARK.md) · [Aggregate data](measurements.json)

This directory provides a portable placement planner and a stream counter. The GPU measurements come from a custom SGLang deployment. The code here runs offline and does not reproduce the full serving stack or its performance.

## Split each expert across two ranks

The checkpoint has 256 routed experts with a 2,048-wide intermediate projection. With TP16 and EP8, adjacent logical ranks own the same 32 expert IDs. Each rank computes 1,024 intermediate channels. The EP16 control gives each rank 16 complete experts. Both layouts have the same number of routed weight elements per rank. A decode pass can distribute the work of a selected expert across two GPUs. Prefill can pay extra for the larger set of local experts and smaller matrix operations.

1. Use the logical TP rank for placement. Map each global routed ID to a local index on both owners and ignore it on other ranks.
2. Split gate and up rows separately before fusion. Select the matching down-projection columns. Account for two NVFP4 weights per byte and 16 weights per block scale. Keep scalar scales intact.
3. Apply the same logical split to the BF16 prediction layer. Do the slicing before any backend-specific packing or permutation.
4. Both halves must see identical routing decisions. Sum the contributions across TP exactly once. Avoid an extra average or a second reduction of a shared term.

Run with Python 3.10 or newer. Each invocation checks coverage of all experts and projection intervals before printing the 16 logical assignments.

```sh
python3 -B expert_layout.py --ep 8
python3 -B expert_layout.py --ep 16
```

For a tensor with the unsharded per-expert checkpoint shape, call `placement(rank, ep).select(tensor, projection, component)`. The planner expects separate gate, up and down tensors in stored orientation. It rejects mismatched shapes. The returned view may require a contiguous copy before packing. The audit checks indexing only. It cannot certify routing, numerical parity, correct reductions or sufficient device memory.

## Count committed tokens

Pass a list of `(send_time, [(arrival_time, cumulative_committed_count), ...])` to [measure](stream_metrics.py). Use seconds from a shared monotonic clock, completed streams and nonempty packets. The result includes TTFT, complete stream rates, the longest packet gap and rates during simultaneous decode. A missing valid overlap returns `None`. Server prefill and client completion times require separate instrumentation.

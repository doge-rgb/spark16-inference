# DeepSeek V4.1 Flash 1214 NVFP4 on 16 GB10 GPUs

[Measured profiles and limits](BENCHMARK.md) · [Aggregate data](measurements.json) · [Placement planner](layout_planner.py) · [RoCEv2 collectives](exchange.cu) · [6-gram drafter](sam_drafter.cpp) · [SM121 patches](sglang_sm121_patches.py)

This directory provides a host-independent sharding planner, offline layout verification tests, and the sanitized C++/CUDA and Python runtime modifications used to serve **`Xylolabs/DeepSeek-V4.1-Flash-1214-Uncensored-NVFP4`** across 16 NVIDIA GB10 (`sm_121a`, 128 GB unified memory) GPUs connected by two 8-port 200 GbE switches and **eight** direct 200 GbE cross-island links.

## Architecture and code modifications

1. **Full 8-lane bipartite RoCEv2 `libibverbs` RC collectives & fused `wo_a` ([exchange.cu](exchange.cu))**:
   - Replaces 16-hop Ring NCCL on small decode/verify shapes (`1 <= M <= 64`) with CUDA-graph-captured `libibverbs` RC operations over two 8-port 200 GbE switches plus all 8 direct cross-island 200 GbE links (`C16_DIRECT_LANES = 8`).
   - `mode == 1` (`SCATTER -> PAIR -> COLLECT`): zero-copy in-place FP32-accumulated 16-rank tree AllReduce hooked onto both `comm.all_reduce` and `comm.outplace_all_reduce` for `tp_group` and `moe_ep_group`.
   - `mode == 3` (`PAIR_AG16 -> GATHER`): 2-hop 16-rank stacked AllGather with negotiated ConnectX-7 `IBV_SEND_INLINE` (`<= 288 B` BlueFlame WQEs), accelerating `NcclVocabGather` for DSpark speculative verification and Markov draft sampling.
   - `c16_pair_wo_a`: fuses 2-rank intra-switch `PAIR_LOCAL` exchange with a warp-coalesced SM121 BF16 `[512, 4096]` `wo_a` projection for `1 <= M <= 8`, eliminating `unpack_pair_interleaved`, the `[M, 4096]` HBM round-trip, and cuBLAS dispatch overhead.
2. **Paired `TP=16, EP=8 (MoE-TP=2)` + block-32 E8M0 shared-expert sharding + GPU-resident Engram ([layout_planner.py](layout_planner.py))**:
   - Every intra-switch sibling pair `{2g, 2g + 1}` co-owns 48 of the 384 routed experts, splitting the 1,152-wide expert intermediate dimension into 576 channels per GPU (`flashinfer_cutlass` NVFP4 MoE).
   - Shared experts (`intermediate_size = 2,304`) are zero-padded at load time to `2,560` (`160` channels/GPU, a multiple of 32 for block-32 E8M0 scale tensors), enabling 16-way TP sharding across all 40 backbone + 3 DSpark layers.
   - All 104.8 GB of MXFP4 Engram tables (layers 1, 14, 27) are column-sharded 16-way (`320` of `5,120` dims = ~6.55 GB/GPU) and kept 100% GPU-resident.
3. **SM121 native `H=4` / `PBS=256` Sparse-MLA & `TP=16` sharded `DenseBlocksBackend` ([sglang_sm121_patches.py](sglang_sm121_patches.py))**:
   - Unlocks native `num_heads = 4` FlashInfer SM120/SM121 decode (`(num_heads, 1) in _DECODE_DSV4_DISPATCH`), eliminating 64-head query padding (`16x` wasted width) across all 43 layers.
   - Bypasses `_split_kv_pages_to_64` when FlashInfer derives `page_block_size = 256` directly from 16-byte-aligned NHD footer-scale KV metadata (`10.64x-11.81x` faster `B=6` verify on GB10, bitwise identical).
   - Fixes `TP=16` (`H=4 < 8`) SM120 FP8 Sparse-MLA prefill by zero-padding queries to 8 heads and slicing `[:4]`, and fixes Split-K scratch allocation (`_decode_scratch_heads(4) = 16`) with a stream-keyed LRU cache.
   - Extends `DenseBlocksBackend` (layers 20, 24, 28, 32, 36) with `TP=16` query-row sharding (`inputs.row_shard`) and `fast_block_topk=True` (`280.7x` publish microbenchmark speedup on GB10), enabling sustained `>4,175 tok/s` prefill all the way to `1,032,193` tokens.
   - Adds K-sharded `[1024, 2048]` `wo_a` intra-switch `ReduceScatter` (`4x` fewer prefill network bytes for `M > 64`) and zero-copy in-place 8-lane hierarchical prefill AllReduce (`~6.91 GB` LPDDR5X traffic saved per 4K chunk).
4. **SM121 `b12x` MXFP8 + FP8 DSpark6 + sharded accept + O(1) circular 6-gram drafter ([sam_drafter.cpp](sam_drafter.cpp))**:
   - Routes dense MXFP8 projections through SM121 `b12x` CUTLASS kernels, enables native Blackwell `torch._scaled_mm` FP8 DSpark `lm_head` + shard-local sampling accept, and layers a bounded O(1) 32,768-token circular 6-gram continuation index with a 16-slot pinned ring and zero-D2H-sync device `torch.where` anchor validation.

## Offline verification

Run with Python 3.10 or newer:

```sh
python3 -B layout_planner.py --ep 8 --lanes 8
python3 -B -m unittest discover -q
```

The offline planner verifies disjoint coverage of all 64 query heads, 384 x 1,152 routed expert channels, 2,560 block-32-aligned shared-expert channels, 5,120 Engram embedding columns, intra-switch `{2g, 2g + 1}` sibling placement, and cross-island direct link symmetry. Checkpoints, credentials, and private site inventories remain outside this repository.

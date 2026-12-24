# GLM-5.4-Uncensored MXFP8 on 16 GB10 GPUs

[Measured profiles and limits](BENCHMARK.md) · [Aggregate data](measurements.json) · [Placement planner](layout_planner.py) · [RoCEv2 collectives](exchange.cu) · [6-gram drafter](sam_drafter.cpp) · [SM121 patches](sglang_sm121_patches.py)

This directory provides a host-independent sharding planner, offline layout verification tests, and the sanitized C++/CUDA and Python runtime modifications used to serve **`OpenUncensored/GLM-5.4-Uncensored`** (`8d1876f7d50a1fd6bc989d3e51c818c6f7ce47e1`, `GlmLoopForConditionalGeneration`, 78 physical backbone layers + 1 NextN MTP layer 78, 2-cycle LoopLM region `26..53` -> **106 effective transformer slots**: 78 full Sparse-MLA + 28 dual-bank `loop_swa_window = 128` sliding-window slots, 21 backbone + 1 NextN 64-head FP8 DSA indexers with `index_topk = 2048`, 256 routed MXFP8 experts `top_k = 8, moe_intermediate_size = 2048`, native `1,048,576` 1M context, thinking enabled by default) across 16 NVIDIA GB10 (`sm_121a`, 128 GB unified LPDDR5X) GPUs connected by two 8-port 200 GbE switches and **eight** symmetrical 200 GbE direct cross-island links.

## Architecture and code modifications

1. **SM12x `b12x` dense MXFP8 linear dispatch ([sglang_sm121_patches.py](sglang_sm121_patches.py), upstream [`sglang#61075`](https://github.com/sgl-project/sglang/pull/61075))**:
   - Native ModelOpt `MIXED_PRECISION` (`MXFP8`: `e4m3fn` weights + `[1, 32]` `UE8M0` power-of-two block scales) checkpoints enter `dispatch_w8a8_mxfp8_linear()`, which previously routed `FLASHINFER_CUTLASS` on SM120/SM121 unconditionally to `backend="cutlass"` (`47.25 ms/step` across 106 effective layers inside decode CUDA Graphs).
   - Routing `dispatch_w8a8_mxfp8_linear()` to FlashInfer's small-`M` `b12x` CuTe-DSL kernel (`pin_tactic=True` whenever `K % 128 == 0`, preserving `--fp8-gemm-backend flashinfer_cutlass` as an explicit escape hatch) reduces 106-layer dense MXFP8 time to **`7.20 ms/step` (`6.56x` speedup, `cos = 0.99964` vs BF16 reference)**.
2. **SM121 DeepGEMM masked grouped GEMM for decode & NextN MTP verification ([sglang_sm121_patches.py](sglang_sm121_patches.py))**:
   - Under `TP=16, EP=8 (MoE-TP=2)`, each rank holds `E_local = 32` of the 256 routed experts with `D = 1,024` intermediate channels (`D // 8 = 128 >= E_local = 32`).
   - Unlocks rank-uniform, CUDA-Graph-captured `fp8_m_grouped_gemm_nt_masked` on SM121 for `0 < num_rows <= 64` (covering `bs = 1..8` even with 6-token `NextN MTP-5` verification, `8 * 6 = 48 <= 64`; `96.9 us` warm / `153.3 us` cold at `M = 1`, `cos = 0.999000` vs BF16) while preserving compact `CONTIG` grouped GEMM for `num_rows > 64` chunked prefill up to `1,048,576` tokens.
3. **Full 8-lane bipartite RoCEv2 `libibverbs` RC collectives, 1-hop `Hybrid LoopLM OwnerCache`, and 2-hop `PAIR_AG16` ([exchange.cu](exchange.cu), [layout_planner.py](layout_planner.py))**:
   - Replaces 16-hop Ring NCCL on small decode/verify shapes with CUDA-Graph-captured `libibverbs` RC operations across two 8-port 200 GbE switches and all 8 direct cross-island 200 GbE links (`C16_DIRECT_LANES = 8`).
   - `mode == 1` (`SCATTER -> PAIR -> COLLECT`): zero-copy in-place FP32-accumulated 16-rank tree AllReduce (`6,144`-wide hidden states).
   - `mode == 4` (`OWNER_SCATTER`) & `mode == 5` (`OWNER_GATHER`): 1-hop intra-switch RDMA WRITE collectives for `Hybrid LoopLM OwnerCache (H = 32)`, where each island slot `pos in 0..7` stores only `phys_layer % 8 == pos` (`F <= 10` full `656 B` FP8 latent banks + `W <= 4` co-owned Cycle-1 `128`-window SWA banks + `21` replicated `132 B` FP8 DSA `index_k` banks = **`8.68 GiB`/GPU** for **`1,049,600` physical KV tokens**, saving **43.7 GiB/GPU** vs replicated `TP=16` KV).
   - `mode == 6` (`ALLGATHER_16_COLS_DIRECT`) & `mode == 3` (`PAIR_AG16`): 2-hop 16-rank direct-column and stacked AllGather hooked onto both `MultimemAllGatherer` (`LogitsProcessor`) and `NcclVocabGather`, with negotiated ConnectX-7 `IBV_SEND_INLINE` (`<= 288 B` BlueFlame WQEs).
   - Large prefill collectives route through zero-copy 8-lane hierarchical collectives (`local.reduce_scatter -> link.all_reduce -> local.all_gather`, cutting cross-island prefill traffic **15x**) while all eager collectives (`_all_reduce_in_place`, `_all_gather_into_tensor`, `_reduce_scatter_tensor`, `broadcast`, `Sampler` `MIN`) execute on `pynccl_comm` so lazy `ProcessGroupNCCL` (`+2.8-4.4 GiB`/GPU leak) never instantiates.
4. **SM121 `< 128 KiB` packed-FP8 LoopLM dual-bank sparse decode, `22/22` `TP=16` DSA Indexer sharding, and lossless `NextN MTP-5` ([sglang_sm121_patches.py](sglang_sm121_patches.py))**:
   - Adapts packed-FP8 (`656 B`) dual-bank LoopLM Triton sparse decode (`BLOCK_K = 32`, `block_h <= 32`, `num_stages = 3`) to fit GB10's `101,376 B` (99 KiB) opt-in shared-memory ceiling (`28.7 us` at `H = 4`, `43.0 us` at `H = 32`).
   - Shards prefill MQA-logits and Top-K rows 16-way across `TP=16` (`tp_split_min_rows = 64`) on all 22 DSA Indexers (21 backbone + 1 NextN draft layer 78) and caps per-rank FP32 MQA-logits scratch at `256 MiB` (`64` rows at `1M` context) to prevent unified-memory `NVRM` contiguous-page exhaustion.
   - Scales lossless multi-step `NextN` speculative decoding from `MTP-3` (`4` draft tokens) to `MTP-5` (`6` draft tokens, `derived_mean_accept_len = 4.331 / 6.0`), empirically outperforming both `MTP-3`, `MTP-4`, and `MTP-3 + 6-gram SAM` ([sam_drafter.cpp](sam_drafter.cpp)).

## Offline verification

Run with Python 3.10 or newer:

```sh
python3 -B layout_planner.py --ep 8 --lanes 8
python3 -B -m unittest discover -q
```

The offline planner verifies disjoint coverage of all 64 query heads (`H_local = 4`), 106 effective LoopLM slots (`78` full + `28` Cycle-1 SWA co-owned by physical layer `phys % 8 == pos`), 256 × 2,048 routed MXFP8 expert channels, intra-switch `{2g, 2g + 1}` sibling placement, and 8-link vs 7-link cross-island direct link symmetry. Checkpoints, credentials, and private site inventories remain outside this repository.

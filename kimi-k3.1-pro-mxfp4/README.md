# Kimi K3.1 Pro DERISKED v2 MXFP4 on 16 GB10 GPUs

[Measured profiles and limits](BENCHMARK.md) · [Aggregate data](measurements.json) · [Placement planner](layout_planner.py) · [RoCEv2 collectives](exchange.cu) · [6-gram drafter](sam_drafter.cpp) · [SM121 patches](sglang_sm121_patches.py)

This directory provides a host-independent sharding planner, offline layout verification tests, and the sanitized C++/CUDA and Python runtime modifications used to serve **`Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2`** (93 layers: 24 Sparse-MLA + 69 KDA linear attention, 92 Latent-MoE layers with 896 routed experts, 1,454 GiB MXFP4 + BF16 checkpoint) paired with **`Inferact/Kimi-K3.1-Pro-DSpark`** across 16 NVIDIA GB10 (`sm_121a`, 128 GB unified memory) GPUs connected by two 8-port 200 GbE switches and **eight** direct 200 GbE cross-island links.

## Architecture and code modifications

1. **Full 8-lane bipartite RoCEv2 `libibverbs` RC collectives & 1-hop `OwnerCache` verbs ([exchange.cu](exchange.cu))**:
   - Replaces 16-hop Ring NCCL on small decode/verify shapes with CUDA-graph-captured `libibverbs` RC operations over two 8-port 200 GbE switches plus all 8 direct cross-island 200 GbE links (`C16_DIRECT_LANES = 8`, `CAP = 512 KiB/stripe` = `4 MiB` AllReduce).
   - `mode == 1` (`SCATTER -> PAIR -> COLLECT`): zero-copy in-place FP32-accumulated 16-rank tree AllReduce hooked onto both `comm.all_reduce` and `comm.outplace_all_reduce` for `tp_group` across 1D/2D/3D contiguous BF16 reductions (`numel % 3584 == 0`: `3,584`, `7,168`, and fused `[latent(3584) | shared(7168)]` `10,752`).
   - `mode == 4` (`OWNER_SCATTER`, slot `7`) & `mode == 5` (`OWNER_GATHER`, slot `8`): 1-hop intra-switch RDMA WRITE collectives for 8-GPU `OwnerCache` (`H = 48`), unpacking `[M, 6, 576] -> [M, 48, 576]` directly on the layer owner with 0 scratch on non-owners and performing in-kernel `[M, 48, 512] -> [8, M, 6, 512]` transpose before scattering (`-87.5%` OwnerCache switch RDMA traffic vs 8-rank NCCL Ring `all_gather + reduce_scatter`).
   - `mode == 6` (`ALLGATHER_16_COLS_DIRECT`) & `mode == 3` (`PAIR_AG16`): 2-hop 16-rank column and stacked AllGather with optional in-kernel column crop (e.g. `136 -> 132` BF16 cols for `MLA qkv_a`) and negotiated ConnectX-7 `IBV_SEND_INLINE` (`<= 288 B` BlueFlame WQEs), eliminating post-gather `permute + reshape` copies across 231 gathers/layer-step.
2. **Paired `TP=16, EP=8 (MoE-TP=2)` + Intra-Switch `OwnerCache (H=48)` + 16-way sharded dense projections ([layout_planner.py](layout_planner.py))**:
   - Across all 24 Sparse-MLA layers, each intra-switch slot `pos in 0..7` stores 3 owned 656-byte `fp8_ds_mla` latent KV layers (`layer_idx % 8 == pos`) plus 24 replicated 132-byte FP8 DSA `index_k` layers (`5,200 B/token` vs `18,912 B/token`, saving **13.47 GiB/GPU** so **`1,049,600` physical KV tokens** coexist with `bs=[1..8]` target + DSpark CUDA graphs and 40 KDA Mamba state slots on 128 GB unified memory).
   - Every intra-switch sibling pair `{2g, 2g + 1}` co-owns 112 of the 896 routed experts and splits the 3,072-wide expert intermediate dimension into 1,536 channels per GPU (`1536 % 128 == 0`).
   - Shards `KimiK3MoE.gate` (`56/896`), `routed_expert_down_proj` (`224/3584`), `routed_expert_up_proj` (`448/7168`), `MLA fused_qkv_a_proj_with_mqa` (`132/2112` padded to `136` for 16-byte RDMA alignment), and `DSparkDraftModel.fc` (`448/7168`) 16-way across all GPUs, saving **9.97 GiB/GPU** of persistent memory and **9.97 GB/step** of LPDDR5X weight reads.
3. **SM121 FlashInfer CUTLASS `Situ` MoE, Sparse-MLA, `TP=16` DSA Indexer, & `b12x` KDA ([sglang_sm121_patches.py](sglang_sm121_patches.py))**:
   - Unlocks native SM120/SM121 FlashInfer `cutlass_fused_moe` MXFP8×MXFP4 `ActivationType.Situ` (`situ_beta=4.0, situ_linear_beta=25.0`), fuses `routed_scaling_factor` into `TopK`, omits unused zero biases, and writes directly into `KimiK3MoE._forward_fused`'s zero-copy `[latent | shared]` buffer.
   - Routes 24 Sparse-MLA layers through FlashInfer SM120 `functional_run` (`kv_scale_format="arbitrary_fp32"`) with native `H = 48` Split-K decode/verify (`M <= 64`) and `H = 48 -> 64` zero-padded CUTLASS FP8 prefill (`M > 64`, `6.04x` faster than Triton at `M = 4096`), while bounding Triton Sparse-MLA `BLOCK_K <= 32` for `< 128 KiB` shared-memory GPUs (`101,376 B` on GB10).
   - Shards DSA Indexer prefill rows 16-way across `TP=16` (`tp_split_min_rows = 64`), enables aligned tracked `b12x.sequence.kda_prefill` (`2.91x` faster 69-layer KDA prefill with exact RadixKV final-state snapshots) + `SGLANG_OPT_FUSED_KDA_VERIFY=1`, and routes large prefill collectives (`M > 195` AllReduce, `M > 384` AllGather) through zero-copy 8-lane hierarchical collectives (`15x` less cross-island prefill traffic).
4. **Lossless `DSpark` (`gamma = 8`, BF16 greedy draft + 2-hop `PAIR_AG16` logits gather) & UMA 1M Armor ([sam_drafter.cpp](sam_drafter.cpp), [sglang_sm121_patches.py](sglang_sm121_patches.py))**:
   - Enables 16-way vocab-parallel `markov_w2` + inline 2-hop `PAIR_AG16` `NcclVocabGather` and `LogitsProcessor` `MultimemAllGatherer` on the 5-layer `Inferact/Kimi-K3.1-Pro-DSpark` speculative model (`derived_mean_accept_len = 3.514`, `+8.27%` mean decode speedup), skips unused `MoonViT3d` vision weights/FA4 precompile under `--disable-multimodal` ([`sglang#61622`](https://github.com/sgl-project/sglang/pull/61622), `-1.30 GiB/GPU`, `5.10–6.37 GiB` free unified memory), and adds 2-tier lockstep prefill VRM thermal pacing.

## Offline verification

Run with Python 3.10 or newer:

```sh
python3 -B layout_planner.py --ep 8 --lanes 8
python3 -B -m unittest discover -q
```

The offline planner verifies disjoint coverage of all 96 query/KDA heads, 24 `OwnerCache` Sparse-MLA KV layers (`3` owned/GPU, `5,200 B/token`), 896 × 3,072 routed expert channels, 16-way sharded projection slices, intra-switch `{2g, 2g + 1}` sibling placement, and 8-link vs 7-link cross-island direct link symmetry. Checkpoints, credentials, and private site inventories remain outside this repository.

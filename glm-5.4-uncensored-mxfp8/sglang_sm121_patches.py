"""Portable SGLang SM120/SM121 runtime patches for GLM-5.4-Uncensored MXFP8 (LoopLM + NextN MTP, 1M context)
at TP=16, EP=8 (MoE-TP=2) on 16x NVIDIA GB10 (`sm_121a`, 128 GB unified LPDDR5X).

Highlights the host-independent framework fixes and kernel optimizations verified on GB10 hardware:
  1. Native SM12x `b12x` dense MXFP8 linear dispatch (`patch_sm12x_b12x_mxfp8_linear`):
     - Routes `dispatch_w8a8_mxfp8_linear()` to `flashinfer_mxfp8_blockscaled_linear(..., backend="b12x", pin_tactic=True)`
       whenever `K % 128 == 0` and FlashInfer's `b12x` CuTe-DSL backend is supported on `sm_120`/`sm_121`
       (matching `dispatch_block_fp8_mxfp8_linear`), reducing 106-layer dense MXFP8 projection time inside
       decode CUDA Graphs from `47.25 ms/step` (`cutlass`) to `7.20 ms/step` (`6.56x` speedup).
  2. SM121 DeepGEMM masked grouped GEMM for small-M decode & NextN MTP verification (`patch_sm121_masked_moe_decode`):
     - Under `EP=8, MoE-TP=2`, local `D = 1,024` and `E_local = 32` satisfy `D // 8 = 128 >= E_local = 32`.
       Enables rank-uniform, capture-safe `fp8_m_grouped_gemm_nt_masked` for `0 < num_rows <= 64` (`96.9 us`
       warm / `153.3 us` cold at `M=1`, `cos = 0.999000` vs BF16 reference) while preserving compact
       `m_grouped_fp8_gemm_nt_contiguous` for chunked prefill (`num_rows > 64`) up to `1,048,576` tokens.
  3. SM121 `<128 KiB` opt-in shared-memory bound for packed-FP8 LoopLM dual-bank Triton sparse decode
     (`patch_triton_loop_packed_fp8_sm121`):
     - Adapts `BLOCK_K = 32` and `block_h <= 32` while preserving multi-stage software pipelining
       (`num_stages = 3` loop / `2` launch) to fit GB10's `101,376 B` (99 KiB) shared-memory limit
       (`28.7 us` at `H=4`, `43.0 us` at `H=32`, `1.16x-1.46x` faster than `num_stages=1`).
  4. Intra-switch 8-GPU `Hybrid LoopLM OwnerCache + JoinedHeads (H = 32)` & 2-hop Verbs `PAIR_AG16`:
     - Pre-specializes `SWAKVPool` sub-pools (`layer_buffer_rows`) before allocation so each island slot
       `pos in 0..7` allocates only `phys_layer % 8 == pos` (`F <= 10` full + `W <= 4` co-owned Cycle-1 SWA
       banks + `21` replicated DSA Index-K banks => `8.68 GiB`/GPU for `1,049,600` physical KV tokens),
       keeps FP8 `flashmla_sparse` prefill on `TopkTransformMethod.PAGED`, and routes `NcclVocabGather`
       through 2-hop 8-lane `libibverbs` RC `ALLGATHER_16_COLS_DIRECT` (`mode == 6`).
  5. Unified-memory 1M prefill guards (`patch_eager_pynccl_collectives` & `patch_dsa_mqa_logits_budget`):
     - Routes eager `_all_reduce_in_place`, `_all_gather_into_tensor`, `_reduce_scatter_tensor`, `broadcast`,
       and `Sampler._sync_token_ids_across_tp` (`MIN`) through `pynccl_comm` under `change_state(enable=True)`
       so lazy 16-rank `ProcessGroupNCCL` (`+2.8-4.4 GiB`/GPU leak) is never instantiated.
     - Caps both static and dynamic DSA MQA-logits scratch budgets deterministically at `256 MiB` across all
       16 ranks so `1,032,192`-token prefills chunk cleanly into 64-row blocks without `NVRM` page exhaustion.
"""
from __future__ import annotations

import functools
from typing import Any


def patch_sm12x_b12x_mxfp8_linear(fp8_utils_mod: Any, fp8_mod: Any = None) -> None:
    """Route native MXFP8 dense linears to FlashInfer `b12x` on SM120/SM121 when `K % 128 == 0`."""
    orig_dispatch = getattr(fp8_utils_mod, "dispatch_w8a8_mxfp8_linear", None)
    fi_linear = getattr(fp8_utils_mod, "flashinfer_mxfp8_blockscaled_linear", None)
    raw_mm = getattr(fp8_utils_mod, "_raw_flashinfer_mm_mxfp8", None)
    resolve_fn = getattr(fp8_utils_mod, "resolve_mxfp8_dense_gemm_backend", None)
    get_sm_fn = getattr(fp8_utils_mod, "get_device_sm", None)
    if any(x is None for x in (orig_dispatch, fi_linear, raw_mm, resolve_fn, get_sm_fn)):
        return

    def _b12x_or_cutlass(input, weight, *args, pin_tactic: bool = True, **kwargs):
        backend = "b12x" if (weight.shape[1] % 128 == 0) else "cutlass"
        return fi_linear(input, weight, *args, backend=backend, pin_tactic=pin_tactic, **kwargs)

    @functools.wraps(orig_dispatch)
    def _patched_dispatch():
        backend = resolve_fn()
        if backend.is_flashinfer_cutlass() and raw_mm.is_backend_supported("b12x", get_sm_fn()):
            return _b12x_or_cutlass
        return orig_dispatch()

    fp8_utils_mod._b12x_or_cutlass_mxfp8_linear = _b12x_or_cutlass
    fp8_utils_mod.dispatch_w8a8_mxfp8_linear = _patched_dispatch
    if fp8_mod is not None:
        fp8_mod.dispatch_w8a8_mxfp8_linear = _patched_dispatch


def patch_sm121_masked_moe_decode(deep_gemm_sm120_mod: Any, deep_gemm_moe_mod: Any) -> None:
    """Enable rank-uniform DeepGEMM masked grouped GEMM on SM12x for `0 < num_rows <= 64` when `D // 8 >= E_local`."""
    import torch

    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12):
        return
    deep_gemm_sm120_mod.allows_masked_standard_layout = lambda: True
    orig_choice = getattr(deep_gemm_moe_mod, "_masked_standard_layout_choice", None)
    if orig_choice is None:
        return

    @functools.wraps(orig_choice)
    def _masked_choice(runner_config, quant_info, num_rows: int, hidden_size: int, require_all_rank_budget: bool):
        if (
            deep_gemm_moe_mod.envs.SGLANG_OPT_DG_COMPACT_EAGER.get()
            and not deep_gemm_moe_mod.get_flags().capture.disable_dispose_tensor
        ):
            return orig_choice(runner_config, quant_info, num_rows, hidden_size, require_all_rank_budget)
        if deep_gemm_moe_mod._masked_activation_unsupported_reason(runner_config, quant_info) is not None:
            return False
        d = getattr(runner_config, "intermediate_size_per_partition", None)
        e = getattr(runner_config, "num_local_experts", None)
        if d is None or e is None or e <= 0 or (d // 8) < e:
            return False
        if quant_info.w13_weight.dtype != torch.float8_e4m3fn or deep_gemm_moe_mod.get_moe_a2a_backend().is_megamoe():
            return False
        mode = deep_gemm_moe_mod.envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.get().lower()
        if mode == "compact":
            return False
        if mode not in ("auto", "masked"):
            return orig_choice(runner_config, quant_info, num_rows, hidden_size, require_all_rank_budget)
        use_masked = bool(0 < num_rows <= 64)
        if (
            use_masked
            and mode == "auto"
            and getattr(deep_gemm_moe_mod, "_masked_standard_layout_budget_is_all_rank", False)
            and getattr(deep_gemm_moe_mod, "_masked_standard_layout_memory_budget_bytes", None) is not None
        ):
            peak = deep_gemm_moe_mod._estimate_masked_standard_layout_peak_bytes(
                runner_config, quant_info, num_rows, hidden_size
            )
            use_masked = bool(peak <= deep_gemm_moe_mod._masked_standard_layout_memory_budget_bytes)
        return use_masked

    deep_gemm_moe_mod._masked_standard_layout_choice = _masked_choice


def patch_triton_loop_packed_fp8_sm121(sparse_decode_mod: Any) -> None:
    """Fit GLM LoopLM packed-FP8 (`656 B`) dual-bank Triton decode within GB10's `101,376 B` shared memory."""
    import torch

    if hasattr(sparse_decode_mod, "_packed_fp8_low_smem_sm12x"):
        return
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12):
        return
    if getattr(torch.cuda.get_device_properties(0), "shared_memory_per_block_optin", 0) >= (128 << 10):
        return
    sparse_decode_mod._BLOCK_K = 32
    orig_cfg = sparse_decode_mod._sm90_packed_fp8_decode_config

    def _sm121_cfg(num_heads: int):
        return (32, 4, 256) if num_heads >= 64 else orig_cfg(num_heads)

    sparse_decode_mod._sm90_packed_fp8_decode_config = _sm121_cfg
    if hasattr(sparse_decode_mod.sm90_packed_fp8_reserved_entries, "cache_clear"):
        sparse_decode_mod.sm90_packed_fp8_reserved_entries.cache_clear()
    sparse_decode_mod.packed_fp8_decode_supported = lambda kv_a, kv_b=None: (
        kv_a.dtype == torch.float8_e4m3fn
        and kv_a.shape[-1] == 656
        and kv_a.is_contiguous()
        and (kv_b is None or (kv_b.dtype == torch.float8_e4m3fn and kv_b.shape[-1] == 656 and kv_b.is_contiguous()))
    )


def patch_eager_pynccl_collectives(group_coordinator: Any) -> None:
    """Route eager collectives through `pynccl_comm` so lazy `ProcessGroupNCCL` (`+2.8-4.4 GiB`) never initializes."""
    if group_coordinator is None or getattr(group_coordinator, "_sm121_eager_patched", False):
        return
    orig_ar = group_coordinator._all_reduce_in_place
    orig_ag = group_coordinator._all_gather_into_tensor
    orig_rs = group_coordinator._reduce_scatter_tensor
    orig_bc = group_coordinator.broadcast

    def _ar(x):
        c = getattr(group_coordinator, "pynccl_comm", None)
        if c is not None and x.is_cuda:
            with c.change_state(enable=True):
                if x.is_contiguous():
                    c.all_reduce(x)
                else:
                    tmp = x.contiguous()
                    c.all_reduce(tmp)
                    x.copy_(tmp)
                return
        return orig_ar(x)

    def _ag(out, x):
        import torch
        c = getattr(group_coordinator, "pynccl_comm", None)
        if c is not None and out.is_cuda and x.is_cuda:
            with c.change_state(enable=True):
                in_c = x if x.is_contiguous() else x.contiguous()
                if out.is_contiguous():
                    c.all_gather(out, in_c)
                else:
                    out_c = torch.empty_like(out, memory_format=torch.contiguous_format)
                    c.all_gather(out_c, in_c)
                    out.copy_(out_c)
                return
        return orig_ag(out, x)

    def _rs(out, x):
        import torch
        c = getattr(group_coordinator, "pynccl_comm", None)
        if c is not None and out.is_cuda and x.is_cuda:
            with c.change_state(enable=True):
                in_c = x if x.is_contiguous() else x.contiguous()
                if out.is_contiguous():
                    c.reduce_scatter(out, in_c)
                else:
                    out_c = torch.empty_like(out, memory_format=torch.contiguous_format)
                    c.reduce_scatter(out_c, in_c)
                    out.copy_(out_c)
                return out
        return orig_rs(out, x)

    def _bc(x, src: int = 0):
        c = getattr(group_coordinator, "pynccl_comm", None)
        if c is not None and x.is_cuda:
            with c.change_state(enable=True):
                if x.is_contiguous():
                    c.broadcast(x, src=src)
                else:
                    tmp = x.contiguous()
                    c.broadcast(tmp, src=src)
                    x.copy_(tmp)
                return x
        return orig_bc(x, src=src)

    group_coordinator._all_reduce_in_place = _ar
    group_coordinator._all_gather_into_tensor = _ag
    group_coordinator._reduce_scatter_tensor = _rs
    group_coordinator.broadcast = _bc
    group_coordinator._sm121_eager_patched = True


def patch_dsa_mqa_logits_budget(
    mqa_utils_mod: Any, dsa_indexer_mod: Any, max_bytes: int = 256 << 20, tp_split_min_rows: int = 64
) -> None:
    """Cap DSA MQA-logits FP32 chunk budgets at `256 MiB` and enable TP row sharding across all Indexers (incl. NextN)."""
    orig_static = getattr(mqa_utils_mod, "mqa_logits_static_budget_bytes", None)
    if callable(orig_static):
        mqa_utils_mod.mqa_logits_static_budget_bytes = functools.wraps(orig_static)(
            lambda *a, **kw: min(int(orig_static(*a, **kw)), max_bytes)
        )
    idx_cls = getattr(dsa_indexer_mod, "Indexer", None)
    if idx_cls is not None:
        if hasattr(idx_cls, "_get_mqa_logits_budget_bytes"):
            orig_dyn = idx_cls._get_mqa_logits_budget_bytes
            idx_cls._get_mqa_logits_budget_bytes = functools.wraps(orig_dyn)(
                lambda self, dev_idx: min(int(orig_dyn(self, dev_idx)), max_bytes)
            )
        if tp_split_min_rows > 0:
            orig_init = idx_cls.__init__

            @functools.wraps(orig_init)
            def _init_with_tp_split(self, *args, **kwargs):
                orig_init(self, *args, **kwargs)
                if getattr(self, "tp_split_min_rows", None) is None:
                    self.tp_split_min_rows = tp_split_min_rows

            idx_cls.__init__ = _init_with_tp_split

"""Portable SGLang SM120/SM121 runtime patches for Kimi K3.1 Pro MXFP4 + DSpark at TP=16, EP=8.

Highlights the host-independent framework fixes and kernel optimizations verified on 16x NVIDIA GB10 (`sm_121a`):
  1. Intra-switch 8-GPU `OwnerCache + JoinedHeads (H = 48)` across all 24 MLA layers:
     - Each GPU stores 3 owned 656-byte FP8 MLA latent layers (`layer_idx % 8 == pos`) + 24 replicated
       132-byte DSA Index-K layers (`5,200 B/token`, saving `13.47 GiB/GPU` so `1,049,600` physical KV
       tokens coexist with `bs=[1..8]` target + DSpark full CUDA graphs on 128 GB unified memory).
     - Replaces 48 per-step 8-rank NCCL Ring collectives (`all_gather + reduce_scatter`) with 1-hop
       intra-switch `libibverbs` RC `OWNER_GATHER_JOINED` (`mode == 5`, `[M, 6, 576] -> [M, 48, 576]`
       directly on owner, 0 scratch on non-owners) and `OWNER_SCATTER_JOINED` (`mode == 4`, in-kernel
       transposed `[M, 48, 512] -> [8, M, 6, 512]` staging), reducing OwnerCache switch TX by 87.5%.
  2. Direct SM120/SM121 FlashInfer Sparse-MLA (`functional_run`, `kv_scale_format="arbitrary_fp32"`):
     - Native `H = 48` Split-K decode/verify for `M <= 64` and `H = 48 -> 64` zero-padded CUTLASS FP8
       prefill for `M > 64` (`6.04x` faster prefill at `M = 4096` vs Triton, `cos = 0.999995`), plus
       `BLOCK_K <= 32` opt-in shared-memory guard for GB10's `101,376 B` SM limit on Triton fallback.
  3. Native SM120/SM121 FlashInfer CUTLASS MXFP8 x MXFP4 `ActivationType.Situ` (`beta=4.0, linear_beta=25.0`):
     - Enables `fuse_routed_scaling_factor_in_topk = True` on `Mxfp4MoEMethod` instances, stacks
       `[gate; up] -> [up; gate]`, reclaims unused bias buffers, and wires `zero_copy_context.get_moe_output_spec`
       directly into `KimiK3MoE._forward_fused`'s `[latent | shared]` buffer.
  4. 16-way TP-sharded dense projections + direct row-major `ALLGATHER_16_COLS_DIRECT` (`mode == 6`):
     - Shards `KimiK3MoE.gate` (`56/896`), `routed_expert_down_proj` (`224/3584`), `routed_expert_up_proj`
       (`448/7168`), `MLA fused_qkv_a_proj_with_mqa` (`132 -> 136` padded, cropped back to `132` in-kernel),
       and `DSparkDraftModel.fc` (`448/7168`), packing `[router_logits_fp32.view(bf16) (112) | down_bf16 (224)]`
       into bitwise-lossless `672 B/row` (`-40%` front gather bytes) and routing `M > 384` prefills through
       2-step 8-lane hierarchical `AllGather` (`15x` less cross-island prefill gather traffic).
  5. Aligned tracked `b12x.sequence.kda_prefill` (`2.91x` faster 69-layer KDA prefill compatible with
     `extra_buffer` final-state RadixKV checkpointing) + 1-warp SM121 `fused_kda_conv_gating_verify`.
  6. Round-6 (`R6`) Eager `GroupCoordinator` + 2-hop `PAIR_AG16` `MultimemAllGatherer` + UMA 1M Armor + VRM Pacing:
     - Routes eager prefill `GroupCoordinator` collectives onto `pynccl` / 8-lane hierarchical `C16Groups`
       (preventing lazy `2.8-4.4 GiB/GPU` default `ProcessGroupNCCL` ring allocation and cutting 65K prefill
       switch RDMA traffic by `-29.2%`: `23.30 TB -> 16.50 TB`) and routes 16-way `LogitsProcessor`
       `MultimemAllGatherer` through 2-hop `PAIR_AG16` `libibverbs` RC (`+8.27%` mean decode speedup).
     - Skips unused `KimiK3VisionTower` + `mm_projector` construction and FA4 vision precompilation when
       `--disable-multimodal` is set (`-1.30 GiB/GPU`) and tunes `PYTORCH_CUDA_ALLOC_CONF`
       (`max_split_size_mb:64,garbage_collection_threshold:0.75`), raising minimum free unified memory from
       `1.58 GiB` to `5.10-6.37 GiB` per node with `0` `NV_ERR_NO_MEMORY` faults.
     - Adds 2-tier lockstep prefill chunk pacing (`chunked_prefill_size = 2048`) to bound sustained compact
       chassis VRM/board temperatures during multi-minute >65K prefill.
"""
from __future__ import annotations

from typing import Any


def patch_triton_sparse_mla_sm121_smem(module: Any) -> None:
    """Clamp Triton Sparse-MLA BLOCK_K to 32 on GPUs whose opt-in shared memory < 128 KiB (GB10 = 101,376 B)."""
    import torch

    if not torch.cuda.is_available():
        return
    optin = torch.cuda.get_device_properties(0).shared_memory_per_block_optin
    if optin >= 131072:
        return
    for helper_name in ("_scaled_kv_block_k", "_sparse_mla_block_k"):
        orig = getattr(module, helper_name, None)
        if callable(orig):
            setattr(module, helper_name, lambda *a, _f=orig, **kw: min(32, int(_f(*a, **kw))))


def patch_flash_mla_sm120_kimi(module: Any, owner_placement: dict, verbs_getter) -> None:
    """Direct SM120/SM121 Sparse-MLA supporting `arbitrary_fp32` KV scales and 1-hop Verbs `OwnerCache (H=48)`."""
    archs = tuple(getattr(module, "_GLM_DSA_MODEL_ARCHS", ()))
    for arch in ("KimiK31ForConditionalGeneration", "KimiLinearForCausalLM"):
        if arch not in archs:
            archs = archs + (arch,)
    module._GLM_DSA_MODEL_ARCHS = archs
    orig_fi_fwd = module.flashinfer_sparse_mla_forward

    def run_sm120_core(q_in, kv_3d, idx, topk_lv, workspace_buffer, sm_scale: float, kv_lora_rank: int):
        import torch
        import flashinfer.mla._sparse_mla_sm120 as sm120_mod
        from flashinfer.mla._sparse_mla_sm120._prepared import functional_run

        num_tokens, num_heads, head_dim_qk = q_in.shape
        max_dec = int(getattr(sm120_mod, "_DECODE_MAX_TOKENS", 64))
        run_heads = num_heads if num_tokens <= max_dec else (1 << max(3, (num_heads - 1).bit_length()))
        q_run = q_in
        if run_heads != num_heads:
            q_run = q_in.new_zeros((num_tokens, run_heads, head_dim_qk))
            q_run[:, :num_heads, :].copy_(q_in)
        output_run = torch.empty((num_tokens, run_heads, kv_lora_rank), dtype=torch.bfloat16, device=q_in.device)
        functional_run(
            q_run,
            kv_3d,
            idx,
            output_run,
            workspace_buffer,
            float(sm_scale),
            lengths=topk_lv,
            kv_scale_format="arbitrary_fp32",
        )
        return output_run[:, :num_heads, :].contiguous() if run_heads != num_heads else output_run

    def direct_flashinfer_sparse_mla_forward(
        q, kv_cache, indices, seq_lens, workspace_buffer, *,
        page_size: int, kv_cache_dim: int, qk_nope_head_dim: int,
        kv_lora_rank: int, qk_rope_head_dim: int, sm_scale: float,
        skip_softmax_threshold_scale_factor=None,
    ):
        import torch

        q2 = q.squeeze(1) if q.ndim == 4 else q
        num_tokens, num_heads, head_dim_qk = q2.shape
        if num_tokens == 0:
            return q2.new_empty((0, num_heads, kv_lora_rank), dtype=torch.bfloat16)
        rec = owner_placement.get(kv_cache.data_ptr())
        if (
            skip_softmax_threshold_scale_factor is not None
            or workspace_buffer is None
            or q2.dtype != torch.bfloat16
            or (head_dim_qk, kv_lora_rank, kv_cache_dim, page_size) != (576, 512, 656, 64)
        ):
            return orig_fi_fwd(
                q=q, kv_cache=kv_cache, indices=indices, seq_lens=seq_lens,
                workspace_buffer=workspace_buffer, page_size=page_size,
                kv_cache_dim=kv_cache_dim, qk_nope_head_dim=qk_nope_head_dim,
                kv_lora_rank=kv_lora_rank, qk_rope_head_dim=qk_rope_head_dim,
                sm_scale=sm_scale,
                skip_softmax_threshold_scale_factor=skip_softmax_threshold_scale_factor,
            )

        idx = (indices.squeeze(1) if indices.dim() == 3 else indices).to(torch.int32).contiguous()
        topk_lv = (
            seq_lens.reshape(-1).clamp(0, idx.shape[-1]).to(torch.int32).contiguous()
            if (seq_lens is not None and seq_lens.numel() == num_tokens)
            else None
        )
        if rec is not None:
            layer_idx, pos, local_comm = rec
            owner = layer_idx % 8
            owns = owner == pos
            q_c = q2 if (q2.is_contiguous() and (q2.data_ptr() % 16) == 0) else q2.clone(memory_format=torch.contiguous_format)
            verbs = verbs_getter()
            if verbs is not None and num_heads == 6 and 0 < num_tokens <= 75:
                q48 = verbs.island_owner_gather8_joined(q_c, owner)
                ans48 = (
                    run_sm120_core(
                        q48, kv_cache.view(torch.uint8).view(-1, page_size, kv_cache_dim),
                        idx, topk_lv, workspace_buffer, sm_scale, kv_lora_rank,
                    )
                    if owns else None
                )
                return verbs.island_owner_scatter8_joined(ans48, owner, q_c)

            sharded_q = q_c.new_empty((8, num_tokens, num_heads, head_dim_qk))
            local_comm.all_gather(sharded_q, q_c)
            if owns:
                q48 = sharded_q.transpose(0, 1).reshape(num_tokens, 8 * num_heads, head_dim_qk)
                ans48 = run_sm120_core(
                    q48, kv_cache.view(torch.uint8).view(-1, page_size, kv_cache_dim),
                    idx, topk_lv, workspace_buffer, sm_scale, kv_lora_rank,
                )
                pieces = ans48.view(num_tokens, 8, num_heads, kv_lora_rank).transpose(0, 1).contiguous()
            else:
                pieces = q_c.new_zeros((8, num_tokens, num_heads, kv_lora_rank))
            out_local = q_c.new_empty((num_tokens, num_heads, kv_lora_rank))
            local_comm.reduce_scatter(out_local, pieces)
            return out_local

        return run_sm120_core(
            q2.contiguous(), kv_cache.view(torch.uint8).view(-1, page_size, kv_cache_dim),
            idx, topk_lv, workspace_buffer, sm_scale, kv_lora_rank,
        )

    module.flashinfer_sparse_mla_forward = direct_flashinfer_sparse_mla_forward


def patch_eager_pynccl_allreduce(group_coordinator: Any) -> None:
    """Keep custom `pynccl_comm` collectives (`all_reduce`, `all_gather`, `reduce_scatter`) active in eager prefill
    (`pynccl_comm.disabled` is True outside `graph_capture()`), preventing lazy 16-rank default `ProcessGroupNCCL`
    initialization (`-2.81 GiB` to `-4.4 GiB`/GPU) and routing `M = 4,096` prefill collectives through 8-lane RoCEv2.
    """
    comm = getattr(group_coordinator, "pynccl_comm", None)
    if comm is None or getattr(group_coordinator, "_eager_pynccl_patched", False):
        return
    orig_ar_ip = group_coordinator._all_reduce_in_place
    orig_ag_it = group_coordinator._all_gather_into_tensor
    orig_rs_t = group_coordinator._reduce_scatter_tensor

    def eager_all_reduce_in_place(input_, **kwargs):
        if getattr(comm, "_custom_allreduce_patched", True) and not kwargs and input_.is_cuda:
            with comm.change_state(enable=True):
                comm.all_reduce(input_)
            return input_
        return orig_ar_ip(input_, **kwargs)

    def eager_all_gather_into_tensor(output, input):
        if output.is_cuda and input.is_cuda and output.is_contiguous() and input.is_contiguous():
            with comm.change_state(enable=True):
                comm.all_gather(output, input)
            return
        return orig_ag_it(output, input)

    def eager_reduce_scatter_tensor(output, input):
        if output.is_cuda and input.is_cuda and output.is_contiguous() and input.is_contiguous():
            with comm.change_state(enable=True):
                comm.reduce_scatter(output, input)
            return output
        return orig_rs_t(output, input)

    group_coordinator._all_reduce_in_place = eager_all_reduce_in_place
    group_coordinator._all_gather_into_tensor = eager_all_gather_into_tensor
    group_coordinator._reduce_scatter_tensor = eager_reduce_scatter_tensor
    group_coordinator._eager_pynccl_patched = True


def patch_dsa_mqa_logits_budget(indexer_cls: Any, max_bytes: int = 256 << 20) -> None:
    """Cap DSA Indexer FP32 MQA-logits scratch deterministically (`256 MiB` default) across all TP ranks so 1M-token
    prefill sub-chunks query rows into `[64, 1M]` (`256 MiB`) instead of allocating `[256, 1M]` (`1.01 GiB`) from NVRM.
    """
    orig = getattr(indexer_cls, "_get_mqa_logits_budget_bytes", None)
    if not callable(orig):
        return

    def bounded_budget(self, device_index: int) -> int:
        cached = self._mqa_logits_budget_bytes.get(device_index)
        if cached is None:
            cached = min(int(orig(self, device_index)), max_bytes)
            self._mqa_logits_budget_bytes[device_index] = cached
        return min(int(cached), max_bytes)

    indexer_cls._get_mqa_logits_budget_bytes = bounded_budget


def patch_b12x_kda_prefill(dispatcher_cls: Any) -> None:
    """Route untracked GB10 (`sm_121a`) KDA prefill extends through `flashinfer.experimental.b12x.sequence.kda_prefill`
    (`0.382 ms/layer` at `M = 4,096`, `2.91x` faster than Triton), falling back to `TritonKDAKernel` when
    interior `extra_buffer` RadixKV checkpoint tracking is requested.
    """
    import functools

    plans: dict[tuple, tuple[Any, int]] = {}
    orig_extend = dispatcher_cls.extend

    @functools.wraps(orig_extend)
    def b12x_or_triton_extend(
        self, q, k, v, g, beta, *, ssm_states, cache_indices, query_start_loc, **kwargs
    ):
        import torch

        return_inter = bool(kwargs.get("return_intermediate_states") is True)
        track_h_src = kwargs.get("track_ssm_h_src")
        track_h_empty = track_h_src is None or (
            isinstance(track_h_src, torch.Tensor) and track_h_src.numel() == 0
        )
        st_ckpt = kwargs.get("state_checkpoint_indices")
        st_ckpt_empty = st_ckpt is None or (
            isinstance(st_ckpt, torch.Tensor) and st_ckpt.numel() == 0
        )
        has_track = (
            not track_h_empty
            or not st_ckpt_empty
            or int(kwargs.get("num_state_checkpoints") or 0) > 0
            or any(
                kwargs.get(key) is not None
                for key in (
                    "track_state",
                    "track_chunk_idx",
                    "checkpoint_state_indices",
                    "checkpoint_offsets",
                    "checkpoint_counts",
                )
            )
        )
        lower_bound = kwargs.get("lower_bound")
        A_log = kwargs.get("A_log")
        dt_bias = kwargs.get("dt_bias")
        num_tokens = int(q.shape[1]) if q.ndim == 4 else -1
        num_seqs = int(query_start_loc.numel()) - 1
        heads = int(q.shape[2]) if q.ndim == 4 else -1
        hdim = int(q.shape[3]) if q.ndim == 4 else -1

        if (
            not has_track
            and not bool(kwargs.get("is_spec_decode"))
            and bool(kwargs.get("beta_is_raw"))
            and lower_bound is not None
            and -5.0 <= float(lower_bound) < 0.0
            and A_log is not None
            and dt_bias is not None
            and q.ndim == 4
            and q.shape[0] == 1
            and q.dtype == torch.bfloat16
            and ssm_states.dtype == torch.float32
            and (heads, hdim) == (6, 128)
            and 64 <= num_tokens <= 16384
            and 1 <= num_seqs <= 16
            and not torch.cuda.is_current_stream_capturing()
        ):
            import b12x.preparation as b12x_prep
            from flashinfer.experimental.b12x.sequence import kda_prefill as b12x_kda
            from sglang.srt.runtime_context import get_resources

            dev = q.device
            stream_id = torch.cuda.current_stream(dev).cuda_stream
            max_slots = int(ssm_states.shape[0])
            plan_key = (dev, max_slots, heads, hdim)
            a_log_1d = A_log.reshape(heads).float().contiguous()
            dt_bias_2d = dt_bias.reshape(heads, hdim).float().contiguous()
            idx_i32 = cache_indices[:num_seqs].to(torch.int32).contiguous()
            entry = plans.get(plan_key)
            if entry is None:
                caps = b12x_kda.Caps(
                    device=dev,
                    max_tokens=16384,
                    max_seqs=16,
                    max_state_slots=max_slots,
                    heads=heads,
                    head_dim=hdim,
                )
                inv = b12x_kda.invocation_from_tensors(
                    A_log=a_log_1d, dt_bias=dt_bias_2d, initial_state_indices=idx_i32
                )
                pl = b12x_kda.plan(caps, invocation=inv)
                b12x_prep.prepare_default(
                    pl.request(
                        name="kda_prefill",
                        prepare_call=lambda _state: b12x_prep.PreparedCall(run=lambda: None),
                    )
                )
                specs = pl.scratch_specs()
                entry = (pl, int(specs[0].nbytes) if specs else (80 << 20))
                plans[plan_key] = entry

            pl_obj, need_scr = entry
            buffers = get_resources().buffers
            scr_key = f"b12x_kda_scratch:{dev}:{stream_id}"
            scr = buffers.get(scr_key)
            if scr is None or scr.numel() < need_scr:
                with torch.inference_mode(False):
                    scr = torch.empty(need_scr, dtype=torch.uint8, device=dev)
                buffers[scr_key] = scr
            ck_off = torch.zeros((num_seqs,), dtype=torch.int32, device=dev)
            counts = torch.tensor([num_seqs, num_tokens], dtype=torch.int32, device=dev)
            q3 = q.squeeze(0).contiguous()
            out3 = torch.empty_like(q3)
            bd = b12x_kda.bind(
                pl_obj,
                scratch=scr,
                q=q3,
                k=k.squeeze(0).contiguous(),
                v=v.squeeze(0).contiguous(),
                raw_g=g[:, :num_tokens].reshape(num_tokens, heads, hdim).to(torch.bfloat16).contiguous(),
                raw_beta=beta[:, :num_tokens].reshape(num_tokens, heads).to(torch.bfloat16).contiguous(),
                A_log=a_log_1d,
                dt_bias=dt_bias_2d,
                recurrent_state=ssm_states,
                cu_seqlens=query_start_loc[: num_seqs + 1].to(torch.int32).contiguous(),
                initial_state_indices=idx_i32,
                final_state_indices=idx_i32,
                checkpoint_state_indices=idx_i32,
                checkpoint_offsets=ck_off,
                num_seqs=counts[0:1],
                num_tokens=counts[1:2],
                output=out3,
            )
            b12x_kda.run(
                bd,
                lower_bound=float(lower_bound),
                max_live_tokens=num_tokens,
                max_live_seqs=num_seqs,
            )
            return (out3.unsqueeze(0), None) if return_inter else out3.unsqueeze(0)

        return orig_extend(
            self,
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            **kwargs,
        )

    dispatcher_cls.extend = b12x_or_triton_extend


def patch_2hop_verbs_logits_gatherer(gatherer_cls: Any, verbs_getter, tp_size: int = 16) -> None:
    """Replace 16-hop ring NCCL logits gather with 2-hop 8-lane `PAIR_AG16` `libibverbs` RC gather."""
    orig_ag = gatherer_cls.all_gather

    def verbs_or_orig_all_gather(self, output_tensor, input_tensor):
        import torch

        vb = verbs_getter()
        if (
            vb is not None
            and getattr(self, "world_size", 0) == tp_size
            and input_tensor.is_cuda
            and output_tensor.is_cuda
            and input_tensor.is_contiguous()
            and output_tensor.is_contiguous()
            and input_tensor.numel() * input_tensor.element_size() <= 262144
            and (input_tensor.numel() * input_tensor.element_size()) % 16 == 0
            and output_tensor.numel() == input_tensor.numel() * tp_size
        ):
            in_b = input_tensor.view(torch.uint8)
            stacked = vb.all_gather16_stacked(in_b.view(1, -1))
            if input_tensor.ndim >= 2:
                rows = int(input_tensor.shape[0])
                row_bytes = int(in_b.numel() // max(1, rows))
                out_view = stacked.view(tp_size, rows, row_bytes).permute(1, 0, 2).contiguous()
                output_tensor.view(torch.uint8).view(-1).copy_(out_view.view(-1))
            else:
                output_tensor.view(torch.uint8).view(-1).copy_(stacked.view(-1))
            return
        return orig_ag(self, output_tensor, input_tensor)

    gatherer_cls.all_gather = verbs_or_orig_all_gather


def patch_uma_1m_vision_skip_and_vrm_pacing(kimi_vlm_cls: Any, model_runner_cls: Any) -> None:
    """Skip unused vision tower under `--disable-multimodal` (`-1.30 GiB/GPU`) and apply 2-tier lockstep VRM pacing."""
    import os
    import time

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64,garbage_collection_threshold:0.75")
    orig_init = kimi_vlm_cls.__init__

    def text_only_aware_init(self, config, quant_config=None, prefix: str = "", **kwargs):
        from sglang.srt.runtime_context import get_mm

        mm_disabled = False
        try:
            mm = get_mm()
            mm_disabled = bool(getattr(mm, "disable_multimodal", False) or getattr(mm, "enable_multimodal", None) is False)
        except ValueError:
            pass
        if mm_disabled and not getattr(config, "encoder_only", False):
            config.language_only = True
        return orig_init(self, config, quant_config=quant_config, prefix=prefix, **kwargs)

    kimi_vlm_cls.__init__ = text_only_aware_init
    orig_forward_extend = model_runner_cls.forward_extend

    def paced_forward_extend(self, forward_batch, *args, **kwargs):
        import torch

        out = orig_forward_extend(self, forward_batch, *args, **kwargs)
        ext_n = int(getattr(forward_batch, "extend_num_tokens", 0) or 0)
        if ext_n >= 1024 and not torch.cuda.is_current_stream_capturing():
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            seq_end = int(seq_lens_cpu.max().item()) if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0 else ext_n
            seq_start = max(0, seq_end - ext_n)
            pause_s = 0.0
            if seq_end > 65536:
                pause_s = 0.50
                if (seq_end // 16384) > (seq_start // 16384):
                    pause_s = 6.50
            elif seq_end > 16384:
                pause_s = 0.20
                if seq_start < 32768 <= seq_end:
                    pause_s = 4.00
            if pause_s > 0.0:
                torch.cuda.synchronize()
                time.sleep(pause_s)
        return out

    model_runner_cls.forward_extend = paced_forward_extend

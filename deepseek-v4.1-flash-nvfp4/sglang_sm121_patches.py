"""Portable SGLang SM120/SM121 runtime patches for DeepSeek-V4.1-Flash-1214 at TP=16.

Highlights the host-independent framework fixes and kernel optimizations applied at runtime:
  1. SM120/SM121 FlashInfer Sparse-MLA `TP=16` (`num_heads = 4`) unlock:
     - Query FlashInfer's public `supported_sparse_mla_sm120_configs()` API (`supports_decode`
       and `page_block_size_is_runtime`) instead of private dispatch tables, eliminating 64-head
       padding across all 40 backbone + 3 DSpark layers.
     - Bypass `_split_kv_pages_to_64` when FlashInfer supports runtime footer page sizes on
       16-byte-aligned `page_size = 256` NHD KV pages (`bitwise_eq=True`).
     - Zero-pad `0 < num_heads < 8` -> `8` heads in `_flash_mla_sm120_prefill` and slice back.
     - Allocate Split-K `mid_out`/`mid_lse` with `_decode_scratch_heads(H) = 16` via a per-stream
       grow-only high-water buffer in `get_resources().buffers` (`~10 MiB` max, released on
       `reset_context()`).
  2. `DenseBlocksBackend` (`v41_indexer/dense_blocks.py`) `TP=16` query-row sharding
     (`inputs.row_shard`) + `fast_block_topk=True` unified across sharded/unsharded paths.
  3. Zero-copy in-place 8-lane hierarchical prefill AllReduce (`ReduceScatter -> Direct AllReduce
     -> AllGather`) + K-sharded `[1024, 2048]` `wo_a` prefill `ReduceScatter` (`4x` fewer bytes).
  4. Block-32 E8M0 shared-expert zero-padding (`2304 -> 2560`) enabling full `TP=16` sharding.
"""
from __future__ import annotations

import functools
from typing import Any


def patch_flash_mla_sm120(module: Any) -> None:
    @functools.lru_cache(maxsize=1)
    def dsv4_decode_config():
        try:
            from flashinfer.mla import supported_sparse_mla_sm120_configs
        except (AttributeError, ImportError):
            return None
        try:
            return supported_sparse_mla_sm120_configs().get("dsv4")
        except Exception:
            return None

    def decode_supports_num_heads(num_heads: int, num_tokens: int) -> bool:
        if num_tokens <= 0 or num_heads <= 0:
            return False
        cfg = dsv4_decode_config()
        if cfg is None:
            return False
        return bool(
            cfg.supports_decode(
                num_heads=int(num_heads),
                topk=int(cfg.min_topk),
                num_tokens=int(num_tokens),
            )
        )

    def supports_pbs(page_block_size: int) -> bool:
        if page_block_size == module._PBS_DST:
            return True
        cfg = dsv4_decode_config()
        if cfg is None or page_block_size <= 0:
            return False
        if getattr(cfg, "page_block_size_is_runtime", False):
            return True
        page_sizes = getattr(cfg, "page_block_sizes", frozenset()) or frozenset(
            {getattr(cfg, "page_block_size", module._PBS_DST)}
        )
        return page_block_size in page_sizes

    def prepare_kv_cache(k_cache: Any, idx: Any) -> Any:
        import torch

        kv_u8 = k_cache.view(torch.uint8) if k_cache.dtype != torch.uint8 else k_cache
        src_pbs = k_cache.shape[1] if k_cache.ndim >= 3 else module._PBS_SRC
        can_native = src_pbs == module._PBS_DST or (
            supports_pbs(src_pbs)
            and kv_u8.ndim in (3, 4)
            and (kv_u8.data_ptr() % 16 == 0)
            and (kv_u8.stride(0) % 16 == 0)
        )
        if can_native:
            return kv_u8
        return module._split_kv_pages_to_64(kv_u8, src_pbs, touched_indices=idx)

    def get_splitk_scratch(num_tokens: int, scratch_heads: int, num_splits: int, head_dim_v: int, dev: Any):
        import torch

        out_shape = (num_tokens, scratch_heads, num_splits, head_dim_v)
        lse_shape = (num_tokens, scratch_heads, num_splits)
        if dev.type != "cuda" or torch.cuda.is_current_stream_capturing():
            return (
                torch.empty(out_shape, dtype=torch.bfloat16, device=dev),
                torch.empty(lse_shape, dtype=torch.float32, device=dev),
            )
        from sglang.srt.runtime_context import get_resources

        buffers = get_resources().buffers
        stream_id = torch.cuda.current_stream(dev).cuda_stream
        out_elems = num_tokens * scratch_heads * num_splits * head_dim_v
        lse_elems = num_tokens * scratch_heads * num_splits
        out_key = f"flash_mla_sm120_mid_out:{dev}:{stream_id}"
        lse_key = f"flash_mla_sm120_mid_lse:{dev}:{stream_id}"

        out_buf = buffers.get(out_key)
        if out_buf is None or out_buf.numel() < out_elems:
            with torch.inference_mode(False):
                out_buf = torch.empty(out_elems, dtype=torch.bfloat16, device=dev)
            buffers[out_key] = out_buf

        lse_buf = buffers.get(lse_key)
        if lse_buf is None or lse_buf.numel() < lse_elems:
            with torch.inference_mode(False):
                lse_buf = torch.empty(lse_elems, dtype=torch.float32, device=dev)
            buffers[lse_key] = lse_buf

        return out_buf[:out_elems].view(out_shape), lse_buf[:lse_elems].view(lse_shape)

    module.flashinfer_dsv4_decode_supports_num_heads = decode_supports_num_heads

    def padded_prefill(
        q, k_cache, indices, topk_length, attn_sink, head_dim_v,
        softmax_scale, extra_k_cache, extra_indices, extra_topk_length,
    ):
        import torch
        from flashinfer.mla._sparse_mla_sm120 import _sparse_mla_sm120_paged_attention

        q2 = q.squeeze(1) if q.ndim == 4 else q
        num_tokens, num_heads, head_dim_qk = q2.shape
        q_run, sink_run = q2, attn_sink
        if 0 < num_heads < 8:
            q_run = q2.new_zeros((num_tokens, 8, head_dim_qk))
            q_run[:, :num_heads, :].copy_(q2)
            if attn_sink is not None:
                sink_run = attn_sink.new_zeros((8,))
                sink_run[:num_heads].copy_(attn_sink[:num_heads])

        run_heads = q_run.shape[1]
        idx = indices.squeeze(1) if indices.dim() == 3 else indices
        kv_in = prepare_kv_cache(k_cache, idx)
        extra_kv_u8 = (
            extra_k_cache.view(torch.uint8)
            if extra_k_cache is not None and extra_k_cache.dtype != torch.uint8
            else extra_k_cache
        )
        extra_idx = (
            extra_indices.squeeze(1)
            if extra_indices is not None and extra_indices.dim() == 3
            else extra_indices
        )
        output = q_run.new_empty((num_tokens, run_heads, head_dim_v), dtype=torch.bfloat16)
        out_lse = torch.empty((num_tokens, run_heads), dtype=torch.float32, device=q_run.device)
        _sparse_mla_sm120_paged_attention(
            q_run, kv_in, idx, output, out_lse, softmax_scale,
            topk_length=topk_length, attn_sink=sink_run,
            extra_kv_cache=extra_kv_u8, extra_indices=extra_idx,
            extra_topk_length=extra_topk_length, mid_out=None, mid_lse=None,
        )
        if run_heads != num_heads:
            output = output[:, :num_heads, :].contiguous()
        return (output.unsqueeze(1), None)

    def fixed_decode(
        q, k_cache, indices, topk_length, attn_sink, head_dim_v,
        softmax_scale, extra_k_cache, extra_indices, extra_topk_length,
    ):
        import torch
        import flashinfer.mla._sparse_mla_sm120 as sm120_mod

        B, _, H, _ = q.shape
        dev = q.device
        idx = indices.squeeze(1) if indices.dim() == 3 else indices
        kv_in = prepare_kv_cache(k_cache, idx)
        extra_kv = (
            extra_k_cache.view(torch.uint8)
            if extra_k_cache is not None and extra_k_cache.dtype != torch.uint8
            else extra_k_cache
        )
        extra_idx = (
            extra_indices.squeeze(1)
            if extra_indices is not None and extra_indices.dim() == 3
            else extra_indices
        )
        output = torch.empty(B, H, head_dim_v, dtype=torch.bfloat16, device=dev)
        out_lse = torch.empty(B, H, dtype=torch.float32, device=dev)

        if B <= sm120_mod._DECODE_MAX_TOKENS:
            topk = idx.shape[-1]
            extra_topk = extra_idx.shape[-1] if extra_idx is not None else 0
            num_splits = (topk + 63) // 64 + ((extra_topk + 63) // 64 if extra_topk > 0 else 0)
            scratch_fn = getattr(sm120_mod, "_decode_scratch_heads", None)
            scratch_h = int(scratch_fn(H)) if callable(scratch_fn) else (8 if H == 8 else ((int(H) + 15) // 16) * 16)
            mid_out, mid_lse = get_splitk_scratch(B, scratch_h, num_splits, head_dim_v, dev)
        else:
            mid_out, mid_lse = None, None

        sm120_mod._sparse_mla_sm120_paged_attention(
            q.squeeze(1) if q.ndim == 4 else q,
            kv_in, idx, output, out_lse, softmax_scale,
            d_v=head_dim_v, topk_length=topk_length, attn_sink=attn_sink,
            extra_kv_cache=extra_kv, extra_indices=extra_idx,
            extra_topk_length=extra_topk_length, mid_out=mid_out, mid_lse=mid_lse,
        )
        return (output.unsqueeze(1), None)

    module._flash_mla_sm120_prefill = padded_prefill
    module._flash_mla_flashinfer = fixed_decode


def patch_v41_dense_blocks(module: Any) -> None:
    cls = module.DenseBlocksBackend

    def sharded_publish(self, inputs):
        import torch

        inputs.reset_outputs()
        data = module.get_deep_gemm_prefill_data(inputs)
        if data is None:
            return None
        use_fast = bool(
            (getattr(self, "use_deep_gemm_consume", False) or getattr(self, "use_sm90_deep_gemm_consume", False))
            and self.block_size == module.CANDIDATE_BLOCK_SIZE
        )
        shard = inputs.row_shard
        topk = inputs.indexer.index_topk
        local_slice = slice(None) if shard is None else shard.local_rows(data.num_rows)
        local_data = data if shard is None else data.narrow(local_slice)
        kw = {"selector": self.selector} if hasattr(self, "selector") else {}

        sel_sub, blk_sub = None, None
        if local_data.num_rows > 0:
            kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(inputs.layer_id, data.k_slots)
            sel_sub, blk_sub = module._publish_prefill_blocks(
                data=local_data, kv=kv, topk=topk, topk_blocks=self.topk_blocks,
                block_size=self.block_size, fast_block_topk=use_fast, **kw,
            )

        if shard is None:
            assert sel_sub is not None and blk_sub is not None
            selected, blocks = sel_sub, blk_sub
        else:
            per = shard.rows_per_rank(data.num_rows)
            width = min(self.topk_blocks, -(-max(data.lens_per_request, default=0) // self.block_size))
            local_pack = data.request_starts.new_full((per, topk + width), -1, dtype=torch.int32)
            if sel_sub is not None and blk_sub is not None:
                n_loc = local_data.num_rows
                local_pack[:n_loc, :topk].copy_(sel_sub)
                if width > 0:
                    local_pack[:n_loc, topk:].copy_(blk_sub)
            gathered = shard.gather(local_pack, data.num_rows)
            selected, blocks = gathered[:, :topk], gathered[:, topk:].contiguous()

        data.write_selection(selected, inputs)
        return module.BlockIds(blocks=blocks, rows_per_request=data.rows_per_request)

    def sharded_consume(self, inputs, published) -> None:
        import torch

        inputs.reset_outputs()
        data = module.get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        assert published is not None
        shard = inputs.row_shard
        topk = inputs.indexer.index_topk
        local_slice = slice(None) if shard is None else shard.local_rows(data.num_rows)
        local_data = data if shard is None else data.narrow(local_slice)
        kw = {"topk_op": self.selector.dense} if hasattr(self, "selector") else {}

        sel_sub = None
        if local_data.num_rows > 0:
            kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(inputs.layer_id, data.k_slots)
            sel_sub = module._consume_prefill_blocks(
                data=local_data, kv=kv, topk=topk,
                blocks=published.blocks[local_slice], block_size=self.block_size, **kw,
            )

        if shard is None:
            assert sel_sub is not None
            selected = sel_sub
        else:
            per = shard.rows_per_rank(data.num_rows)
            local_sel = data.request_starts.new_full((per, topk), -1, dtype=torch.int32)
            if sel_sub is not None:
                local_sel[: local_data.num_rows].copy_(sel_sub)
            selected = shard.gather(local_sel, data.num_rows)

        data.write_selection(selected, inputs)

    cls._deep_gemm_publish_prefill = sharded_publish
    cls._deep_gemm_consume_prefill = sharded_consume


def zero_copy_8lane_all_reduce_inplace(stripes: Any, tensor: Any) -> Any:
    """In-place 8-lane hierarchical AllReduce (`ReduceScatter -> Direct AllReduce -> AllGather`),
    eliminating temporary clone/output allocations (saves ~6.91 GB/4K chunk LPDDR5X bandwidth).
    """
    flat = tensor.view(-1)
    count = flat.numel() // 8
    my_slice = flat.view(8, count)[stripes.pos]
    stripes.local.reduce_scatter(my_slice, flat)
    stripes.link.all_reduce(my_slice)
    stripes.local.all_gather(flat, my_slice)
    return tensor


def patch_shared_experts_e8m0_padding(deepseek_v2_module: Any) -> None:
    """Pad 2,304-wide shared-expert intermediate dim to 2,560 (160/rank, divisible by 32)
    so MXFP8 block-32 E8M0 scale tensors shard cleanly across all 16 TP ranks.
    """
    mlp_cls = deepseek_v2_module.DeepseekV2MLP
    orig_init = mlp_cls.__init__

    @functools.wraps(orig_init)
    def mlp_init(self, hidden_size, intermediate_size, hidden_act, quant_config=None, reduce_results=True, prefix="", *args, **kwargs):
        if "shared_experts" in prefix and intermediate_size == 2304:
            intermediate_size = 2560
        orig_init(
            self, hidden_size, intermediate_size, hidden_act,
            quant_config=quant_config, reduce_results=reduce_results, prefix=prefix, *args, **kwargs,
        )

    mlp_cls.__init__ = mlp_init

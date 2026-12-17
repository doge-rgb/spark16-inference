"""Prefill six local heads with the joined 48-head arithmetic, CUDA SM121.

This experiment requires a fully replicated latent pool and identical ordered
top-k positions in every participating process. The six heads must be the
local slice of the joined query. Only eager extensions are eligible. It does
not select a layout, copy a page, change precision or capture a graph.
"""


def joined_prefill_splits(ops, rows, width, device):
    if (type(rows) is not int or not 1 <= rows <= 4096 or type(width) is not int
            or not 1 <= width <= 2048 or ops._PREFERRED_BLOCK_K != 64):
        raise ValueError("unexpected joined extension size")
    count = ops._cu_count(device)
    if count != 48:
        raise ValueError("expected 48 SMs")
    # The reference has three blocks of 16 heads. At long extensions the
    # pinned CUDA caller selects the fused case of the split kernel.
    if rows * 3 > count:
        return 1
    return ops._kv_splits_heuristic(rows, 48, 16, num_cu=count,
                                    target_wg_per_cu=1.0, max_kv_splits=max(1, width // 64))


def resident_prefill(q, rope, kv, indices, *, sm_scale, d_v=512, topk_length=None,
                     max_topk_length=None, return_lse=False, bf16_dot=False):
    import torch
    from sglang.kernels.ops.attention.dsa import triton_sparse_mla as ops

    rows = q.size(0)
    if (q.shape != (rows, 6, 512) or rope.shape != (rows, 6, 64)
            or kv.ndim != 3 or kv.shape[1:] != (1, 656)
            or indices.ndim != 3 or indices.shape[:2] != (rows, 1)
            or q.device.type != "cuda" or torch.version.hip is not None
            or any(x.device != q.device for x in (kv, rope, indices))
            or torch.cuda.get_device_capability(q.device) != (12, 1)
            or q.dtype != torch.bfloat16 or rope.dtype != q.dtype
            or indices.dtype != torch.int32 or kv.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or topk_length is not None or return_lse or bf16_dot or d_v != 512):
        raise ValueError("unexpected extension attention layout")
    # The maximum length hint is HIP-only. On CUDA the mask lives in indices.
    splits = joined_prefill_splits(ops, rows, indices.size(2), q.device)
    if ops._scaled_kv_block_k(kv, True) != 32:
        raise ValueError("expected the scaled FP8 SM121 tile")
    answer = ops._triton_sparse_mla_fwd_splitk(q, rope, kv, indices,
                                               sm_scale, d_v, kv_splits=splits)
    if answer.shape != (1, rows, 6, 512) or answer.dtype != q.dtype:
        raise RuntimeError("unexpected extension output")
    return answer

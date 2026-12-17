"""Compute just six local heads with the reference 48-head reduction tree.

For the Triton sparse MLA kernel in the pinned SGLang revision. The caller
must have identical resident latent KV, the same logical top-k order and the
same FP8 tile/scale treatment on each participating device. This module
changes no pool ownership or default dispatch on import.
"""


def reference_splits(ops, rows, topk, device):
    if topk != 2048 or rows not in (1, 2, 4, 6, 8) or ops._PREFERRED_BLOCK_K != 64:
        raise ValueError("unsupported verification layout")
    limit = topk // ops._PREFERRED_BLOCK_K
    count = ops._cu_count(device)
    return ops._kv_splits_heuristic(rows, 48, 16, num_cu=count,
                                    target_wg_per_cu=1.0, max_kv_splits=limit)


def local_verify(q, rope, kv, indices, *, sm_scale, d_v=512, topk_length=None,
                 max_topk_length=None, return_lse=False, bf16_dot=False):
    import torch
    from sglang.kernels.ops.attention.dsa import triton_sparse_mla as mla

    rows = q.shape[0]
    if (q.shape != (rows, 6, 512) or rope.shape != (rows, 6, 64) or
            indices.shape != (rows, 1, 2048) or kv.shape[1:] != (1, 656) or
            q.dtype != torch.bfloat16 or rope.dtype != torch.bfloat16 or
            indices.dtype != torch.int32 or kv.dtype not in (torch.uint8, torch.float8_e4m3fn) or
            topk_length is not None or q.device.type != "cuda" or torch.version.hip is not None or
            return_lse or bf16_dot or d_v != 512):
        raise ValueError("unsupported sparse attention contract")
    # The pinned CUDA path uses the mask in indices. Only the HIP fast
    # path consults the optional max_topk_length hint.
    splits = reference_splits(mla, rows, indices.shape[-1], q.device)
    return mla._triton_sparse_mla_fwd_splitk(q, rope, kv, indices,
                                              sm_scale, d_v, kv_splits=splits)

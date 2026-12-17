"""Overlap independent local expert work with a pending projection gather.

A transport adapter provides post(full_projection) and finish(ticket). Both
enqueue onto the current stream. No second operation on the same transport
may be enqueued before finish. The shared branch never consumes remote rows.
"""


def ordered_branches(front, shared_output, local, post, finish, overlap):
    """Release the ticket even if the independent branch raises."""
    ticket = post(front)
    if overlap:
        try:
            local(front[:, :768], shared_output)
        finally:
            router, routed = finish(ticket)
    else:
        router, routed = finish(ticket)
        local(front[:, :768], shared_output)
    return router, routed


def verify_layer(module, block, hidden, residual, transport, overlap):
    """One eight-position K3 verification layer with the unfused TP reduction."""
    import torch

    if (hidden.shape != (8, 7168) or hidden.dtype != torch.bfloat16
            or not hidden.is_cuda or not block.use_latent_moe
            or block.moe_hidden_size != 3584 or not block._front_fp32
            or block._front_shard is not None or block._front_sizes != [768, 112, 448]
            or not block._moe_front_needs_dense_bf16 or not block._eligible_for_fused_front
            or module.k3_ar_fusion.enabled() or type(overlap) is not bool):
        raise RuntimeError("unsupported verifier or reduction")
    front = module._k3_bf16_gemm(hidden, block._front_w, out_dtype=torch.float32)
    count = 8 * 3584
    group = module.get_parallel().tp_group
    with module.use_symmetric_memory(group, disabled=not module.is_allocation_symmetric()):
        partial = hidden.new_empty(count + hidden.numel())
    local = partial[count:].view_as(hidden)
    latent = partial[:count].view(8, 3584)
    router, dense = ordered_branches(front, local, block._forward_shared,
                                     transport.post, transport.finish, overlap)
    block._forward_routed(hidden, router, dense, latent)
    reduced = block._reduce_latent_and_shared(partial)
    normalized = block._latent_norm(reduced[:count].view(8, 3584))
    projected, _ = block.routed_expert_up_proj(normalized)
    return module._add3(projected, reduced[count:].view_as(hidden), residual,
                        prefetch_bc=True)

"""Layer ownership for the 24 full-attention layers of Kimi K3.1.

An eight-rank group is an independent copy of the latent state. A full
indexer on each rank selects positions. Only the owner needs to retain the
history of the packed MLA rows. Move queries, indices and results, never
the whole context. This adapter targets the pinned Triton attention path.
"""
from __future__ import annotations

import functools

WIDTH = 8
LAYERS = 24
LATENT_BYTES = 656
INDEX_BYTES = 132
OWNED = LAYERS // WIDTH
LOCAL_BYTES = (OWNED + 1) * LATENT_BYTES + LAYERS * INDEX_BYTES
DENSE_BYTES = (LATENT_BYTES + INDEX_BYTES) * LAYERS


def owner(layer):
    if not 0 <= layer < LAYERS:
        raise ValueError('unexpected local layer index')
    return layer % WIDTH


def exchange(call, pos, comm, q_nope, q_rope, kv, indices, owns, **options):
    """Evaluate original rows on their owner and give each rank its own output."""
    import torch
    rows, heads, latent = q_nope.shape
    if rows == 0:
        return call(q_nope=q_nope, q_rope=q_rope, kv=kv, indices=indices, **options)
    if (heads, latent, q_rope.size(-1)) != (6, 512, 64):
        raise RuntimeError(f'Unexpected MLA shape {q_nope.shape} {q_rope.shape}')
    if not (q_nope.dtype == q_rope.dtype == torch.bfloat16 and
            indices.dtype == torch.int32 and indices.shape[:2] == (rows, 1)):
        raise RuntimeError(f'Unexpected query/index type {q_nope.dtype} {q_rope.dtype} {indices.dtype} {indices.shape}')
    if options.get('return_lse') or options.get('lengths') is not None or options.get('topk_length') is not None:
        raise RuntimeError('Only the standard Kimi Triton path is supported')
    # Encode each rank's selection independently. The top-k tie order need
    # not be identical. NCCL all-gather is a bitwise copy even for NaN payloads.
    body = torch.cat((q_nope.flatten(1), q_rope.flatten(1),
                      indices.contiguous().view(torch.bfloat16).flatten(1)), dim=-1)
    packed = body.new_empty((WIDTH*rows, body.size(1)))
    comm.all_gather(packed, body)
    out_shape = (rows, heads, latent)
    if owns:
        main, rot, ids = packed.split((heads*latent, heads*64, 2*indices.size(-1)), dim=1)
        all_out = call(q_nope=main.view(-1, heads, latent), q_rope=rot.view(-1, heads, 64),
                       kv=kv, indices=ids.view(torch.int32).view(WIDTH*rows, 1, -1),
                       **options).reshape(WIDTH*rows, heads, latent).contiguous()
        if all_out.dtype != torch.bfloat16:
            raise RuntimeError('Expected BF16 attention output')
    else:
        all_out = q_nope.new_zeros((WIDTH*rows, heads, latent))
    # Each row has exactly one producer. The other seven add zero.
    result = all_out.new_empty(out_shape)
    comm.reduce_scatter(result, all_out)
    return result.unsqueeze(0)


def install(register, get_group):
    """Register before model imports. get_group returns (local rank, communicator)."""
    placement = {}
    seen = set()

    def sizing(mod):
        cls = mod.DefaultPoolConfigurator
        base = cls._compute_cell_size

        @functools.wraps(base)
        def compute(self, kvc, num_layers, *args, **kw):
            size = base(self, kvc, num_layers, *args, **kw)
            if kvc.is_draft_worker or not kvc.use_mla_backend or num_layers != LAYERS:
                return size
            if size != DENSE_BYTES:
                raise RuntimeError(f'Unsupported physical KV cell size {size}')
            # Extra alignment and the leading page cost are separately covered.
            return LOCAL_BYTES + 16
        cls._compute_cell_size = compute

    def pools(mod):
        import torch
        cls = mod.DSATokenToKVPool
        base = cls._create_buffers
        account = cls.get_kv_size_bytes

        def allocate(pool):
            if pool.layer_num != LAYERS:
                return base(pool)
            if (pool.kv_cache_dim != LATENT_BYTES or not pool.dsa_kv_cache_store_fp8
                    or pool.store_dtype != torch.uint8):
                raise RuntimeError(f'Unexpected DSA store {pool.kv_cache_dim} {pool.store_dtype}')
            pos, comm = get_group()
            if not 0 <= pos < WIDTH or comm.world_size != WIDTH or comm.rank != pos:
                raise RuntimeError('Attention group mismatch')
            n = pool.size + pool.page_size
            # A write-only scratch region for non-resident layers. Separate
            # aligned base addresses identify each view. It is never used for
            # attention or as a source of persistent state. GPU stream ordering
            # between successive layers is required.
            def buffer(count):
                return torch.zeros((count, 1, LATENT_BYTES), dtype=pool.store_dtype, device=pool.device)
            scratch = buffer(n + 8*LAYERS)
            pool.kv_buffer = []
            for index in range(LAYERS):
                local = owner(index) == pos
                buf = buffer(n) if local else scratch.narrow(0, 8*index, n)
                pool.kv_buffer.append(buf)
                placement[buf.data_ptr()] = (index, pos, comm)
            pool._owned_savings = ((LAYERS-OWNED-1)*n - 8*LAYERS)*LATENT_BYTES
            print(f'OwnerCache slot={pos} layers={OWNED} logical={pool.size} latent={LATENT_BYTES} index={INDEX_BYTES}', flush=True)

        def allocated(pool):
            return account(pool) - getattr(pool, '_owned_savings', 0)
        cls._create_buffers = allocate
        cls.get_kv_size_bytes = allocated

    def intercept(name):
        def patch(mod):
            func = getattr(mod, name)

            @functools.wraps(func)
            def dispatch(q_nope, q_rope, kv, indices, *args, **kwargs):
                rec = placement.get(kv.data_ptr())
                if rec is None:
                    if placement and kv.shape[-1] == LATENT_BYTES:
                        raise RuntimeError('Unregistered DSA layer storage')
                    return func(q_nope, q_rope, kv, indices, *args, **kwargs)
                if args:
                    raise RuntimeError('Unexpected positional options')
                layer, pos, comm = rec
                if (name, layer) not in seen:
                    seen.add((name, layer))
                    print(f'OwnerAttention method={name} layer={layer} owner={owner(layer)} slot={pos}', flush=True)
                return exchange(func, pos, comm, q_nope, q_rope, kv, indices, owner(layer) == pos, **kwargs)
            setattr(mod, name, dispatch)
        return patch

    register('sglang.srt.model_executor.pool_configurator', sizing)
    register('sglang.srt.mem_cache.memory_pool', pools)
    register('sglang.kernels.ops.attention.dsa.triton_sparse_mla', intercept('triton_sparse_mla_fwd'))
    register('sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode', intercept('triton_sparse_mla_decode_splitk'))

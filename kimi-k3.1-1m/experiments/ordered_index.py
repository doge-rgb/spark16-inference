"""Opt-in exact DSA selection for the pinned v2 kernels.

Use the smallest *logical* positions for scores tied at the kth boundary.
Optionally consume the selected set in chronological order before translating
positions to KV slots. Pages may be reassigned between requests.
"""


def logical_order(ids):
    # A padding position must stay after the valid keys. No device scalar reads.
    sentinel = (1 << 31) - 1
    ordered = ids.masked_fill(ids < 0, sentinel).sort(dim=-1).values
    return ordered.masked_fill_(ordered == sentinel, -1)


def map_pages(ids, table, page_size, row_map=None):
    """Gather only selected pages, never expand the history to one entry per key."""
    import torch
    if (page_size <= 0 or page_size & (page_size - 1) or ids.ndim != 2
            or table.ndim != 2 or table.dtype != torch.int32 or ids.dtype != torch.int32):
        raise ValueError("unsupported page layout")
    rows = ids.shape[0]
    if row_map is None:
        if table.shape[0] not in (1, rows):
            raise ValueError("missing batch mapping")
        table = table.expand(rows, -1)
    elif row_map.numel() != rows:
        raise ValueError("wrong batch mapping")
    pages = ids.clamp_min(0) >> (page_size.bit_length() - 1)
    if row_map is None:
        base = table.gather(1, pages.long())
    else:
        base = table[row_map.reshape(-1, 1).long(), pages.long()]
    return torch.where(ids < 0, -1, base * page_size + (ids & (page_size - 1)))


def ordered_union(values, ids):
    """Sort the union by logical position so a tie never depends on sender rank."""
    pos, perm = ids.sort(dim=1)
    return values.gather(1, perm), pos


def paged_positions(ops, logits, lengths, topk, page_size, plan):
    """Return logical indices, including any valid speculative tail.

    The deterministic clustered kernel has a 20-bit index field. For a
    wider score allocation use a single independent selection per row
    with the original device lengths. The aligned rows start at column 0
    and these scores have no other consumer. Do not subdivide a row or
    introduce a second, derived length array late in a CUDA graph.
    """
    import torch
    rows, width = logits.shape
    if (not 0 < topk <= 2048 or not 0 < width <= (1 << 20) + 4096 or
            lengths.shape != (rows,) or lengths.dtype != torch.int32 or
            logits.dtype != torch.float32 or logits.stride(1) != 1 or logits.stride(0) % 4):
        raise ValueError("unsupported deterministic row layout")
    out = logits.new_empty((rows, topk), dtype=torch.int32)
    if width > (1 << 20):
        ops.topk_transform_ragged_v2(logits, lengths, out_offsets=torch.zeros_like(lengths),
                                     out_indices=out, deterministic=True)
    else:
        ops.topk_transform_paged_v2(logits, lengths, None, out, page_size, plan,
                                    deterministic=True)
    return out


def install(register, order=True):
    """Apply only to the selected process. Keep the backend's original guards."""
    def patch(mod):
        import torch
        from sglang.kernels.ops.attention.dsv4 import topk as ops
        seen = set()

        def result(logical, path):
            if path not in seen:
                print("OrderedIndex method=" + path + " ordered=" + str(int(order)), flush=True)
                seen.add(path)
            return logical_order(logical) if order else logical

        def paged(logits, lengths, topk, attn_metadata):
            if attn_metadata.topk_v2_plan is None or not 0 < topk <= 2048:
                raise ValueError("unexpected paged plan")
            size = attn_metadata.page_size
            out = paged_positions(ops, logits, lengths, topk, size, attn_metadata.topk_v2_plan)
            return map_pages(result(out, "paged"), attn_metadata.real_page_table, size)

        def select(logits, lengths, topk, offsets, starts):
            if not 0 < topk <= 2048:
                raise ValueError("unexpected top-k")
            out = logits.new_empty((logits.shape[0], topk), dtype=torch.int32)
            ops.topk_transform_ragged_v2(logits, lengths, out_offsets=offsets,
                                         out_indices=out, row_starts=starts, deterministic=True)
            return out

        def packed(logits, lengths, topk, attn_metadata, row_starts, row_to_batch=None):
            out = select(logits, lengths, topk, torch.zeros_like(lengths), row_starts.int())
            return map_pages(result(out, "packed"), attn_metadata.real_page_table,
                             attn_metadata.page_size, row_to_batch)

        def ragged(logits, lengths, topk, topk_indices_offset, row_starts):
            out = select(logits, lengths, topk, topk_indices_offset, row_starts)
            return result(out, "ragged")

        for name, fn in (("packed", packed), ("paged", paged), ("ragged", ragged)):
            attr = "_topk_transform_v2_" + name
            if not callable(getattr(mod, attr, None)):
                raise ValueError("unrecognized DSA backend")
            setattr(mod, attr, fn)

    register("sglang.srt.layers.attention.dsa.dsa_topk_backend", patch)

"""Score contiguous groups of prefill rows directly from FP8 pages.

Only single-sequence, aligned groups are considered. The caller owns the
causal row lengths and the unmodified deterministic top-k. This component
does not gather across ranks or choose a serving default.
"""
from math import ceil


def row_plan(columns, rows, native_rows, strategy):
    if (any(type(n) is not int for n in (columns,rows,native_rows))
            or not 2048 <= columns <= 1048576 or rows not in (16,32,64,128)
            or not 1 <= native_rows <= rows):
        raise ValueError("unsupported single-sequence extent")
    if strategy == "native":
        size = native_rows
    else:
        if strategy not in ("compact","balanced","wide"):
            raise ValueError("unknown chunk policy")
        # The original packed K+scale slab is no longer live. Reserve at
        # least the equivalent of one score row for metadata and alignment.
        # Round downward so the score slab and the temporary page table stay
        # below the original score plus packed-key allocation.
        extra = {"compact":0,"balanced":16,"wide":32}[strategy]
        size = min(rows, native_rows + extra) // 8 * 8
        limit = (native_rows * 4 + 132) * columns
        while size and 4*size*ceil(columns/256)*256 + 4*ceil(columns/64)*(size//8) > limit:
            size -= 8
        if not size:
            raise ValueError("use the native fallback for a smaller scratch budget")
    return [(i,min(i+size,rows)) for i in range(0,rows,size)]


def score_block(q, weights, bank, physical_pages, lengths, columns, sms,
                score, schedule):
    """Return the raw FP32 scores for a block. Invalid columns are unspecified.

    All indices must already belong to one admitted request. The caller must
    keep the physical page mapping and lengths valid through selection.
    """
    import torch
    n = len(q)
    pages = (columns+63)//64
    if (type(columns) is not int or not 2048 <= columns <= 1048576 or
            not 8 <= n <= 128 or n%8 or q.shape!=(n,32,128) or
            q.dtype!=torch.float8_e4m3fn or weights.shape!=(n,32) or
            weights.dtype!=torch.float32 or bank.ndim!=2 or bank.shape[1]!=8448 or
            bank.dtype!=torch.uint8 or physical_pages.ndim!=2 or
            physical_pages.shape[0]!=1 or physical_pages.shape[1]<pages or
            physical_pages.dtype!=torch.int32 or lengths.shape!=(n,) or
            lengths.dtype!=torch.int32 or not q.is_cuda or
            any(v.device!=q.device or not v.is_contiguous()
                for v in (q,weights,bank,physical_pages,lengths))):
        raise ValueError("use the native path for this layout")
    ctx=lengths.view(-1,8)
    table=physical_pages[:,:pages].expand(n//8,-1).contiguous()
    plan=schedule(ctx,64,sms)
    result=score(q.view(-1,8,32,128),bank.view(-1,64,1,132),weights,
                 ctx,table,plan,pages*64,clean_logits=False)
    if result.shape!=(n,pages*64) or result.dtype!=torch.float32:
        raise ValueError("unexpected score layout")
    return result

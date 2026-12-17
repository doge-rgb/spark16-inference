"""Two full copies of each 1M attention layer, with disjoint prefill rows.

For eight participants that already gather six query heads each. Keep the
same joined 48-head CUDA kernel and reduce-scatter. The caller must store
identical latent rows, resolve top-k in the same logical order, and leave
the original owner in charge of verification. No collective is created here.
"""


def layer_slots(layer):
    if type(layer) is not int or not 0 <= layer < 24:
        raise ValueError("invalid sparse layer")
    # Positions 0 and 1 keep the three original layers. Each of 2..7
    # holds four additional layers. Opposite parity prevents a collision.
    return layer % 8, 2 + ((layer + 1) % 6)


def resident_layers(slot):
    if type(slot) is not int or not 0 <= slot < 8:
        raise ValueError("invalid slot")
    return tuple(i for i in range(24) if slot in layer_slots(i))


def charge_bytes(slot, capacity, page=64):
    if (type(capacity) is not int or type(page) is not int or page != 64
            or capacity <= 0 or capacity > 1048704 or capacity % page):
        raise ValueError("expected bounded, page-aligned capacity")
    return (len(resident_layers(slot)) - 3) * (capacity + page) * 656


def row_interval(layer, slot, rows, paired):
    if (type(rows) is not int or not 1 <= rows <= 4096 or type(paired) is not bool
            or type(slot) is not int or not 0 <= slot < 8):
        raise ValueError("invalid chunk or group")
    primary, helper = layer_slots(layer)
    # Both halves must use the same unsplit path as the 48-head reference.
    # A 32-row half gives 96 query blocks, above the 48-SM dispatch point.
    middle = (rows + 1) // 2 if paired and rows >= 64 else rows
    if slot == primary:
        return 0, middle
    if slot == helper and middle < rows:
        return middle, rows
    return 0, 0


def joined_part(call, gathered, kv, indices, first, end, **options):
    """Return sender-major BF16 pieces with exactly one producer per row."""
    import torch

    rows = gathered.size(1)
    if (gathered.shape != (8, rows, 6, 576) or gathered.dtype != torch.bfloat16
            or indices.ndim != 3 or indices.shape[:2] != (rows, 1)
            or indices.dtype != torch.int32 or not 1 <= indices.size(-1) <= 2048
            or kv.ndim != 3 or kv.shape[1:] != (1, 656)
            or kv.dtype not in (torch.uint8, torch.float8_e4m3fn)
            or not 0 <= first <= end <= rows or not 1 <= rows <= 4096
            or (first == end and first != 0)
            or (0 < end - first < rows and (rows < 64 or
                (first, end) not in ((0, (rows + 1) // 2), ((rows + 1) // 2, rows))))
            or options.get("return_lse") or options.get("topk_length") is not None
            or options.get("lengths") is not None or options.get("d_v", 512) != 512):
        raise ValueError("unsupported joined prefill")
    shape = (8, rows, 6, 512)
    n = end - first
    if not n:
        return gathered.new_zeros(shape)
    q = gathered[:, first:end].transpose(0, 1).reshape(n, 48, 576)
    out = call(q_nope=q[..., :512], q_rope=q[..., 512:], kv=kv,
               indices=indices[first:end], **options)
    if out.shape != (1, n, 48, 512) or out.dtype != gathered.dtype:
        raise RuntimeError("unexpected attention output")
    part = out.view(n, 8, 6, 512).transpose(0, 1)
    if n == rows:
        return part.contiguous()
    pieces = gathered.new_zeros(shape)
    pieces[:, first:end].copy_(part)
    return pieces

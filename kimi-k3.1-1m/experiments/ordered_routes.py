"""Stable token order inside each already aligned Marlin expert.

This experiment consumes local int32 gates, including the inactive expert -1.
It does not change the gate, expert assignment, block size or weight format.
It requires the pinned +1 bucket convention, nondecreasing expert blocks,
right padding, and one entry for every token/expert pair. These properties
must be checked before integration. The operation stays on the caller stream.
"""


def key_bits(routes, buckets):
    if not 1 <= routes <= 65536 or not 1 <= buckets <= 8192:
        raise ValueError("unsupported route count or bucket count")
    bits = routes.bit_length()
    if (buckets << bits) >= 1 << 31:
        raise ValueError("overflow")
    return bits


def ordered_slots(topk_ids, block_m, num_experts, alignment):
    """Canonicalize the first array returned by moe_align_block_size."""
    import torch
    token, expert, counts = alignment
    n = topk_ids.numel()
    if (topk_ids.ndim != 2 or topk_ids.shape[-1] != 16 or
            block_m not in (8, 16, 32, 48, 64) or num_experts not in (448, 896) or
            any(t.dtype != torch.int32 or t.device != topk_ids.device or not t.is_contiguous()
                for t in (topk_ids, token, expert, counts)) or
            token.ndim != 1 or expert.ndim != 1 or counts.shape != (1,) or
            token.numel() < n or expert.numel() * block_m < token.numel()):
        raise ValueError("unsupported Marlin alignment")
    bits = key_bits(n, num_experts + 1)
    idx = torch.arange(token.numel(), device=token.device, dtype=torch.int32)
    bucket = expert[(idx // block_m).long()] + 1
    # Ignore uninitialized block descriptors beyond the padded extent.
    key = (bucket << bits) | token
    key = torch.where(idx < counts[0], key, ((num_experts + 1) << bits) | n)
    ordered = key.sort().values & ((1 << bits) - 1)
    return ordered, expert, counts


class LocalAlignment:
    """Opt-in SM121 component. Validate the error word after each diagnostic run.

    The caller owns the loaded library. Inputs must already be mapped to the
    local 448 experts. A nonzero status invalidates the entire trial.
    """
    def __init__(self, library):
        import ctypes
        import torch
        if torch.cuda.get_device_capability() != (12, 1) or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("initialize on SM121 before capture")
        self.device = torch.cuda.current_device()
        self.library = library
        ptr, i = ctypes.c_void_p, ctypes.c_int
        library.align_local.restype = i
        library.align_local.argtypes = [ptr, i, i, i, ptr, ptr, ptr, ptr, ptr, ptr]

    def __call__(self, ids, block_m, num_experts):
        import torch
        if (torch.cuda.current_device() != self.device or not ids.is_cuda or
                ids.device.index != self.device or ids.ndim != 2 or ids.shape[1] != 16 or
                ids.dtype != torch.int32 or not ids.is_contiguous() or
                not 1 <= ids.shape[0] <= 4096 or block_m not in (8, 16, 32, 48, 64) or
                num_experts not in (448, 896)):
            raise ValueError("unexpected local expert layout")
        n = ids.numel()
        capacity = min(n * block_m, n + (num_experts + 1) * (block_m - 1))
        capacity = (capacity + 3) // 4 * 4
        token = ids.new_empty(capacity)
        expert = ids.new_empty((capacity + block_m - 1) // block_m)
        padded = ids.new_empty(1)
        scratch = ids.new_empty(n + 512 * ((n + 255) // 256))
        status = ids.new_zeros(1)
        rc = self.library.align_local(ids.data_ptr(), n, block_m, capacity, token.data_ptr(),
                                      expert.data_ptr(), padded.data_ptr(), scratch.data_ptr(),
                                      status.data_ptr(), torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"route alignment CUDA status {rc}")
        return (token, expert, padded), status

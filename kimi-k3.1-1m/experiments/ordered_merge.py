"""Opt-in exact selection for one eight-row verification graph.

The pinned runtime must compile ordered_merge.cu for SM121, then supply the
loaded library before graph capture. This module neither owns nor creates any
communication resources. Every call runs on the current PyTorch stream.
"""
import ctypes as C


class OrderedMerge:
    def __init__(self, lib):
        import torch
        if torch.cuda.is_current_stream_capturing() or torch.cuda.get_device_capability() != (12, 1):
            raise RuntimeError("prepare the SM121 library before capture")
        ptr, integer, size = C.c_void_p, C.c_int, C.c_size_t
        for name, args in {
            "merge_init": [C.POINTER(size), C.POINTER(integer)],
            "merge_sort": [ptr, ptr, ptr, ptr, size, ptr],
            "merge_arrange": [ptr, ptr, ptr, ptr],
            "merge_map": [ptr, ptr, ptr, ptr, ptr, integer, integer, ptr, ptr],
        }.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, integer
        count, shared = size(), integer()
        self._check(lib.merge_init(C.byref(count), C.byref(shared)))
        if not (0 < count.value < 64 * (1 << 20)) or not 0 < shared.value <= 99 * 1024:
            raise RuntimeError("unsupported workspace")
        self.tmp_bytes = count.value
        self.shared_bytes = shared.value
        self.library = lib
        self.device = torch.cuda.current_device()

    @staticmethod
    def _check(rc):
        if rc:
            raise RuntimeError(f"merge CUDA status {rc}")

    def _validate(self, lengths, table, source, shape, alignment):
        import torch
        if (torch.cuda.current_device() != self.device or
                any(not x.is_cuda or x.device.index != self.device or x.dtype != torch.int32
                    for x in (lengths, table, source)) or
                tuple(source.shape) != shape or source.data_ptr() % alignment or
                not source.is_contiguous() or not lengths.is_contiguous() or
                lengths.numel() != 8 or table.ndim != 2 or table.shape[0] not in (1, 8) or
                not 1 <= table.shape[1] <= 16448 or table.stride(1) != 1 or
                table.stride(0) >= 1 << 31):
            raise ValueError("invalid single-sequence layout")
        return torch.cuda.current_stream().cuda_stream

    def _map(self, picked, positions, keys, lengths, table, stream):
        output = table.new_empty((8, 2048))
        stride = 0 if table.shape[0] == 1 else table.stride(0)
        self._check(self.library.merge_map(picked, positions, keys, lengths.data_ptr(),
                                           table.data_ptr(), stride, table.shape[1],
                                           output.data_ptr(), stream))
        return output

    def chronological(self, logical, lengths, table):
        stream = self._validate(lengths, table, logical, (8, 2048), 4)
        return self._map(logical.data_ptr(), None, None, lengths, table, stream)

    def select(self, candidates, lengths, table, algorithm):
        import torch
        stream = self._validate(lengths, table, candidates, (8, 8, 2048, 2), 8)
        if algorithm == "keys":
            keys = candidates.new_empty((8, 16384), dtype=torch.int64)
            sorted_keys = torch.empty_like(keys)
            tmp = candidates.new_empty(self.tmp_bytes, dtype=torch.uint8)
            self._check(self.library.merge_sort(candidates.data_ptr(), keys.data_ptr(),
                        sorted_keys.data_ptr(), tmp.data_ptr(), self.tmp_bytes, stream))
            return self._map(None, None, sorted_keys.data_ptr(), lengths, table, stream)
        if algorithm == "positions":
            from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_v2
            values = candidates.new_empty((8, 16384), dtype=torch.float32)
            positions = candidates.new_empty((8, 16384))
            self._check(self.library.merge_arrange(candidates.data_ptr(), values.data_ptr(),
                        positions.data_ptr(), stream))
            choices = candidates.new_empty((8, 2048))
            n = lengths.reshape(8)
            topk_transform_ragged_v2(values, n.new_full((8,), 16384),
                                     out_offsets=torch.zeros_like(n), out_indices=choices,
                                     deterministic=True)
            return self._map(choices.data_ptr(), positions.data_ptr(), None, lengths, table, stream)
        raise ValueError("unknown merge algorithm")

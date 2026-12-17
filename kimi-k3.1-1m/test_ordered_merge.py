"""Scalar checks for the two SM121 merge encodings. No CUDA dependency."""
import math
import random
import struct
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace as Obj

from experiments.ordered_merge import OrderedMerge


def float32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def key(row, value, position):
    if position < 0:
        return ((row + 1) << 53) - 1
    bits, = struct.unpack('<I', struct.pack('<f', value if value else 0.0))
    order = bits if bits & (1 << 31) else bits ^ 0x7fff_ffff
    return (row << 53) | (order << 21) | position


class Encoding(unittest.TestCase):
    def test_signed_float_and_padding(self):
        r = random.Random(1306)
        edge = [-math.inf, -22, -1.001, -1, -2.**-145, -0., 0., 2.**-145, 1., 1.01, math.inf]
        entries = [(i, float32(r.choice(edge + [r.uniform(-3, 3)])), j)
                   for i in range(8) for j in list(range(2049)) + [1048576, 1048583]]
        r.shuffle(entries)
        pad = [(i, math.inf, -1) for i in range(8)]
        expected = sorted(entries + pad, key=lambda x: (x[0], x[2] < 0, -x[1], x[2]))
        ordered = sorted(entries + pad, key=lambda x: key(*x))
        self.assertEqual(ordered, expected)
        self.assertEqual(key(0, -0., 64), key(0, 0., 64))
        self.assertLess(key(5, -math.inf, 1 << 20), key(5, 0., -1))

    def test_slot_and_sender(self):
        pad = (1 << 21) - 1
        # A sender may permute its own selected IDs. An offset is local to
        # that sender, even when two senders use the same offset.
        r = random.Random(209)
        buffer = {}
        encoded = []
        for sender in range(8):
            candidates = [((p >> 6) * 8 + sender) * 64 + (p & 63) for p in range(2048)]
            if sender == 0:
                candidates[-1] = 1048583
            r.shuffle(candidates)
            for slot, pos in enumerate(candidates):
                buffer[sender, slot] = pos
                encoded.append(((pos << 11) | slot) & 0xffffffff)
        recovered = []
        for record in sorted(encoded, key=lambda x: x >> 11):
            pos = record >> 11
            recovered.append(buffer[(pos >> 6) & 7, record & 2047])
        self.assertEqual(recovered, sorted(buffer.values()))
        for slot in (0, 1, 2047):
            self.assertEqual((((-1 << 11) | slot) & 0xffffffff) >> 11, pad)

    def test_reject_wrong_layout_before_launch(self):
        m = object.__new__(OrderedMerge)
        m.device = 0
        cuda = Obj(current_device=lambda: 0, current_stream=lambda: Obj(cuda_stream=871))
        fake = Obj(cuda=cuda, int32='i32')
        def tensor(shape, addr=128):
            return Obj(is_cuda=True, dtype='i32', device=Obj(index=0),
                       is_contiguous=lambda: True, shape=shape, ndim=len(shape),
                       data_ptr=lambda: addr, stride=lambda d: (shape[1], 1)[d],
                       numel=lambda: math.prod(shape))
        with patch.dict('sys.modules', torch=fake):
            arg = tensor((8, 8, 2048, 2))
            n = tensor((8,))
            pages = tensor((1, 16385))
            self.assertEqual(m._validate(n, pages, arg, arg.shape, 8), 871)
            m.library = Mock()
            for lengths, table, data in (
                    (tensor((7,)), pages, arg), (n, tensor((1, 16449)), arg),
                    (n, tensor((2, 100)), arg), (n, pages, tensor(arg.shape, 124)),
                    (n, pages, tensor((8, 8, 2048)))):
                with self.assertRaises(ValueError):
                    m.select(data, lengths, table, 'keys')
            with self.assertRaises(ValueError):
                m.select(arg, n, pages, 'unchecked')
            self.assertFalse(m.library.mock_calls)


if __name__ == '__main__':
    unittest.main()

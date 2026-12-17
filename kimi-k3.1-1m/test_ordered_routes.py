"""Scalar layout checks for deterministic expert alignment."""
from collections import defaultdict
import random
from types import SimpleNamespace as Bag
import unittest
from unittest.mock import Mock, patch

from experiments.ordered_routes import LocalAlignment, key_bits


def cpu(groups, block):
    pad = len(groups)
    buckets = defaultdict(list)
    for i, e in enumerate(groups):
        buckets[e].append(i)
    tokens, experts = [], []
    for e, tokens_for_e in sorted(buckets.items()):
        width = (len(tokens_for_e) + block - 1) // block
        experts.extend([e] * width)
        tokens.extend(tokens_for_e + [pad] * (width * block - len(tokens_for_e)))
    return tokens, experts


def tile_reference(ids, block):
    bins = 449
    hist = []
    partial = []
    for i in range(0, len(ids), 256):
        row = [0] * bins
        hist.append(row)
        for e in ids[i:i + 256]:
            b = e + 1
            partial.append((b << 8) | row[b])
            row[b] += 1
    n = 0
    for b in range(bins):
        for row in hist:
            n, row[b] = n + row[b], n
        n = (n + block - 1) // block * block
    out = [len(ids)] * n
    experts = [None] * (n // block)
    for i, code in enumerate(partial):
        b = code >> 8
        position = hist[i // 256][b] + (code & 255)
        out[position] = i
        if position % block == 0:
            experts[position // block] = b - 1
    return out, experts


class Routes(unittest.TestCase):
    def test_cpu_groups(self):
        rng = random.Random(1027)
        for n in (1, 8, 15, 16, 17, 128, 512, 1024, 4096):
            for block in (8, 16, 32, 48, 64):
                for ids in ([-1] * (16 * n), [447] * (16 * n),
                            [rng.randrange(-1, 448) if i % 2 else -1 for i in range(n * 16)]):
                    expected, experts = cpu(ids, block)
                    self.assertEqual(tile_reference(ids, block), (expected, experts))
                    cap = min(len(ids) * block, len(ids) + 449 * (block - 1))
                    self.assertLessEqual(len(expected), cap)
                    self.assertLess(len(ids), 1 << key_bits(len(ids), 897))

    def test_invalid_layout(self):
        for n, buckets in ((0, 1), (65537, 1), (3, -1), (7, 8193)):
            with self.assertRaises(ValueError):
                key_bits(n, buckets)
        op = object.__new__(LocalAlignment)
        op.device = 0
        op.library = Mock()
        fake = Bag(cuda=Bag(current_device=lambda: 0), int32="i32")
        with patch.dict('sys.modules', torch=fake):
            for shape, block, experts in (((1, 8), 8, 896), ((4097, 16), 8, 896),
                                          ((10, 16), 12, 448), ((2, 16), 64, 449)):
                ids = Bag(device=Bag(index=0), is_cuda=True, dtype='i32', ndim=2,
                          shape=shape, is_contiguous=lambda: True)
                with self.assertRaises(ValueError):
                    op(ids, block, experts)
        self.assertFalse(op.library.mock_calls)


if __name__ == '__main__':
    unittest.main()

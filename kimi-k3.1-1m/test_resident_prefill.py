import unittest
from experiments.resident_prefill import joined_prefill_splits


class Shim:
    _PREFERRED_BLOCK_K = 64

    @staticmethod
    def _cu_count(device):
        return device

    @staticmethod
    def _kv_splits_heuristic(rows, heads, block, num_cu, target_wg_per_cu, max_kv_splits):
        if (heads, block, num_cu, target_wg_per_cu) != (48, 16, 48, 1.0):
            raise ValueError("wrong reference")
        useful = max(1, min(max_kv_splits, num_cu // (3 * rows)))
        return 1 << (useful.bit_length() - 1)


class Prefill(unittest.TestCase):
    def test_tails_and_full_rows(self):
        for n, count in ((1, 16), (2, 8), (3, 4), (4, 4), (5, 2), (8, 2),
                         (9, 1), (16, 1), (17, 1), (48, 1), (49, 1),
                         (128, 1), (512, 1), (1024, 1), (4096, 1)):
            self.assertEqual(joined_prefill_splits(Shim, n, 2048, 48), count)
        for width, count in ((2048, 16), (768, 8), (256, 4), (128, 2), (32, 1)):
            self.assertEqual(joined_prefill_splits(Shim, 1, width, 48), count)

    def test_outside_scope(self):
        for n, width, gpu in ((0, 128, 48), (4097, 2048, 48), (8, 0, 48),
                              (16, 2049, 48), (True, 2048, 48), (4, 128, 64)):
            with self.assertRaises(ValueError):
                joined_prefill_splits(Shim, n, width, gpu)

        class Different(Shim):
            _PREFERRED_BLOCK_K = 32

        with self.assertRaises(ValueError):
            joined_prefill_splits(Different, 8, 2048, 48)

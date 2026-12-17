from unittest import TestCase
from experiments.dense_verify import reference_splits


class SplitPolicy(TestCase):
    def test_reference(self):
        class Ops:
            _PREFERRED_BLOCK_K = 64

            @staticmethod
            def _cu_count(device):
                return 48

            @staticmethod
            def _kv_splits_heuristic(t, h, block, num_cu, target_wg_per_cu, max_kv_splits):
                n = max(1, min(max_kv_splits, int(num_cu * target_wg_per_cu) // (t * (h // block))))
                return 1 << (n.bit_length() - 1)

        self.assertEqual(reference_splits(Ops, 8, 2048, None), 2)
        self.assertEqual(reference_splits(Ops, 4, 2048, None), 4)
        with self.assertRaises(ValueError):
            reference_splits(Ops, 8, 1024, None)
        with self.assertRaises(ValueError):
            reference_splits(Ops, 128, 2048, None)

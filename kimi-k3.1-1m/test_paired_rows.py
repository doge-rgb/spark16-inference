from unittest import TestCase
from experiments.paired_rows import charge_bytes, layer_slots, resident_layers, row_interval


class PairedRows(TestCase):
    def test_placement(self):
        pools = [resident_layers(i) for i in range(8)]
        self.assertEqual(list(map(len, pools)), [3, 3, 7, 7, 7, 7, 7, 7])
        for layer in range(24):
            owner, helper = layer_slots(layer)
            self.assertEqual(owner, layer % 8)
            self.assertNotEqual(owner, helper)
            self.assertEqual([i for i, pool in enumerate(pools) if layer in pool],
                             sorted((owner, helper)))
        for slot in range(8):
            expected = (1048704 + 64) * 656 * (0 if slot < 2 else 4)
            self.assertEqual(charge_bytes(slot, 1048704), expected)

    def test_coverage(self):
        for length in (1, 8, 32, 63, 64, 65, 128, 255, 512, 769, 1024, 2048, 4096):
            for layer in range(24):
                for enabled in (True, False):
                    ranges = [row_interval(layer, i, length, enabled) for i in range(8)]
                    effective = sorted((a, b) for a, b in ranges if a != b)
                    self.assertEqual(effective[0][0], 0)
                    self.assertEqual(effective[-1][1], length)
                    self.assertEqual(ranges[layer % 8], effective[0])
                    if enabled and length >= 64:
                        self.assertEqual(len(effective), 2)
                        self.assertEqual(effective[1][0], effective[0][1])
                        self.assertGreaterEqual(length - effective[1][0], 32)
                    else:
                        self.assertEqual(effective, [(0, length)])

    def test_contract(self):
        for layer in (-1, True, 24, 3.0):
            with self.assertRaises(ValueError):
                layer_slots(layer)
        for args in ((0, 0, 1, 1), (0, 8, 65, True), (0, 1, 0, False), (1, 0, 4097, True)):
            with self.assertRaises(ValueError):
                row_interval(*args)
        for args in ((-1, 1048704), (2, 1048705), (1, 4097), (2, 0), (4, 8192, 16)):
            with self.assertRaises(ValueError):
                charge_bytes(*args)

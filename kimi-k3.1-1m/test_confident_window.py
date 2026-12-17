from hashlib import sha256
import math
import unittest

from experiments.confident_window import (
    decisions_report, score_shadow, survival_choice, POLICY_WIDTHS,
)


class ConfidenceTrial(unittest.TestCase):
    def test_expected_positions(self):
        for probability, width in [(.08, 2), (.35, 4), (.52, 6), (.94, 8)]:
            self.assertEqual(survival_choice([probability] * 7), width)
        for k in range(128):
            block = [(k >> i) & 1 for i in range(7)]
            n = next((i + 1 for i, a in enumerate(block) if not a), 8)
            self.assertEqual(survival_choice(block), ((n + 1) // 2) * 2)
        self.assertEqual(survival_choice([0.] * 7, costs=[5] * 4), 8)
        self.assertEqual(survival_choice([1., 0., 1., 1., 1., 1., 1.]), 2)

    def test_rejection(self):
        for v in [math.nan, math.inf, -1., 1.1, True, "0.5"]:
            with self.assertRaises(ValueError):
                survival_choice([.6] * 6 + [v])
        for costs in [[], [1, 2, 3], [0, 1, 2, 3], [1, 2, 3, math.inf]]:
            with self.assertRaises(ValueError):
                survival_choice([.6] * 7, costs=costs)
        with self.assertRaises(ValueError):
            survival_choice([.6] * 6)

    def test_release(self):
        planned = list(POLICY_WIDTHS)
        a = decisions_report(planned, [8] * 4, [7, 1, 6], shadow=True, masked=True)
        self.assertEqual((a['plans'], a['settled'], a['pending'], a['assignments']), (4, 3, 8, 368))
        self.assertEqual(a['ordered'], sha256(bytes([2,8,7,4,8,1,6,8,6,8,8,255])).hexdigest())
        row = score_shadow(a['joint'])
        self.assertEqual((row['full_positions'], row['capped_positions'], row['changed_starts']), (17, 10, 2))
        self.assertAlmostEqual(row['required_saving_fraction'], 7/17)
        r = decisions_report(planned, planned, [1, 2, 5, 0], shadow=False, masked=False)
        self.assertEqual(r['pending'], 0)
        self.assertEqual(r['assignments'], 0)
        other = decisions_report(planned[::-1], planned[::-1], [0, 5, 2, 1], shadow=False, masked=False)
        self.assertEqual(r['joint'], other['joint'])
        self.assertNotEqual(r['ordered'], other['ordered'])

    def test_invalid_commit(self):
        for args in [([4], [4], [4]), ([0], [8], [1]), ([2, 6], [2, 6], []),
                     ([6], [6], [-1]), ([4], [8], [2]), ([4], [], [0]), ([4], [4], [True])]:
            with self.assertRaises(ValueError):
                decisions_report(*args, shadow=False, masked=False)
        with self.assertRaises(ValueError):
            decisions_report([6], [6], [3], shadow=True, masked=False)
        with self.assertRaises(ValueError):
            score_shadow([[0] * 8 for _ in range(4)])

import unittest

from experiments.verify_budget import capped_lengths, latency_budget


class VerifyBudget(unittest.TestCase):
    def test_bounds(self):
        for hist, expected in (([50], [1]*5), ([0]*7+[5], [1,2,4,6,8])):
            result = capped_lengths(hist, 133.5)
            self.assertEqual([v["positions_per_round"] for v in result.values()], expected)
            self.assertEqual(result[7]["equal_rate_ms"], 133.5)
            self.assertEqual(result[7]["required_reduction_pct"], 0)
        result = capped_lengths([5,7,4,1,1], 133.)
        self.assertEqual(result[7]["positions_per_round"], 40/18)
        self.assertAlmostEqual(result[3]["equal_rate_ms"], 133*39/40)
        self.assertAlmostEqual(result[5]["required_reduction_pct"], 0.)

    def test_budget(self):
        result=latency_budget(419,17.024881,115,133.72,30)
        self.assertAlmostEqual(result["saved_seconds_needed"],3.058214,places=6)
        self.assertAlmostEqual(result["max_mean_step_ms"],107.127,places=3)
        self.assertFalse(latency_budget(10,4.,1,110.,30)["can_meet_by_reducing_step_alone"])
        self.assertIsNone(latency_budget(10,4.,1,110.,30)["max_mean_step_ms"])
        self.assertEqual(latency_budget(40,1.,1,100.,30)["saved_seconds_needed"],0.)

    def test_reject_incomplete(self):
        for h in ([],[0],[-1,4],[1]*9,[1.0]):
            with self.assertRaises(ValueError):capped_lengths(h,130.)
        with self.assertRaises(ValueError):latency_budget(414,17.,120,145.,30)


if __name__=='__main__':unittest.main()

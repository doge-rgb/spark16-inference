from copy import deepcopy
from random import Random
import unittest
from experiments.round_history import round_history, valid_counts


class HistoryRounds(unittest.TestCase):
    def test_committed_only(self):
        seq=list(range(1,13))
        r=round_history(seq+seq[:3],seq[3:],[0]*8)
        self.assertTrue(valid_counts(r))
        self.assertEqual(r['trials'][0],[0,4,8,7,0,28,0])
        self.assertEqual(r['oracle_extra'],28)
        # A changed uncommitted future can affect the score, never the offer.
        b=round_history(seq+seq[:3],[4,91,92,93,94,95,96,97,98],[7])
        self.assertEqual(b['trials'][0],[0,4,1,0,1,0,7])
        self.assertTrue(valid_counts(b))
        for i in range(7):
            z=deepcopy(b)
            z['trials'][0][i]=-1
            self.assertFalse(valid_counts(z))

    def test_after_matching_head(self):
        r=round_history([1,2,3,4,5,6,7,8,9,10,0,1,2],[3,4,5,6,7,8,9,10,11],[1,5])
        self.assertEqual(r['trials'][4][3],1)
        self.assertTrue(valid_counts(r))

    def test_never_advance_after_stop(self):
        for ids,hist in [([1], [2]),([1,2,3],[0]),([1,2],[0,1]),([1],[8])]:
            with self.assertRaises(ValueError):
                round_history([0],ids,hist)
        self.assertTrue(valid_counts(round_history([1],[2],[])))
        self.assertTrue(valid_counts(round_history([1],[2,3],[7])))

    def test_overlapping_repeats(self):
        rng=Random(45)
        for _ in range(120):
            history=[rng.randrange(4) for i in range(90)]
            hist=[rng.randrange(8) for i in range(10)]
            n=1+len(hist)+sum(hist)-rng.randrange(1+hist[-1])
            r=round_history(history,history[:n],hist)
            self.assertTrue(valid_counts(r))

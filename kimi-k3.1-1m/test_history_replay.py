import random
from unittest import TestCase
from experiments.history_replay import HistoryIndex, opportunity


def brute(past, proposed):
    query = (past + proposed)[-24:]
    winners = []
    for end in range(4, len(past)):
        if past[end - 4:end] != query[-4:]:
            continue
        best = max(k for k in range(4, min(end, len(query)) + 1)
                   if past[end-k:end] == query[-k:])
        winners.append((best, end))
    if not winners:
        return 0, ()
    length, at = max(winners[-8:])
    return length, tuple(past[at:at + 7 - len(proposed)])


class Replay(TestCase):
    def test_unseen_and_rejected(self):
        engine = HistoryIndex([1, 2, 3, 4])
        self.assertEqual(engine.match(), (0, ()))
        engine.append([9, 1, 2, 3])
        before = engine.tokens.copy()
        self.assertEqual(engine.match([4]), (4, (9, 1, 2, 3)))
        self.assertEqual(engine.tokens, before)
        self.assertEqual(engine.match(), (0, ()))
        with self.assertRaises(ValueError):
            engine.append([5, -1])
        self.assertEqual(engine.tokens, before)

    def test_coverage(self):
        rng = random.Random(143)
        index = HistoryIndex()
        seen = []
        for i in range(567):
            token = rng.randrange(2 if i < 300 else 4)
            seen.append(token)
            index.append([token])
            for size in (0, 1, 3, 6):
                extra = [rng.randrange(2) for _ in range(size)]
                self.assertEqual(index.match(extra), brute(seen, extra))

    def test_edges(self):
        self.assertEqual(opportunity([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])["by_suffix"][4][1], 1)
        for past, reply in (([0] * 131072, [0, 0]), ([0], [1]), ([], [1, -3])):
            with self.assertRaises(ValueError):
                opportunity(past, reply)
        with self.assertRaises(ValueError):
            HistoryIndex().match([1] * 7)

import json
import re
import unittest
from experiments.depth_review import aligned_depth, evidence, build_depth, review_line, seals, DEPTHS


def toy(text):
    # A deterministic tokenizer model for unit tests only.
    return [token for token in re.findall(r"[a-zA-Z0-9]+|[^a-zA-Z0-9 ]", text)]


class DepthTest(unittest.TestCase):
    def test_exact(self):
        for seed in (31, 35):
            text, ids, count, pad = aligned_depth(8192, seed, "unit test", toy)
            self.assertEqual(len(ids), 8192)
            m = evidence(text, ids, seed, count, pad, toy)
            self.assertEqual(m['template_count'], 8192)
            self.assertEqual(m['intended_record_pct'], list(DEPTHS))
            self.assertEqual(len(set(m['token_offsets'])), 5)
            self.assertTrue(all(0 < i < len(ids) for i in m['token_offsets']))
            self.assertEqual(m['token_offsets'], sorted(m['token_offsets']))
            for label in seals(seed):
                self.assertNotIn(label, json.dumps(m))
                self.assertEqual(text.count(label), 1)
            self.assertEqual(text, build_depth(seed, count, pad, "unit test"))

    def test_review(self):
        seq = seals(1)
        line = "# " + " ".join(seq)
        self.assertTrue(review_line(line + "\npass", 1)['retrieved'])
        for failure in ("", line.lower(), line.replace(seq[0], seq[2]), line + " " + seq[4],
                        "# " + " ".join(reversed(seq)), "pass\n" + line):
            self.assertFalse(review_line(failure, 1)['retrieved'])
        r = review_line("# " + " ".join(reversed(seq)), 1)
        self.assertTrue(all(r['individually_correct']))
        self.assertFalse(r['ordered'])

    def test_invalid(self):
        for args in ((31, 1, -1, "x"), (-1, 8, 0, "x"), (31, 1, 0, "")):
            with self.assertRaises(ValueError):
                build_depth(*args)
        for n in (8191, 1045505):
            with self.assertRaises(ValueError):
                aligned_depth(n, 1, "x", toy)
        with self.assertRaises(ValueError):
            aligned_depth(8192, 1, "x", lambda text: [0] * 2)
        text, ids, count, pad = aligned_depth(8192, 1, "x", toy)
        with self.assertRaises(ValueError):
            evidence(text, ids, 1, count, pad, lambda text: ids)

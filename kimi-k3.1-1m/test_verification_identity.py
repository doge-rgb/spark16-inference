from types import SimpleNamespace as Item
import json
import unittest
from experiments.verification_identity import (
    digest, terminal_record, text_fields, token_digest, valid_record, compare,
)


def sample(reason="FINISH_MATCHED_TOKEN", matched=7, suffix=()):
    stop = type(reason, (), {})()
    stop.matched = matched
    return Item(eos_token_ids=[7], tokenizer=Item(eos_token_id=1, additional_stop_token_ids=[9]),
                finished_reason=stop, finished_len=3,
                origin_input_ids=[0, 4], output_ids=[8, 8, 7, *suffix],
                output_ids_through_stop=[8, 8, 7],
                sampling_params=Item(top_k=1, max_new_tokens=3, stop_token_ids=[12],
                                     stop_strs=["stop-word"], stop_regex_strs=["ab+"], ignore_eos=False))


class Evidence(unittest.TestCase):
    def test_stop(self):
        r = sample(suffix=(11, 4))
        record = terminal_record(r)
        self.assertTrue(valid_record(record) and record["consistent"] and record["greedy"])
        self.assertEqual(record["stop_kind"], 1)
        self.assertEqual(record["raw_count"] - record["kept_count"], 2)
        self.assertEqual(record["boundary"], terminal_record(sample())["boundary"])
        self.assertFalse(terminal_record(sample(matched=12))["consistent"])
        r.output_ids_through_stop[-1] = 12
        r.finished_reason.matched = 12
        self.assertEqual(terminal_record(r)["stop_kind"], 2)
        r.sampling_params.ignore_eos = True
        self.assertFalse(terminal_record(r)["consistent"])
        r.sampling_params.top_k = 8
        self.assertFalse(terminal_record(r)["greedy"])
        self.assertFalse(valid_record(dict(record, prompt=record["prompt"][:60])))
        self.assertFalse(valid_record(dict(record, extra="unsafe")))

    def test_other_ends(self):
        for kind, matched, code in [("FINISH_MATCHED_STR", "stop-word", 3),
                                    ("FINISHED_MATCHED_REGEX", "ab+", 4),
                                    ("FINISH_LENGTH", None, 5),
                                    ("FINISH_ABORT", None, 0),
                                    ("FINISH_MATCHED_STR", "unexpected", 0)]:
            r = sample(kind, matched)
            r.finished_reason.length = 3
            result = terminal_record(r)
            self.assertEqual(result["stop_kind"], code)
            self.assertEqual(result["consistent"], bool(code))
            self.assertNotIn("stop-word", json.dumps(result))

    def test_arguments(self):
        one = text_fields([("lookup", '{"a":1,"b":2}')])
        self.assertEqual(one, text_fields([("lookup", '{ "b":2, "a":1 }')]))
        self.assertNotEqual(one, text_fields([("lookup", '{"b":2,"a":2}')]))
        self.assertNotIn("lookup", json.dumps(one))
        for bad in ['{"x":1,"x":2}', '[1]', '{"v":1e309}', '{"v":NaN}']:
            with self.assertRaises(ValueError):
                text_fields([("lookup", bad)])

    def test_decision(self):
        a = dict(prompt=digest([4]), tokens=token_digest([1, 7]),
                 visible=digest([3]), boundary=digest([7]), greedy=True, input=1, output=2,
                 budget=8, reasoning=0, consistent=True, complete=True, quality=True, natural=True,
                 **text_fields([]))
        self.assertEqual(compare(a, a)["status"], "equal")
        for key in ("tokens", "arguments", "boundary", "visible"):
            self.assertEqual(compare(a, dict(a, **{key: digest([34])}))["different"], [key])
        self.assertEqual(compare(a, dict(a, input=3))["status"], "unmatched")
        self.assertEqual(compare(a, dict(a, budget=12))["status"], "unmatched")
        for field in a:
            self.assertEqual(compare(a, {k: v for k, v in a.items() if k != field})["status"],
                             "ineligible")
        self.assertEqual(compare(a, dict(a, natural=False))["status"], "ineligible")

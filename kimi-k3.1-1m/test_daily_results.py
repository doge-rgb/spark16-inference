"""Recompute the published D4 rates using only anonymous aggregates."""
import json
from pathlib import Path
import re
from statistics import median
import unittest


ROOT = Path(__file__).parent / "benchmarks"
D4 = json.loads((ROOT / "daily-d4-20261217.json").read_text())


class DailyResults(unittest.TestCase):
    def test_partitioned_runtime_pins(self):
        self.assertEqual((D4["date"], D4["profile"], D4["runtime"]),
                         ("2026-12-17", "D4", "partitioned"))
        manifest = json.loads((ROOT / D4["manifest"]).read_text())
        for key in ("target", "draft", "container", "sglang_commit"):
            self.assertEqual(D4[key], manifest[key])
        report = (ROOT / "verified-experts-20261217.md").read_text()
        for pin in (D4["target"]["commit"], D4["draft"]["commit"],
                    D4["container"], D4["sglang_commit"]):
            self.assertIn(pin, report)
        digest = re.search(r"partitioned runtime with SHA-256\s+`([0-9a-f]{64})`", report)
        self.assertIsNotNone(digest)
        self.assertEqual(D4["runtime_sha256"], digest[1])
        deployment = D4["serving"]
        for key in ("tp", "ep", "pp"):
            self.assertEqual(deployment[key], manifest["serving"][key])
        self.assertEqual((deployment["model_context"], deployment["pool_positions"],
                          deployment["active_request_limit"], deployment["prefix_reuse"]),
                         (131072, 131200, 1, True))
        self.assertEqual(deployment["verify_heads"], {"A": 48, "B": 6})
        self.assertEqual(deployment["prefill_heads"], 6)
        workload = D4["workload"]
        self.assertEqual((workload["client"], workload["version"], workload["seed"],
                          workload["temperature"], workload["reasoning"]),
                         ("OpenCode CLI", "2.5.1", 31, 0, "none"))
        self.assertEqual(workload["boundary"], "followup_process_launch_to_exit")
        self.assertEqual(workload["numerator"], "final_visible_tokens")
        self.assertFalse(workload["includes_cold_ack"])

    def test_unpaired_deployment_and_excluded_precheck(self):
        check = D4["deployment_recheck"]
        self.assertFalse(check["paired"])
        self.assertEqual((check["status"], check["arm"], check["runs"]), ("pass", "B", 1))
        self.assertEqual((check["cold_ack_s"], check["visible"], check["followup_s"]),
                         (25.41674, 419, 17.209106))
        self.assertEqual(round(check["visible"] / check["followup_s"], 2), check["visible_tps"])
        self.assertEqual(check["visible_tps"], 24.35)
        self.assertEqual(check["ranks_verified"], D4["serving"]["tp"])
        self.assertEqual(check["restored"], [0, 12864, 13056])
        self.assertEqual([n - k for n, k in zip(check["rendered"], check["restored"], strict=True)],
                         [12885, 203, 108])
        self.assertEqual(check["followup_verify_rounds"], [18, 99])
        self.assertEqual((check["retrieved"], check["read_calls"], check["file_marker"],
                          check["independent_tests"]), (3, 1, "pass", "pass"))
        prior = D4["earlier_precheck"]
        self.assertEqual(prior["status"], "partial")
        self.assertFalse(prior["paired"])
        self.assertIsNone(prior["visible_tps"])

    def test_original_five_pairs(self):
        comparison = D4["paired_comparison"]
        table = (ROOT / comparison["source"]).read_text()
        rows = re.findall(r"^\| (\d+) \| (AB|BA) \| ([\d.]+) \| ([\d.]+) \|$", table, re.M)
        pairs = comparison["pairs"]
        self.assertEqual([(int(i), order, float(a), float(b)) for i, order, a, b in rows],
                         [(i, p["order"], p["A_tps"], p["B_tps"])
                          for i, p in enumerate(pairs, 1)])
        self.assertEqual([p["order"] for p in pairs], ["AB", "BA", "AB", "BA", "AB"])
        self.assertEqual(comparison["matched"], len(pairs))
        self.assertEqual(comparison["visible"], 447)
        self.assertEqual(comparison["rendered"], [12887, 13069, 13166])
        self.assertEqual(comparison["followup_verify_rounds"], [16, 94])
        rates = {arm: round(median(p[arm + "_tps"] for p in pairs), 2) for arm in "AB"}
        self.assertEqual(rates, {"A": 27.12, "B": 28.26})
        self.assertEqual(comparison["median_visible_tps"], rates)
        ratios = [p["B_tps"] / p["A_tps"] for p in pairs]
        self.assertEqual(comparison["median_paired_gain_pct"], round(100 * (median(ratios) - 1), 2))
        self.assertEqual(comparison["median_paired_gain_pct"], 4.20)
        self.assertEqual(comparison["B_faster"], sum(r > 1 for r in ratios))
        self.assertEqual(comparison["B_faster"], 5)
        self.assertEqual(comparison["B_above_30"], sum(p["B_tps"] > 30 for p in pairs))
        self.assertEqual(comparison["B_above_30"], 0)

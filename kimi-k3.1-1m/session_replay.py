"""Replay three complete message histories, one request at a time.

Input stays in memory. Output contains only counters, durations, status
and the public profile labels. Use synthetic tasks on a trusted endpoint.
"""
import argparse
import json
from pathlib import Path
import secrets
from urllib.parse import urlsplit

from experiments.edit_history import APPEND, EDIT, PAGE
import measure

FIELDS = ("input_positions", "output_budget", "cached", "completion_tokens",
          "reasoning_text_tokens", "visible_text_tokens", "first_delta_seconds",
          "first_thought_seconds", "ttft_seconds", "done_seconds",
          "reasoning_text_tps", "visible_after_first_to_done", "visible_e2e_to_done")


def prepare(uri, cases, send):
    if not isinstance(cases, list) or len(cases) != 3:
        raise ValueError("need three full histories")
    shapes = []
    for case in cases:
        if set(case) != {"messages", "expected", "budget"}:
            raise ValueError("invalid case fields")
        if not isinstance(case["expected"], str) or not case["expected"].strip():
            raise ValueError("expected visible answer required")
        if not isinstance(case["messages"], list) or not case["messages"]:
            raise ValueError("missing history")
        for message in case["messages"]:
            if (set(message) != {"role", "content"} or not isinstance(message["content"], str)
                    or message["role"] not in ("user", "assistant", "system")):
                raise ValueError("only text histories are supported")
        data = send(uri, "/tokenize", dict(model=measure.SERVE_ID,
                    messages=case["messages"], reasoning_effort="medium"))
        ids = data["tokens"]
        if (data["count"] != len(ids) or not ids or type(case["budget"]) is not int
                or not 2 <= case["budget"] <= measure.LIMIT - len(ids)):
            raise ValueError("invalid prompt or budget")
        shapes.append(ids)
    base, append, edit = shapes
    if (len(base) % PAGE or len(append) <= len(base) or len(append) != len(edit)
            or append[:len(base)] != base or edit[:len(base)] != base or append == edit
            or cases[1]["budget"] != cases[2]["budget"] or cases[1]["expected"].strip()
            == cases[2]["expected"].strip()):
        raise ValueError("require an aligned prefix and two distinct, equally long continuations")
    return [len(ids) for ids in shapes]


def replay(uri, cases, pairs=1, *, send=measure.send):
    if type(pairs) is not int or not 1 <= pairs <= 10:
        raise ValueError("invalid pair count")
    report = {"status": "partial", "context": measure.LIMIT, "reasoning": "medium",
              "clients": 1, "temperature": 0, "seed": 31, "pairs": pairs, "runs": []}
    sizes = prepare(uri, cases, send)
    fingerprints = {}
    for pair in range(pairs):
        order = (APPEND, EDIT) if pair % 2 == 0 else (EDIT, APPEND)
        for mode in order:
            scope = "c16-" + secrets.token_hex(16)
            run = {"pair": pair + 1, "policy": "edit" if mode == EDIT else "append",
                   "turns": []}
            report["runs"].append(run)
            expected_cache = (0, sizes[0], sizes[0] if mode == EDIT else 0)
            for i, case in enumerate(cases):
                def correct(text, calls):
                    return not calls and text.strip() == case["expected"].strip()

                try:
                    row = measure.run(uri, case["messages"], case["budget"], sizes[i],
                                      reasoning="medium", cache="hit" if expected_cache[i] else "cold",
                                      scope=scope, review=correct, transport=send, seed=31,
                                      session_mode=mode)
                except (OSError, ValueError, TypeError, KeyError, RuntimeError,
                        measure.http.client.HTTPException):
                    run["turns"].append({"status": "partial", "quality": "not measured"})
                    return report
                record = {key: row.get(key) for key in FIELDS}
                record["quality"] = row.get("quality", "not measured")
                digest = row["tokenizer_input_sha256"]
                valid = (row["status"] == "ok" and record["quality"] == "pass"
                         and row["finish"] == "stop" and row["cached"] == expected_cache[i]
                         and row.get("first_thought_seconds") is not None
                         and row.get("ttft_seconds") is not None
                         and fingerprints.setdefault(i, digest) == digest)
                record["status"] = "pass" if valid else "partial"
                run["turns"].append(record)
                if not valid:
                    if record["quality"] == "failed" or row["status"] == "failed":
                        record["status"] = report["status"] = "failed"
                    return report
    report["status"] = "pass"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--base", required=True, help="Trusted API origin including the version path")
    parser.add_argument("--pairs", type=int, default=1)
    args = parser.parse_args()
    try:
        doc = replay(urlsplit(args.base), json.loads(args.cases.read_text()), args.pairs)
        print(json.dumps(doc, allow_nan=False, indent=2))
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, measure.http.client.HTTPException):
        raise SystemExit("Unable to check the three histories or service. No transcript saved.") from None
    return 0 if doc["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())

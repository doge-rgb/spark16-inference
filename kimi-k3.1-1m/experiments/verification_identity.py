"""Opt-in greedy identity checks. Store hashes and counts, never request text.

Use after the scheduler has finalized output_ids_through_stop. This diagnostic
does CPU work on the request boundary. Keep it out of performance screening.
"""
from array import array
import hashlib
import json
import re


def digest(value):
    raw = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("ascii")).hexdigest()


def terminal_record(req):
    """Match the scheduler's stop decision to the retained token boundary."""
    sp = req.sampling_params
    reason = type(req.finished_reason).__name__
    stop = getattr(req.finished_reason, "matched", None)
    retained = req.output_ids_through_stop
    count = len(retained)
    valid = count > 0 and req.finished_len == count and count <= len(req.output_ids)
    eos = set(req.eos_token_ids or ())
    other = set(sp.stop_token_ids or ())
    if req.tokenizer is not None:
        eos.add(req.tokenizer.eos_token_id)
        other.update(req.tokenizer.additional_stop_token_ids or ())
    code = 0
    if reason == "FINISH_MATCHED_TOKEN" and type(stop) is int:
        valid = valid and retained[-1] == stop
        code = 1 if stop in eos else 2 if stop in other else 0
    elif reason == "FINISH_MATCHED_STR" and isinstance(stop, str) and stop:
        code = 3 if stop in (sp.stop_strs or ()) else 0
    elif reason == "FINISHED_MATCHED_REGEX" and isinstance(stop, str) and stop:
        code = 4 if stop in (sp.stop_regex_strs or ()) else 0
    elif reason == "FINISH_LENGTH":
        stop = req.finished_reason.length
        valid = valid and stop == sp.max_new_tokens == count
        code = 5
    else:
        stop = None
    return {
        "prompt": digest(list(req.origin_input_ids)),
        "boundary": digest([reason, code, count, stop]),
        "raw_count": len(req.output_ids),
        "kept_count": count,
        "stop_kind": code,
        "consistent": bool(valid and code and not sp.ignore_eos),
        "greedy": bool(sp.top_k == 1),
    }


def text_fields(calls):
    """Fingerprint decoded function names and canonical JSON arguments."""
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate argument key")
            result[key] = value
        return result

    def invalid(_):
        raise ValueError("non-finite argument")

    objects = []
    for name, arguments in calls:
        if not isinstance(name, str) or not name or not isinstance(arguments, str):
            raise ValueError("malformed tool call")
        args = json.loads(arguments, object_pairs_hook=unique, parse_constant=invalid)
        if not isinstance(args, dict):
            raise ValueError("expected argument object")
        json.dumps(args, allow_nan=False)
        objects.append([name, args])
    return {"calls": len(objects), "arguments": digest(objects)}


def token_digest(tokens):
    """Little-endian signed 64-bit IDs, including the stop position."""
    import sys
    words = array("q", tokens)
    if words.itemsize != 8:
        raise ValueError("expected 64-bit words")
    if sys.byteorder != "little":
        words.byteswap()
    return hashlib.sha256(words).hexdigest()


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value) is not None


def valid_record(item):
    return (isinstance(item, dict)
            and set(item) == {"prompt", "boundary", "raw_count", "kept_count",
                              "stop_kind", "consistent", "greedy"}
            and is_digest(item["prompt"]) and is_digest(item["boundary"])
            and type(item["raw_count"]) is int and type(item["kept_count"]) is int
            and item["raw_count"] >= item["kept_count"] >= 0
            and type(item["stop_kind"]) is int and item["stop_kind"] in range(6)
            and type(item["consistent"]) is bool and type(item["greedy"]) is bool)


def compare(left, right):
    """Compare two quality observations. Missing evidence cannot pass."""
    fields = {"prompt", "boundary", "tokens", "visible", "arguments"}
    for item in (left, right):
        if (not isinstance(item, dict) or not all(is_digest(item.get(k)) for k in fields)
                or any(type(item.get(k)) is not int or item[k] < 0 for k in
                       ("calls", "input", "output", "reasoning", "budget"))
                or not 0 < item["output"] <= item["budget"] or not item["input"]
                or not 0 <= item["reasoning"] <= item["output"]
                or any(item.get(k) is not True for k in
                       ("consistent", "greedy", "complete", "quality", "natural"))):
            return {"status": "ineligible"}
    if any(left[k] != right[k] for k in ("prompt", "input", "budget")):
        return {"status": "unmatched"}
    checks = ("tokens", "output", "boundary", "visible", "reasoning", "calls", "arguments")
    delta = [k for k in checks if left[k] != right[k]]
    return {"status": "different" if delta else "equal", "different": delta}

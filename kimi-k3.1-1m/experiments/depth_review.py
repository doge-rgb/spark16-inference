"""Create a deterministic single-message retrieval and coding fixture.

A renderer consumes the entire message and returns the actual template IDs.
Keep the message and generated response in memory. Persist only evidence().
This module does not execute a generated program.
"""
import hashlib
import json
import re

DEPTHS = (2, 25, 50, 75, 98)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def ids_digest(ids):
    return digest(json.dumps(ids, separators=(",", ":")))


def seals(seed):
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("fixture seed out of range")
    result = tuple(digest(f"depth-v1/{seed}/key/{i}")[:12].upper() for i in range(len(DEPTHS)))
    if len(set(result)) != len(result):
        raise ValueError("ambiguous fixture")
    return result


def build_depth(seed, rows, pad, task):
    """Place each seal at an independently chosen record boundary."""
    if (not isinstance(task, str) or not task.strip() or
            type(rows) is not int or not 0 <= rows <= 100000 or
            type(pad) is not int or not 0 <= pad <= 96):
        raise ValueError("invalid synthetic workload")
    labels = seals(seed)
    locations = [(pct * rows) // 100 for pct in DEPTHS]
    parts = ["Read the following event log. Preserve all five signed revision labels.\n"]
    for i in range(rows + 1):
        for j, position in enumerate(locations):
            if position == i:
                parts.append(f"Signed revision {j+1} = {labels[j]}\n")
        if i == rows:
            break
        number = int(digest(f"depth-v1/{seed}/entry/{i}")[:16], 16)
        parts.append(f"Entry {i:06d} site {number % 997:03d} begin {(number >> 10) % 86400:05d}"
                     f" span {(number >> 27) % 912:03d} kind {(number >> 41) % 83:02d}.\n")
    parts.append(" ok" * pad)
    parts.append("\nEnd of log. Start with one Python comment consisting of # and the five revision "
                 "labels in record order, separated by single spaces. Then write the requested code "
                 "on the following lines without Markdown. " + task)
    return "".join(parts)


def aligned_depth(n, seed, task, render):
    """Fit the input budget exactly with complete rows and a short pad."""
    if type(n) is not int or not 8192 <= n <= 1045504:
        raise ValueError("expected a complete input in the supported range")
    minimum = len(render(build_depth(seed, 0, 0, task)))
    step = (len(render(build_depth(seed, 50, 0, task))) - minimum) / 50
    if not 8 <= step <= 64 or minimum > n - 1000:
        raise ValueError("unexpected tokenizer or task size")
    count = int((n - minimum) / step) - 1
    pad = 0
    for _ in range(10):
        text = build_depth(seed, count, pad, task)
        ids = render(text)
        delta = n - len(ids)
        if delta == 0:
            if any(text.count(key) != 1 for key in seals(seed)):
                raise ValueError("ambiguous or missing revision")
            return text, ids, count, pad
        if 0 <= pad + delta <= 96:
            pad += delta
        else:
            count += int((delta + pad) / step) - 1
            pad = 0
    raise ValueError("could not match the exact chat length")


def evidence(text, ids, seed, count, pad, render):
    """Measure token offsets by changing only the first byte of each seal.

    A tokenizer may combine neighboring characters. The first changed token
    is the start of the distinguishing information in that rendered sequence.
    """
    offsets = []
    for label in seals(seed):
        if text.count(label) != 1:
            raise ValueError("missing revision")
        pos = text.index(label)
        changed = render(text[:pos] + "Z" + text[pos+1:])
        first = next((j for j, pair in enumerate(zip(ids, changed)) if pair[0] != pair[1]), None)
        if first is None or (offsets and first <= offsets[-1]):
            raise ValueError("renderer dropped or reordered a seal")
        offsets.append(first)
    return dict(version=1, seed=seed, records=count, padding=pad, template_count=len(ids),
                prompt_sha256=digest(text), ids_sha256=ids_digest(ids),
                intended_record_pct=list(DEPTHS), token_offsets=offsets)


def review_line(answer, seed):
    """Report missing and reordered values without storing any of them."""
    first = answer.strip().splitlines()[:1]
    line = first[0] if first else ""
    labels = seals(seed)
    reported = re.findall(r"(?<![0-9A-Za-z])[A-F0-9]{12}(?![0-9A-Za-z])", line)
    correct = [reported.count(label) == 1 for label in labels]
    ordered = tuple(reported) == labels
    strict = line == "# " + " ".join(labels)
    return dict(retrieved=strict, individually_correct=correct, ordered=ordered)

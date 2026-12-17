"""Compare history completions at actual, committed greedy DSpark boundaries.

Pure analysis. Preserve k draft positions, then try filling the remaining
7-k from a full earlier continuation. If the verifier already rejected
within k, that alternative cannot change the advance. Only score proposals
whose first k positions were valid. These counts do not estimate wall time
or simulate the new sequence of round starts.
"""


def round_history(prompt, retained, accepted, *, history_class=None, prefix_fn=None):
    if history_class is None or prefix_fn is None:
        from experiments.history_replay import HistoryIndex, agreement
        history_class, prefix_fn = HistoryIndex, agreement
    widths = (4, 6, 8, 12)
    if (not prompt or not retained or len(prompt) + len(retained) > 131072
            or any(type(x) is not int or x < 0 for x in retained)
            or any(type(x) is not int or not 0 <= x <= 7 for x in accepted)
            or len(accepted) > 8192):
        raise ValueError("invalid daily input or acceptance log")
    index = history_class(prompt)
    index.append(retained[:1])
    pos = 1
    totals = {(k, n): [0] * 5 for k in range(7) for n in widths}
    ceiling = 0
    for correct in accepted:
        remaining = len(retained) - pos
        if remaining <= 0:
            raise ValueError("acceptance record after terminal boundary")
        baseline = min(correct + 1, remaining)
        best = 0
        for k in range(min(correct + 1, remaining, 7)):
            depth, offer = index.match(retained[pos:pos+k])
            if len(offer) != 7 - k or depth < widths[0]:
                continue
            common = prefix_fn(offer, retained[pos+k:pos+7])
            change = min(k + common + 1, remaining) - baseline
            best = max(best, change)
            for n in widths:
                if depth >= n:
                    v = totals[k, n]
                    v[0] += 1
                    v[1] += int(change > 0)
                    v[2] += int(change < 0)
                    v[3] += max(0, change)
                    v[4] += max(0, -change)
        ceiling += best
        index.append(retained[pos:pos+baseline])
        pos += baseline
    if pos != len(retained):
        raise ValueError("acceptance log ends too soon")
    return dict(rounds=len(accepted), kept=len(retained), oracle_extra=ceiling,
                trials=[[k, n, *row] for (k, n), row in totals.items()])


def valid_counts(record):
    if not isinstance(record, dict) or set(record) != {"rounds", "kept", "oracle_extra", "trials"}:
        return False
    if any(type(record[k]) is not int for k in ("rounds", "kept", "oracle_extra")):
        return False
    steps, kept = record["rounds"], record["kept"]
    if (not 0 <= steps <= 8192 or not steps < kept <= 1 + 8 * steps
            or not 0 <= record["oracle_extra"] <= 1 + 8 * steps - kept
            or not isinstance(record["trials"], list) or len(record["trials"]) != 28):
        return False
    prior = None
    for i, row in enumerate(record["trials"]):
        if (not isinstance(row, list) or len(row) != 7
                or any(type(v) is not int or v < 0 for v in row)):
            return False
        k, depth, count, wins, losses, gained, lost = row
        if (k != i // 4 or depth != (4, 6, 8, 12)[i % 4] or not wins + losses <= count <= steps
                or not wins <= gained <= (7 - k) * wins or not losses <= lost <= (7 - k) * losses
                or gained > record["oracle_extra"] or lost > kept - steps - 1
                or (i % 4 and any(x > y for x, y in zip(row[2:], prior)))):
            return False
        prior = row[2:]
    return True

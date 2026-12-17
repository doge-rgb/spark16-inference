"""Count active experts and padded work from a matched pair of EP2 route maps.

Inputs are two equally shaped arrays of local IDs with -1 for the other
shard. Only aggregate counts leave this function. Weight footprint is the
packed payload of distinct experts, independent of L2 hits, kernel reuse
and rereads. It does not estimate actual memory traffic or execution time.
"""
from collections import Counter
from numbers import Integral


def per_expert_bytes():
    # Two gate/up lanes and one down lane. Each MXFP4 block is 32 values
    # in 16 payload bytes plus one E8M0 byte. Bias tensors are excluded.
    return 3 * 3584 * 384 // 32 * 17


def token_tile(rows):
    if type(rows) is not int or not 1 <= rows <= 4096:
        raise ValueError("unsupported row count")
    for tile in (8, 16, 32, 48, 64):
        if rows * 16 / 448 / tile < 0.9:
            return tile
    return 64


def load_counts(counts, tile):
    active = len(counts)
    blocks = sum((n + tile - 1) // tile for n in counts.values())
    return dict(assigned=sum(counts.values()), active=active,
                maximum=max(counts.values(), default=0),
                payload=active * per_expert_bytes(), active_tiles=blocks,
                padded_assignments=blocks * tile)


def describe(left, right, widths=None):
    rows = len(left)
    token_tile(rows)
    if rows != len(right):
        raise ValueError("missing shard rows")
    selected = (rows,) if widths is None else tuple(widths)
    if (not selected or len(set(selected)) != len(selected)
            or any(type(w) is not int or not 1 <= w <= rows for w in selected)):
        raise ValueError("invalid prefixes")
    sides = Counter(), Counter()
    output = {}
    for i, (first, second) in enumerate(zip(left, right), 1):
        if len(first) != 16 or len(second) != 16:
            raise ValueError("every token requires 16 assignments")
        used = set()
        for a, b in zip(first, second):
            if any(not isinstance(v, Integral) or isinstance(v, bool) or
                   not -1 <= v < 448 for v in (a, b)) or (a < 0) == (b < 0):
                raise ValueError("missing, duplicate or out-of-range shard owner")
            owner = int(b >= 0)
            local = int(b if owner else a)
            if (owner, local) in used:
                raise ValueError("repeated expert within one token")
            used.add((owner, local))
            sides[owner][local] += 1
        if i in selected:
            tile = token_tile(i)
            x, y = [load_counts(c, tile) for c in sides]
            total = x['active'] + y['active']
            heavier = max(x['active'], y['active'])
            output[i] = dict(tile=tile, left=x, right=y, distinct=total,
                             imbalance=abs(x['active']-y['active']),
                             heavier=heavier, ideal_even=(total+1)//2,
                             heavier_bytes=heavier * per_expert_bytes())
    return output

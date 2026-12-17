"""Causal history lookup for single-request greedy draft diagnostics.

The index is local to one request. Proposals have no authority to emit,
commit, stop or advance a cache. Every changed token requires ordinary
target verification. Log aggregates only, never token IDs or index keys.
"""


class HistoryIndex:
    def __init__(self, prefix=(), *, depth=24, occurrences=8):
        if type(depth) is not int or not 4 <= depth <= 64:
            raise ValueError("invalid suffix limit")
        if type(occurrences) is not int or not 1 <= occurrences <= 64:
            raise ValueError("invalid candidate bound")
        self.depth = depth
        self.limit = occurrences
        self.tokens = []
        self.ends = {}
        self.append(prefix)

    def append(self, ids):
        """Add only known history. Each indexed suffix has a past continuation."""
        values = list(ids)
        if any(type(token) is not int or token < 0 for token in values):
            raise ValueError("expected nonnegative integer token IDs")
        past = self.tokens
        if len(past) + len(values) > 131072:
            raise ValueError("daily context exceeded")
        for token in values:
            if len(past) >= 4:
                code = tuple(past[-4:])
                queue = self.ends.get(code)
                if queue is None:
                    queue = self.ends[code] = []
                if len(queue) == self.limit:
                    del queue[0]
                queue.append(len(past))
            past.append(token)

    def match(self, proposed=()):
        """Longest available suffix. Use the most recent instance on ties."""
        if len(proposed) > 6 or any(type(t) is not int or t < 0 for t in proposed):
            raise ValueError("invalid partial draft")
        history = self.tokens
        query = (history[-self.depth:] + list(proposed))[-self.depth:]
        if len(query) < 4:
            return 0, ()
        best, continuation = 0, ()
        for end in reversed(self.ends.get(tuple(query[-4:]), ())):
            length = 4
            while length < min(end, len(query)) and history[end-length-1] == query[-length-1]:
                length += 1
            if length > best:
                best = length
                continuation = tuple(history[end:end + 7 - len(proposed)])
        return best, continuation


def agreement(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b))


def opportunity(prompt, response, minimums=(4, 6, 8, 12, 16)):
    """At every known reference boundary, predict using only tokens to its left.

    Skip the first output token, which is produced by prefill. Restrict
    continuation reads to committed tokens. Histograms count overlapping
    possible starts and cannot be used as a count of rounds saved.
    """
    if (len(response) < 2 or len(prompt) + len(response) > 131072
            or any(type(t) is not int or t < 0 for t in response)
            or not minimums or len(set(minimums)) != len(minimums)
            or any(type(t) is not int or not 4 <= t <= 24 for t in minimums)):
        raise ValueError("invalid study")
    engine = HistoryIndex(prompt)
    counts = {n: [0] * 8 for n in minimums}
    for i in range(1, len(response)):
        engine.append([response[i-1]])
        length, extension = engine.match()
        correct = agreement(extension, response[i:i + 7])
        for n in minimums:
            if length >= n:
                counts[n][correct] += 1
    return dict(starts=len(response)-1, by_suffix=counts)

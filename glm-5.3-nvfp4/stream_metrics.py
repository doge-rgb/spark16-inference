"""Calculate committed-token rates from anonymous client arrival timestamps."""
from bisect import bisect_right
from math import isfinite
from statistics import mean


def measure(streams):
    """Each stream has a send time and a list of (time, cumulative_tokens) pairs.

    Timestamps are seconds on one monotonic clock. Omit empty packets and drafts.
    All streams must have completed before calling this function.
    """
    if not streams:
        raise ValueError("empty batch")
    starts, first, last, rates, gaps, samples = [], [], [], [], [], []
    for sent, packets in streams:
        if not isfinite(sent) or len(packets) < 2:
            raise ValueError("missing timing boundary")
        times, counts = zip(*packets)
        if any(not isfinite(t) for t in times) or any(type(k) is not int or k <= 0 for k in counts):
            raise ValueError("invalid event")
        if sent > times[0] or any(a >= b for seq in (times, counts) for a, b in zip(seq, seq[1:])):
            raise ValueError("out of order")
        samples.append((times, counts))
        starts.append(sent)
        first.append(times[0])
        last.append(times[-1])
        rates.append((counts[-1] - counts[0]) / (times[-1] - times[0]))
        gaps.extend(b - a for a, b in zip(times, times[1:]))
    left, right = max(first), min(last)
    overlap = None
    if right - left >= 2:
        advance = [k[bisect_right(t, right) - 1] - k[bisect_right(t, left) - 1] for t, k in samples]
        if min(advance) >= 32:
            overlap = sum(advance) / (right - left)
    return dict(mean_ttft_s=mean(a - b for a, b in zip(first, starts)),
                max_gap_s=max(gaps), mean_stream_tps=mean(rates),
                overlap_tps=overlap,
                overlap_per_stream_tps=None if overlap is None else overlap / len(samples))

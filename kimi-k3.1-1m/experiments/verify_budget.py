"""Turn measured DSpark acceptance counts into break-even times, not speed claims.

Histogram i counts rounds with i accepted draft positions. One bonus position
is added for the static greedy verifier. Saturating at a smaller draft width
uses the *same* round starts. A live shorter draft changes later round starts,
KV state and potentially output. Never use this estimate as an acceptance test.
"""
import math


def capped_lengths(histogram, current_ms):
    if (not isinstance(histogram, (list,tuple)) or not 1 <= len(histogram) <= 8
            or any(type(v) is not int or v < 0 for v in histogram)
            or sum(histogram) < 1 or not math.isfinite(current_ms) or current_ms <= 0):
        raise ValueError("need measured, nonempty seven-draft counts and positive step time")
    full = sum((i + 1) * n for i, n in enumerate(histogram))
    rounds = sum(histogram)
    result = {}
    for cap in (0, 1, 3, 5, 7):
        kept = sum((min(i, cap) + 1) * n for i, n in enumerate(histogram))
        result[cap] = dict(positions_per_round=kept / rounds,
                           equal_rate_ms=current_ms * kept / full,
                           required_reduction_pct=100 * (full - kept) / full)
    return result


def latency_budget(visible, elapsed_s, steps, step_ms, goal):
    """Fixed text, fixed round count and unchanged residual time only.

    The residual includes prefill, tools, client work and measurement skew.
    Step timing must be a single non-overlapping observation per round.
    """
    if (type(visible) is not int or type(steps) is not int or visible < 1 or steps < 1 or
            any(not math.isfinite(x) or x <= 0 for x in (goal, elapsed_s, step_ms))):
        raise ValueError("incomplete workload")
    allowed = visible / goal
    gap = elapsed_s - allowed
    residual = elapsed_s - steps * step_ms / 1000
    if residual < 0:
        raise ValueError("overlapping or mismatched clocks")
    return dict(target_visible_per_s=goal, time_limit_s=allowed,
                saved_seconds_needed=max(0., gap), residual_s=residual,
                max_mean_step_ms=1000 * (allowed - residual) / steps if residual < allowed else None,
                can_meet_by_reducing_step_alone=residual < allowed)

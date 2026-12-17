"""Optional C=1 DSpark experiment. Keep eight physical target rows.

Use conditional draft confidences to estimate committed positions per unit
time. This policy needs a prospective full-width control and a matched trial.
The costs are screening assumptions, never measured full-model step times.
"""
from hashlib import sha256
import math

POLICY_WIDTHS = (2, 4, 6, 8)
# 134 ms reference minus the smallest observed local median gain,
# rounded down separately at each width. See the experiment ledger.
SCREEN_COSTS = (119, 126, 131, 134)


def survival_choice(confidence, costs=SCREEN_COSTS):
    """Scalar oracle. Resolve ties in favor of the longer verification."""
    if (len(confidence) != 7 or len(costs) != 4 or
            any(type(v) not in (int, float) or not math.isfinite(v) or
                not 0 <= v <= 1 for v in confidence) or
            any(type(v) not in (int, float) or not math.isfinite(v) or
                v <= 0 for v in costs)):
        raise ValueError("seven conditional probabilities and four positive costs required")
    expected = [1.]
    survival = 1.
    for prob in confidence:
        survival *= prob
        expected.append(expected[-1] + survival)
    return max((expected[w - 1] / cost, w) for w, cost in zip(POLICY_WIDTHS, costs))[1]


def decisions_report(planned, applied, accepted, *, shadow, masked):
    """Produce bounded numeric evidence at release. No token IDs or logits."""
    if (type(shadow) is not bool or type(masked) is not bool or
            len(planned) != len(applied) or len(planned) - len(accepted) not in (0, 1)):
        raise ValueError("incomplete verification record")
    joint = [[0] * 8 for _ in POLICY_WIDTHS]
    sequence = bytearray()
    for i, (p, a) in enumerate(zip(planned, applied)):
        if (type(p) is not int or p not in POLICY_WIDTHS or
                type(a) is not int or a != (8 if shadow else p)):
            raise ValueError("inconsistent planning or application")
        if i < len(accepted):
            n = accepted[i]
            if type(n) is not int or not 0 <= n < a:
                raise ValueError("commit beyond admitted positions")
            joint[POLICY_WIDTHS.index(p)][n] += 1
        else:
            n = 255
        sequence.extend((p, a, n))
    return dict(joint=joint, ordered=sha256(sequence).hexdigest(),
                plans=len(planned), settled=len(accepted),
                assignments=92 * len(applied) if masked else 0,
                pending=planned[-1] if len(planned) > len(accepted) else 0)


def score_shadow(joint):
    """Same-start diagnostic for full-width rounds only.

    This describes possible clipping at observed round starts. Earlier
    clipping can move every later start. Do not infer output speed from it.
    """
    if (len(joint) != 4 or any(len(row) != 8 or
            any(type(n) is not int or n < 0 for n in row) for row in joint)):
        raise ValueError("expected four plans by eight realized accept counts")
    actual = clipped = changed = rounds = 0
    for width, row in zip(POLICY_WIDTHS, joint):
        for k, count in enumerate(row):
            actual += (k + 1) * count
            clipped += min(k + 1, width) * count
            if k >= width:
                changed += count
            rounds += count
    if rounds == 0:
        raise ValueError("no completed rounds")
    return dict(rounds=rounds, full_positions=actual, capped_positions=clipped,
                changed_starts=changed, required_saving_fraction=(actual - clipped) / actual)


class DeviceForecast:
    """One root decision before any gated MoE. No host reads on the hot path."""

    def __init__(self, gate):
        import torch
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("create the policy outside capture")
        self.gate = gate
        self.rows = torch.arange(8, device=gate.device, dtype=torch.int32).reshape(8, 1)
        self.costs = torch.tensor(SCREEN_COSTS, device=gate.device, dtype=torch.float32)
        self.wire = torch.empty((1,), dtype=torch.int32, device=gate.device)

    def score(self, confidence):
        import torch
        if (confidence.shape != (1, 7) or confidence.dtype != torch.float32 or
                confidence.device != self.gate.device):
            raise ValueError("expected seven FP32 conditional probabilities")
        c = confidence.reshape(7)
        valid = ((c >= 0) & (c <= 1)).all()
        # Same conditional survival convention as the pinned scheduler.
        expected = 1. + torch.cumprod(c, 0).cumsum(0)[::2]
        winner = torch.argmax((expected / self.costs).flip(0))
        # Invalid sentinels run all eight rows and invalidate the report.
        return torch.where(valid, 8 - 2 * winner, 0).to(torch.int32).reshape(1)

    def plan(self, confidence, group, *, shadow):
        import torch
        if (group.world_size != 16 or not 0 <= group.rank_in_group < 16 or
                type(shadow) is not bool or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError("requires the original TP16 group outside graph capture")
        if group.rank_in_group == 0:
            self.wire.copy_(self.score(confidence))
        group.broadcast(self.wire, src=0)
        gate = self.gate
        if shadow:
            gate.bound.fill_(8)
        else:
            gate.bound.copy_(torch.where(self.wire > 0, self.wire, 8))
        torch.lt(self.rows, gate.bound, out=gate.active)
        gate.width = None  # Invalidate the host memo used for static widths.
        return self.wire


def device_accept(executor, gate, kw, guard):
    """Mask comparisons past the limit before asking for a greedy commit."""
    import torch
    from sglang.srt.speculative.dspark_components import dspark_verify as verify
    from sglang.kernels.ops.speculative.dspark import dspark_accept as accept
    guard(executor, gate, kw)
    # -1 is outside the vocabulary. Only the equality check sees this
    # temporary value. Use the original proposals in the returned layout.
    ids = torch.where(gate.active.view(1, 8), kw["verify_ids_2d"], -1)
    logits = torch.where(gate.active, kw["target_logits"], 0.)
    count, bonus, trim = accept.AcceptGreedy.execute(
        candidates=ids, target_logits=logits, verify_num_draft_tokens=8,
        cutoff_verify_lens=gate.bound)
    return verify.build_accept_outs(
        correct_len=count, bonus=bonus, cap_trim_lens=trim,
        prefix_lens=kw["prefix_lens"], draft_tokens=kw["draft_tokens"],
        gamma=7, verify_num_draft_tokens=8, tp_sync=executor._tp_sync,
        sync_site=verify.SpecTpSyncSite.DSPARK_ACCEPT_GREEDY)

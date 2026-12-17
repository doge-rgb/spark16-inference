"""Gate local EP2 assignments beyond an explicit greedy verification limit.

Single-client experiments only. The physical attention, cache and collective
shapes stay at eight. The caller must supply the same limit to the native
greedy acceptor before any recurrent state, KV or output becomes committed.
Do not reuse step buffers outside their owning CUDA stream.
"""
from types import SimpleNamespace

WIDTHS = (2, 4, 6, 8)


def check_width(width):
    if type(width) is not int or width not in WIDTHS:
        raise ValueError("expected an even verification length from 2 to 8")
    return width


def prefix_length(matches, width):
    """Count accepted draft positions before the first miss, leaving a bonus."""
    check_width(width)
    if len(matches) != 7 or any(type(v) is not bool for v in matches):
        raise ValueError("expected seven comparisons")
    for i, matched in enumerate(matches[:width-1]):
        if not matched:
            return i
    return width-1


def greedy_reference(candidates, predictions, width):
    if len(candidates) != 8 or len(predictions) != 8:
        raise ValueError("expected one anchor and seven draft slots")
    equal = [int(candidates[i+1]) == int(predictions[i]) for i in range(7)]
    count = prefix_length(equal, width)
    return list(candidates[1:count+1]) + [int(predictions[count])]


class ExpertGate:
    """Device pointers stay fixed through graph capture, replay and acceptance."""

    def __init__(self, device):
        import torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or self.device.index is None:
            raise ValueError("an indexed CUDA device is required")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("construct before graph capture")
        self.thresholds = {n: torch.full((1,), n, dtype=torch.int32, device=device)
                           for n in WIDTHS}
        self.masks = {n: (torch.arange(8,device=device) < n).view(8,1)
                      for n in WIDTHS}
        self.active = self.masks[8].clone()
        self.bound = self.thresholds[8].clone()
        self.layout = SimpleNamespace(verify_lens=self.bound)
        self.width = 8

    def select(self, width):
        import torch
        check_width(width)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("select outside graph capture")
        if width != self.width:
            self.active.copy_(self.masks[width])
            self.bound.copy_(self.thresholds[width])
            self.width = width

    def routes(self, ids):
        import torch
        if (ids.shape != (8,16) or ids.dtype != torch.int32 or
                ids.device != self.device or not ids.is_contiguous()):
            raise ValueError("expected eight rows of local top-16 assignments")
        return torch.where(self.active, ids, -1)


def capped_kwargs(executor, gate, kw):
    """Guard the pinned static executor's eager greedy acceptance branch."""
    params=kw.get("sampling_info")
    if (kw.get("bs") != 1 or kw.get("folded_accept") is not False or
            kw.get("layout") is not None or kw.get("simulate_bonus_sampling_info") is not None or
            executor.verify_epilogue is not None or executor._simulated_correct_len is not None or
            executor.gamma != 7 or executor.verify_num_draft_tokens != 8 or
            (params is not None and not params.is_all_greedy)):
        raise ValueError("unsupported acceptance mode")
    for name,shape in (("verify_ids_2d",(1,8)),("draft_tokens",(1,7)),("prefix_lens",(1,))):
        arg=kw[name]
        if arg.shape != shape or arg.device != gate.device:
            raise ValueError("unexpected candidate or prefix layout")
    logits=kw["target_logits"]
    if logits.ndim != 2 or logits.shape[0] != 8 or logits.device != gate.device:
        raise ValueError("expected all eight greedy score rows")
    return dict(kw,layout=gate.layout)

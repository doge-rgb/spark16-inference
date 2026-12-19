"""Rank-ordered grammar readiness using the existing TP device group.

Queue positions carry no schema, tool argument, request id or prompt.
The portable algorithm exchanges sparse integer lists. Each participant
sees the same header before deciding whether a second gather is needed.
"""
from functools import update_wrapper
from hashlib import sha256
from inspect import getsource
from types import FunctionType, SimpleNamespace

WORLD = 16
MAX_ENTRIES = 4096
PIN = "91118d032e242e335dcdebf610e2114f55e82d42b0c14b8f1603d3a97ba5fd5f"


def exchange(local, gather):
    """gather(vector) returns one equal-width int32 vector per TP rank."""
    valid = (isinstance(local, tuple) and len(local) == 2
             and all(isinstance(s, set) and len(s) <= MAX_ENTRIES for s in local)
             and all(type(i) is int and 0 <= i < 2**31 for s in local for i in s))
    left, right = map(sorted, local) if valid else ([], [])
    indices = left + right
    # A malformed rank still participates in the shared error decision.
    header = [len(left) if valid else -1, len(right), *(indices + [0, 0])[:2]]
    rows = gather(header)
    if (len(rows) != WORLD or any(len(row) != 4 or
            any(not 0 <= n <= MAX_ENTRIES for n in row[:2]) for row in rows)):
        raise RuntimeError("invalid distributed grammar queue")
    extra = max(0, max(a + b for a, b, _, _ in rows) - 2)
    tail = gather((indices[2:] + [0] * extra)[:extra]) if extra else [[] for _ in rows]
    output = []
    for (a, b, first, second), rest in zip(rows, tail, strict=True):
        if len(rest) != extra:
            raise RuntimeError("incomplete grammar gather")
        values = [first, second, *rest]
        ready, expired = set(values[:a]), set(values[a:a + b])
        if len(ready) != a or len(expired) != b:
            raise RuntimeError("duplicate grammar position")
        output.append((ready, expired))
    return output


def collect(object_list, obj, group=None):
    import torch
    import torch.distributed as dist
    from sglang.srt.models.kimi_k3 import get_parallel

    gpu = get_parallel().tp_group.device_group
    if (len(object_list) != WORLD or dist.get_backend(gpu) != "nccl"
            or any(dist.get_process_group_ranks(g) != list(range(WORLD)) for g in (group, gpu))):
        raise RuntimeError("expected identical CPU and NCCL tensor-parallel rank order")

    def gather(words):
        source = torch.tensor(words, dtype=torch.int32, device="cuda")
        dest = source.new_empty(WORLD * len(words))
        dist.all_gather_into_tensor(dest, source, group=gpu)
        return dest.view(WORLD, -1).tolist()

    decisions = exchange(obj, gather)
    if decisions[dist.get_rank(gpu)] != obj:
        raise RuntimeError("local grammar decision changed")
    object_list[:] = decisions


def install(module):
    """Redirect the one pinned method. Never change process-wide collectives."""
    if sha256(getsource(module).encode()).hexdigest() != PIN:
        raise RuntimeError("unrecognized SGLang grammar manager")
    method = module.GrammarManager.get_ready_grammar_requests
    code = getsource(method)
    if code.count("torch.") != 1 or code.count("torch.distributed.all_gather_object(") != 1:
        raise RuntimeError("unexpected grammar call site")
    namespace = method.__globals__.copy()
    namespace["torch"] = SimpleNamespace(distributed=SimpleNamespace(all_gather_object=collect))
    isolated = FunctionType(method.__code__, namespace, method.__name__,
                            method.__defaults__, method.__closure__)
    isolated.__kwdefaults__ = method.__kwdefaults__
    module.GrammarManager.get_ready_grammar_requests = update_wrapper(isolated, method)

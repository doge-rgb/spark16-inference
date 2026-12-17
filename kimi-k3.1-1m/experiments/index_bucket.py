"""Optional two-graph decision for single-client DSpark verification.

Keep the original request length as the decision boundary. Both graph
captures see identical input buffers and page storage. No scalar reads from
the GPU, changes to the pool, or post-admission changes of policy.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps


def choose(prompt_tokens, cutoff, override=None):
    if type(prompt_tokens) is not int or not 1 <= prompt_tokens <= 1048576:
        raise ValueError("expected a rendered prompt length in the model window")
    if type(cutoff) is not int or not 1 <= cutoff <= 1048576:
        raise ValueError("a measured switch point is required")
    if override not in (None, "replicated", "striped"):
        raise ValueError("unknown index comparison")
    return override or ("striped" if prompt_tokens >= cutoff else "replicated")


class IndexPolicy:
    """For the pinned full CUDA backend, one sequence, no graph persistence."""

    def __init__(self, cutoff, report):
        choose(1, cutoff)
        self.cutoff = cutoff
        self.report = report
        self.context = ContextVar("index_graph", default=None)

    @contextmanager
    def region(self, method, *, capture=False):
        if method not in ("striped", "replicated"):
            raise ValueError("unrecognized index policy")
        state = {"method": method, "layers": set(), "capture": capture, "replays": 0}
        previous = self.context.set(state)
        try:
            yield state
        finally:
            self.context.reset(previous)

    def stripe(self, layer):
        state = self.context.get()
        if state is None:
            return False
        if state["capture"]:
            state["layers"].add(int(layer))
        return state["method"] == "striped"

    def adapt_worker(self, module):
        cls = module.DSparkWorkerV2
        decode = cls._forward_decode

        @wraps(decode)
        def step(worker, batch, *args, **kwargs):
            if not batch.reqs:
                return decode(worker, batch, *args, **kwargs)
            if len(batch.reqs) != 1:
                raise RuntimeError("one active request required")
            request = batch.reqs[0]
            # The replicated scheduler request contains the complete original
            # prompt on all ranks. Its generated suffix plays no role.
            count = len(request.origin_input_ids)
            override = {"index/replicated": "replicated", "index/striped": "striped"}.get(
                getattr(request, "extra_key", None))
            method = choose(count, self.cutoff, override)
            admission = (count, method)
            previous = getattr(request, "_index_policy_admission", None)
            if previous is not None and previous != admission:
                raise RuntimeError("selection changed inside one request")
            request._index_policy_admission = admission
            with self.region(method) as state:
                answer = decode(worker, batch, *args, **kwargs)
            if state["replays"] != 1:
                raise RuntimeError("expected one target graph per verification")
            if previous is None:
                self.report(request, count, method)
            return answer

        cls._forward_decode = step

    @staticmethod
    def target(backend):
        runner = backend._cuda_graph_runner
        return (runner.__class__.__name__ == "DecodeCudaGraphRunner" and
                not runner.model_runner.is_draft_worker)

    @staticmethod
    def signature(backend):
        data = backend._cuda_graph_runner.buffers
        return tuple(t.data_ptr() for t in (data.positions, data.seq_lens, data.input_ids,
                                            data.req_pool_indices, data.out_cache_loc))

    def adapt_backend(self, module):
        cls = module.FullCudaGraphBackend
        capture, replay = cls.capture_one, cls.replay

        @wraps(capture)
        def record(backend, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None):
            if not self.target(backend):
                return capture(backend, shape_key, forward_fn, capture_inputs, post_warmup_hook)
            if backend._reuse_output_buffer or capture_inputs is not None:
                raise RuntimeError("unsupported capture mode")
            signature = self.signature(backend)
            if not all(signature):
                raise RuntimeError("empty inputs")
            alternate = ("striped", shape_key)
            selected = []
            for method, key in (("replicated", shape_key), ("striped", alternate)):
                with self.region(method, capture=True) as state:
                    capture(backend, key, forward_fn, None, post_warmup_hook)
                selected.append(state["layers"])
                if signature != self.signature(backend) or key not in backend._outputs:
                    raise RuntimeError("graph inputs changed or output not retained")
            if len(selected[0]) != 24 or selected[0] != selected[1]:
                raise RuntimeError("incomplete per-layer selection")
            if backend._graphs[shape_key] is backend._graphs[alternate]:
                raise RuntimeError("capture did not produce distinct graphs")
            backend._index_policy_inputs = signature

        @wraps(replay)
        def run(backend, shape_key, static_forward_batch, **kwargs):
            state = self.context.get()
            if state is not None and self.target(backend):
                if backend._index_policy_inputs != self.signature(backend):
                    raise RuntimeError("stale captured tensor storage")
                state["replays"] += 1
                if state["method"] == "striped":
                    shape_key = ("striped", shape_key)
            return replay(backend, shape_key, static_forward_batch, **kwargs)

        cls.capture_one, cls.replay = record, run

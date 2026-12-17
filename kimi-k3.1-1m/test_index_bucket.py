from types import SimpleNamespace as Record
import unittest

from experiments.index_bucket import IndexPolicy, choose


class IndexGraphs(unittest.TestCase):
    def setUp(self):
        self.reports = []
        self.policy = IndexPolicy(294912, lambda *args: self.reports.append(args))
        policy = self.policy

        class DecodeCudaGraphRunner:
            def __init__(self, draft):
                self.model_runner = Record(is_draft_worker=draft)
                self.buffers = Record(**{key: Record(data_ptr=lambda i=i: 512 * i)
                    for i, key in enumerate(("positions", "seq_lens", "input_ids",
                                             "req_pool_indices", "out_cache_loc"), 1)})

        class Backend:
            def __init__(self, draft=False):
                self._cuda_graph_runner = DecodeCudaGraphRunner(draft)
                self._graphs, self._outputs = {}, {}
                self._reuse_output_buffer = False

            def capture_one(self, key, fn, inputs=None, hook=None):
                self._graphs[key] = object()
                self._outputs[key] = fn()

            def replay(self, key, batch, **opts):
                return self._outputs[key]

        class Worker:
            def __init__(self, backend):
                self.backend = backend

            def _forward_decode(self, batch):
                return self.backend.replay(1, batch)

        def body():
            return tuple(policy.stripe(layer) for layer in range(24))

        module = Record(DSparkWorkerV2=Worker, FullCudaGraphBackend=Backend)
        self.policy.adapt_backend(module)
        self.policy.adapt_worker(module)
        self.draft, self.target = Backend(True), Backend()
        self.draft.capture_one(1, body)
        self.target.capture_one(1, body)
        self.worker = Worker(self.target)
        self.empty = Backend()

    def test_boundary(self):
        for n in (1, 65536, 262144, 294911, 294912, 524288, 1045504, 1048576):
            expected = "striped" if n >= 294912 else "replicated"
            self.assertEqual(choose(n, 294912), expected)
            req = Record(origin_input_ids=range(n))
            batch = Record(reqs=[req])
            self.assertEqual(self.worker._forward_decode(batch), (expected == "striped",)*24)
            req.output_ids = range(4096)
            self.assertEqual(self.worker._forward_decode(batch), (expected == "striped",)*24)
            self.assertEqual(self.reports[-1], (req, n, expected))
        self.assertEqual(len(self.reports), 8)
        self.assertEqual(len(self.draft._graphs), 1)
        self.assertEqual(len(self.target._graphs), 2)
        self.assertFalse(self.policy.stripe(0))

    def test_controls(self):
        request = Record(origin_input_ids=range(65536), extra_key="index/striped")
        batch = Record(reqs=[request])
        self.assertTrue(all(self.worker._forward_decode(batch)))
        request.extra_key = "index/replicated"
        with self.assertRaises(RuntimeError):
            self.worker._forward_decode(batch)
        with self.assertRaises(RuntimeError):
            self.worker._forward_decode(Record(reqs=[request, request]))
        with self.assertRaises(RuntimeError):
            self.empty.capture_one(1, lambda: self.policy.stripe(2))
        with self.assertRaises(RuntimeError):
            self.empty.capture_one(1, lambda: None, object())
        self.target._cuda_graph_runner.buffers.positions = Record(data_ptr=lambda: 271)
        with self.assertRaises(RuntimeError):
            self.worker._forward_decode(Record(reqs=[Record(origin_input_ids=range(65536))]))
        self.assertFalse(self.policy.stripe(0))

    def test_invalid(self):
        for n in (-1, 0, 1048577, 2.5, True):
            with self.assertRaises(ValueError):
                choose(n, 294912)
            with self.assertRaises(ValueError):
                choose(8192, n)
        with self.assertRaises(ValueError):
            choose(1, 1, "other")

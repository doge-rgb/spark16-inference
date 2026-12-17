"""CPU-only checks of the opt-in rank recipe and the pinned kernel contracts."""
from collections import defaultdict
import json
from math import prod
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace as Obj
from unittest import TestCase
from unittest.mock import Mock, patch

import daily_runtime as daily
import tp_runtime


ROOT = Path(__file__).resolve().parent


def launch(action, layout="resident6", **settings):
    env = dict(PATH=os.environ["PATH"], RANK_ID="0", RENDEZVOUS="example.invalid:1234", K3_SWITCH_HCAS="switch",
               GLOO_SOCKET_IFNAME="bootstrap", NCCL_IB_HCA="ring")
    if layout is not None:
        env["K3_HEAD_LAYOUT"] = layout
    env.update(settings)
    return subprocess.run(["bash", str(ROOT / "deploy.sh"), action], env=env,
                          capture_output=True, text=True)


class Recipe(TestCase):
    def test_daily_plan_and_limits(self):
        daily_plan = json.loads(launch("plan").stdout)
        original = json.loads(launch("plan", None).stdout)
        self.assertEqual(len(daily_plan), 16)
        for rank, row in enumerate(daily_plan):
            self.assertEqual(row["cache_layers"], list(range(24)))
            self.assertEqual(dict(row, cache_layers=original[rank]["cache_layers"]), original[rank])
            result = launch("args", RANK_ID=str(rank))
            self.assertEqual(result.returncode, 0, result.stderr)
            args = result.stdout.splitlines()
            for opt, value in (("node-rank", rank), ("max-running-requests", 1),
                               ("context-length", 131072), ("max-total-tokens", 131200),
                               ("max-mamba-cache-size", 8), ("chunked-prefill-size", 1024),
                               ("max-prefill-tokens", 1024)):
                self.assertEqual(args.count("--" + opt), 1)
                self.assertEqual(args[args.index("--" + opt) + 1], str(value))
        self.assertIn("--disable-radix-cache", args)
        self.assertNotIn("--enable-cache-report", args)

    def test_unchanged_args_and_rollback(self):
        base = launch("args", None).stdout.splitlines()
        self.assertEqual(base, launch("args", "joined").stdout.splitlines())
        other = launch("args").stdout.splitlines()
        for name, default in (("context-length", "1048576"), ("max-total-tokens", "1048704"),
                              ("max-running-requests", "2"), ("max-mamba-cache-size", "2")):
            index = base.index("--" + name) + 1
            self.assertEqual(base[index], default)
            other[index] = default
        self.assertEqual(base, other)
        for cmd in ("args", "plan"):
            for chunk in ("0", "256", "512", "2048", "4096", "1024x"):
                self.assertEqual(launch(cmd, PREFILL_CHUNK=chunk).returncode, 2)
            self.assertEqual(launch(cmd, "unknown").returncode, 2)
        self.assertEqual(launch("args", "separate", PREFILL_CHUNK="512").returncode, 0)

    def test_container_argv_without_docker(self):
        with tempfile.TemporaryDirectory() as folder:
            here = Path(folder)
            for f in ("model.safetensors.index.json", "model.safetensors"):
                (here / f).touch()
            # Isolate PATH so the real container engine can never be reached.
            for name in ("bash", "dirname"):
                (here / name).symlink_to(shutil.which(name))
            engine = here / "docker"
            engine.write_text("#!/bin/sh\nprintf '%s\\n' \"$@\"\n")
            engine.chmod(0o700)
            run = launch("start", PATH=folder, TARGET_DIR=folder, DRAFT_DIR=folder)
            self.assertEqual(run.returncode, 0, run.stderr)
            args = run.stdout.splitlines()
            self.assertIn("K3_HEAD_LAYOUT=resident6", args)
            self.assertIn("--pull=never", args)
            manifest = json.loads((ROOT / "benchmarks" / "manifest.json").read_text())
            self.assertEqual(args[args.index(manifest["container"]) + 1:],
                             launch("args").stdout.splitlines())


DEVICE = Obj(type="cuda")


def tensor(shape, dtype, addr=1):
    return Obj(shape=shape, ndim=len(shape), dtype=dtype, data_ptr=lambda: addr,
               device=DEVICE, is_contiguous=lambda: True, size=shape.__getitem__,
               numel=lambda: prod(shape))


def buffers():
    shape = (daily.CAPACITY + 64, 1, 656)
    rows = [tensor(shape, "u8", 4096 + i * shape[0] * 656) for i in range(24)]
    return Obj(size=daily.CAPACITY, layer_num=24, kv_cache_dim=656, kv_buffer=rows,
               store_dtype="u8", dsa_kv_cache_store_fp8=True)


class Runtime(TestCase):
    def setUp(self):
        torch = Obj(cuda=Obj(get_device_capability=lambda dev: (12, 1)), version=Obj(hip=None),
                    uint8="u8", float8_e4m3fn="fp8", int32="int32", bfloat16="bf16")
        self.ops = Obj(_PREFERRED_BLOCK_K=64, _cu_count=lambda device: 48,
                       _scaled_kv_block_k=lambda kv, scaled: 32,
                       _kv_splits_heuristic=Mock(return_value=2),
                       _triton_sparse_mla_fwd_splitk=Mock(side_effect=lambda q, *a, **kw:
                                                        tensor((1, *q.shape), q.dtype)),
                       triton_sparse_mla_fwd=Mock(), triton_sparse_mla_decode_splitk=Mock())
        modules = patch.dict("sys.modules", {"torch": torch,
            "sglang.kernels.ops.attention.dsa": Obj(triton_sparse_mla=self.ops)})
        modules.start()
        self.addCleanup(modules.stop)
        callbacks = defaultdict(list)
        with patch.dict(os.environ, K3_HEAD_LAYOUT="resident6"), patch.object(
                tp_runtime.compat, "_register_lazy_post_import",
                side_effect=lambda name, fn: callbacks[name].append(fn)):
            tp_runtime.register()
        self.assertNotIn("sglang.srt.model_executor.pool_configurator", callbacks)
        self.assertIn("sglang.srt.layers.attention.dsa.dsa_topk_backend", callbacks)
        create = Mock()
        cls = Obj(_create_buffers=create)
        callbacks["sglang.srt.mem_cache.memory_pool"][0](Obj(DSATokenToKVPool=cls))
        self.pool = buffers()
        with patch("builtins.print"):
            cls._create_buffers(self.pool)
        create.assert_called_once_with(self.pool)
        for name in ("triton_sparse_mla", "triton_sparse_mla_decode"):
            callbacks["sglang.kernels.ops.attention.dsa." + name][-1](self.ops)

    def test_both_entry_points_and_all_layers(self):
        for f in (self.ops.triton_sparse_mla_fwd, self.ops.triton_sparse_mla_decode_splitk):
            for i, kv in enumerate(self.pool.kv_buffer):
                rows = (1024, 8, 1)[i % 3]
                width = 128 if rows == 1 else 2048
                q, rope = tensor((rows, 6, 512), "bf16"), tensor((rows, 6, 64), "bf16")
                ids = tensor((rows, 1, width), "int32")
                out = f(q, rope, kv, ids, sm_scale=0.125)
                self.assertEqual(out.shape, (1, rows, 6, 512))
                self.ops._triton_sparse_mla_fwd_splitk.assert_called_with(
                    q, rope, kv, ids, 0.125, 512, kv_splits=1 if rows == 1024 else 2)
                if rows <= 8:
                    self.ops._kv_splits_heuristic.assert_called_with(
                        rows, 48, 16, num_cu=48, target_wg_per_cu=1.0, max_kv_splits=width//64)

    def test_native_pool_guards(self):
        for attr, wrong in (("size", 1048704), ("store_dtype", "bf16"),
                            ("dsa_kv_cache_store_fp8", False), ("kv_cache_dim", 640)):
            pool = buffers()
            setattr(pool, attr, wrong)
            with self.assertRaises(RuntimeError):
                daily.layer_addresses(pool)
        for replacement in (tensor((128, 1, 656), "u8"), tensor((daily.CAPACITY, 1, 656), "u8", 8192)):
            pool = buffers()
            pool.kv_buffer[-1] = replacement
            with self.assertRaises(RuntimeError):
                daily.layer_addresses(pool)

    def test_dispatch_markers_require_all_layers(self):
        run = self.ops.triton_sparse_mla_fwd
        for rows, label in ((8, "rows8_top2048"), (1024, "rows_gt8")):
            q = tensor((rows, 6, 512), "bf16")
            rope = tensor((rows, 6, 64), "bf16")
            ids = tensor((rows, 1, 2048), "int32")
            with patch("builtins.print") as report:
                for kv in self.pool.kv_buffer[:-1]:
                    run(q, rope, kv, ids, sm_scale=1)
                report.assert_not_called()
                for _ in range(2):
                    run(q, rope, self.pool.kv_buffer[-1], ids, sm_scale=1)
                report.assert_called_once_with(f"Resident6 shape={label} layers=24", flush=True)

    def test_reject_unknown_target_and_changed_precision(self):
        run = self.ops.triton_sparse_mla_fwd
        kv = self.pool.kv_buffer[0]
        q, rope = tensor((8, 6, 512), "bf16"), tensor((8, 6, 64), "bf16")
        ids = tensor((8, 1, 2048), "int32")
        with self.assertRaises(RuntimeError):
            run(q, rope, tensor(kv.shape, "u8"), ids, sm_scale=1)
        for wrong in (tensor(q.shape, "fp8"), tensor((8, 48, 512), "bf16")):
            with self.assertRaises(ValueError):
                run(wrong, rope, kv, ids, sm_scale=1)
        with self.assertRaises(ValueError):
            run(q, rope, kv, ids, sm_scale=1, lengths=object())
        self.ops._triton_sparse_mla_fwd_splitk.assert_not_called()

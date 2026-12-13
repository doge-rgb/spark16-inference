"""K3.1 kernel and config compatibility for GB10.

Retained from the prior public inference recipe. The serving stack uses
one pipeline stage and does not install any pipeline communication hooks.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple, Union
import logging
import os

logger = logging.getLogger("k31.sm121")
_LAZY_POST_IMPORT_CBS = defaultdict(list)
_LAZY_POST_IMPORT_INSTALLED = False


def _register_lazy_post_import(target_mod: str, callback: Any) -> None:
    global _LAZY_POST_IMPORT_INSTALLED
    import importlib.abc
    import importlib.machinery
    import sys

    if target_mod in sys.modules:
        callback(sys.modules[target_mod])
        return

    _LAZY_POST_IMPORT_CBS[target_mod].append(callback)
    if _LAZY_POST_IMPORT_INSTALLED:
        return
    _LAZY_POST_IMPORT_INSTALLED = True

    class _PostImportFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname: str, path: Any, target: Any = None):
            cbs = _LAZY_POST_IMPORT_CBS.pop(fullname, None)
            if not cbs:
                return None
            if not _LAZY_POST_IMPORT_CBS and self in sys.meta_path:
                sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
            if spec is None or spec.loader is None:
                return spec
            orig_loader = spec.loader

            class _WrappedLoader(importlib.abc.Loader):
                def create_module(self, s: Any):
                    if hasattr(orig_loader, "create_module"):
                        return orig_loader.create_module(s)
                    return None

                def exec_module(self, module: Any) -> None:
                    orig_loader.exec_module(module)
                    for cb in cbs:
                        cb(module)

            spec.loader = _WrappedLoader()
            return spec

    sys.meta_path.insert(0, _PostImportFinder())

def _patch_kimi_k31_overrides_for_sm121(ov: Any) -> None:
    """Allow pure-Triton DSA on NVIDIA SM120/SM121 (GB10), where SM90/SM100-only
    FlashMLA, PrimsTS, and TRTLLM-Gen FMHA binaries have no SASS."""
    backends = getattr(ov, "_KIMI_K31_DSA_BACKENDS", ())
    if "triton" not in backends:
        ov._KIMI_K31_DSA_BACKENDS = tuple(backends) + ("triton",)
    orig_default = getattr(ov, "_kimi_k31_default_dsa_backend", None)
    if orig_default is not None and not getattr(ov, "_KIMI_SM121_PATCHED", False):
        ov._KIMI_SM121_PATCHED = True

        def _sm121_default_dsa(view: Any) -> str:
            from sglang.srt.runtime_context import get_platform

            plat = get_platform()
            if getattr(plat, "is_cuda", False) and getattr(plat, "device_sm", 0) >= 120:
                return "triton"
            return orig_default(view)

        ov._kimi_k31_default_dsa_backend = _sm121_default_dsa

def _device_optin_smem(kv: Any) -> int:
    import torch

    dev = kv.device.index if kv.device.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    return int(getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block))

def _patch_triton_sparse_mla_smem(mod: Any) -> None:
    """Cap scaled-FP8 (fp8_ds_mla) tile BLOCK_K to 32 when device shared memory
    is < 128 KiB (GB10 SM121 has 101,376 B opt-in shared memory; 64-key tiles with
    dequantized BF16 staging require 110,336 B)."""
    if getattr(mod, "_KIMI_SM121_SMEM_PATCHED", False):
        return
    mod._KIMI_SM121_SMEM_PATCHED = True

    if hasattr(mod, "_scaled_kv_block_k"):
        orig_scaled = mod._scaled_kv_block_k

        def _capped_scaled_kv_block_k(kv: Any, kv_scaled: bool) -> int:
            bk = orig_scaled(kv, kv_scaled)
            if kv_scaled and _device_optin_smem(kv) < 131072:
                return min(bk, 32)
            return bk

        mod._scaled_kv_block_k = _capped_scaled_kv_block_k
    elif hasattr(mod, "_sparse_mla_block_k"):
        orig_bk = mod._sparse_mla_block_k

        def _capped_decode_block_k(kv: Any) -> int:
            bk = orig_bk(kv)
            if _device_optin_smem(kv) < 131072:
                return min(bk, 32)
            return bk

        mod._sparse_mla_block_k = _capped_decode_block_k

def _patch_streaming_safetensors(wu: Any) -> None:
    """Stream SafeTensors shards via sequential pread + periodic POSIX_FADV_DONTNEED
    (every 256 MiB) when drop_cache_after_load=True, eliminating the 15.8 GiB mmap
    page-cache spike on 128 GB unified-memory GB10 nodes."""
    if getattr(wu, "_KIMI_STREAM_ST_PATCHED", False):
        return
    wu._KIMI_STREAM_ST_PATCHED = True
    orig_iter = wu.safetensors_weights_iterator

    def _streaming_safetensors_iterator(
        hf_weights_files: List[str],
        disable_mmap: bool = False,
        prefetch: bool = False,
        prefetch_num_threads: int = 4,
        drop_cache_after_load: bool = False,
    ):
        if not drop_cache_after_load:
            yield from orig_iter(
                hf_weights_files,
                disable_mmap=disable_mmap,
                prefetch=prefetch,
                prefetch_num_threads=prefetch_num_threads,
                drop_cache_after_load=drop_cache_after_load,
            )
            return

        import json
        import struct
        import torch

        dt_map = {
            "BF16": torch.bfloat16,
            "F16": torch.float16,
            "F32": torch.float32,
            "F64": torch.float64,
            "U8": torch.uint8,
            "I8": torch.int8,
            "I16": torch.int16,
            "I32": torch.int32,
            "I64": torch.int64,
            "BOOL": torch.bool,
            "F8_E4M3": torch.float8_e4m3fn,
        }
        has_fadv = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")

        for st_file in sorted(hf_weights_files):
            with open(st_file, "rb") as f:
                fd = f.fileno()
                hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
                hdr = json.loads(os.pread(fd, hlen, 8))
                base = 8 + hlen
                items = [
                    (v["data_offsets"][0], v["data_offsets"][1], k, v["dtype"], v["shape"])
                    for k, v in hdr.items()
                    if k != "__metadata__"
                ]
                items.sort(key=lambda x: x[0])
                since_drop = 0
                for s_off, e_off, name, dts, shape in items:
                    dt = dt_map.get(dts)
                    if dt is None:
                        # Fallback for exotic dtype
                        import safetensors

                        with safetensors.safe_open(st_file, framework="pt", device="cpu") as sf:
                            t = sf.get_tensor(name)
                        yield name, t
                        del t
                        continue
                    nbytes = e_off - s_off
                    if nbytes == 0:
                        t = torch.empty(shape, dtype=dt, device="cpu")
                    else:
                        buf = bytearray(nbytes)
                        view = memoryview(buf)
                        got = 0
                        while got < nbytes:
                            chunk = os.pread(fd, nbytes - got, base + s_off + got)
                            if not chunk:
                                raise EOFError(f"Short read in {st_file} for {name}")
                            view[got : got + len(chunk)] = chunk
                            got += len(chunk)
                        t = torch.frombuffer(buf, dtype=dt).reshape(shape)
                    yield name, t
                    del t
                    since_drop += nbytes
                    if has_fadv and since_drop >= (256 << 20):
                        try:
                            os.posix_fadvise(fd, 0, base + e_off, os.POSIX_FADV_DONTNEED)
                        except OSError:
                            pass
                        since_drop = 0
                if has_fadv:
                    try:
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    except OSError:
                        pass

    wu.safetensors_weights_iterator = _streaming_safetensors_iterator


def _patch_loader_no_prefetch_streaming(ldr: Any) -> None:
    """Patch sglang.srt.model_loader.loader so DefaultModelLoader never prefetches
    all 110 GiB of shards into Linux page cache during Init parallel, and routes
    both single-thread and multi-thread safetensors iterators through the 256 MiB
    streaming pread + POSIX_FADV_DONTNEED iterator."""
    if getattr(ldr, "_KIMI_LOADER_PATCHED", False):
        return
    ldr._KIMI_LOADER_PATCHED = True
    import sglang.srt.model_loader.weight_utils as wu

    _patch_streaming_safetensors(wu)
    stream_fn = wu.safetensors_weights_iterator

    class _NoopPrefetchHandle:
        def stop(self) -> None:
            pass

    ldr._prefetch_all_checkpoints = lambda *a, **kw: _NoopPrefetchHandle()
    ldr.safetensors_weights_iterator = stream_fn

    def _streaming_mt_wrapper(hf_weights_files: List[str], **kwargs: Any):
        return stream_fn(
            hf_weights_files,
            disable_mmap=kwargs.get("disable_mmap", False),
            prefetch=False,
            drop_cache_after_load=True,
        )

    ldr.buffered_multi_thread_safetensors_weights_iterator = _streaming_mt_wrapper

def _patch_inplace_marlin_mxfp4(mu: Any) -> None:
    """Repack MXFP4 MoE weights, E8M0 scales, and optional biases in 16-expert
    chunks in-place (plus chunked deinterleave), reducing the temporary memory
    spike on 896-expert Kimi-K3.1 layers from +20.11 GiB to <0.4 GiB."""
    if getattr(mu, "_KIMI_INPLACE_MARLIN_PATCHED", False):
        return
    mu._KIMI_INPLACE_MARLIN_PATCHED = True
    orig_prep = mu.prepare_moe_mxfp4_layer_for_marlin
    orig_deint = getattr(mu, "deinterleave_moe_mxfp4_w13_for_marlin", None)

    if orig_deint is not None:
        def _inplace_deinterleave(layer: Any) -> None:
            w13 = layer.w13_weight.data
            if w13.shape[1] % 2 != 0 or not w13.is_contiguous():
                return orig_deint(layer)
            e, n, k = w13.shape
            chunk = 16
            for i in range(0, e, chunk):
                c = min(chunk, e - i)
                tmp = w13[i : i + c].view(c, n // 2, 2, k).permute(0, 2, 1, 3).contiguous().view(c, n, k)
                w13[i : i + c].copy_(tmp)
                del tmp
            w13_scale = mu._get_optional_param(layer, "w13_weight_scale", "w13_weight_scale_inv")
            if w13_scale is not None and w13_scale.data.is_contiguous() and w13_scale.data.shape[1] == n:
                sc = w13_scale.data
                sk = sc.shape[-1]
                for i in range(0, e, chunk):
                    c = min(chunk, e - i)
                    tmp = sc[i : i + c].view(c, n // 2, 2, sk).permute(0, 2, 1, 3).contiguous().view(c, n, sk)
                    sc[i : i + c].copy_(tmp)
                    del tmp
            w13_bias = mu._get_optional_param(layer, "w13_weight_bias", "w13_bias")
            if w13_bias is not None and w13_bias.data.shape[1] == n:
                b = w13_bias.data
                w13_bias.data = b.view(e, n // 2, 2).permute(0, 2, 1).contiguous().view(e, n)

        mu.deinterleave_moe_mxfp4_w13_for_marlin = _inplace_deinterleave

    def _inplace_prepare_moe_mxfp4_layer_for_marlin(layer: Any) -> None:
        import torch

        w13 = layer.w13_weight.data
        w2 = layer.w2_weight.data
        w13_s_param = mu._get_optional_param(layer, "w13_weight_scale", "w13_weight_scale_inv")
        w2_s_param = mu._get_optional_param(layer, "w2_weight_scale", "w2_weight_scale_inv")
        w13_bias = mu._get_optional_param(layer, "w13_weight_bias", "w13_bias")
        w2_bias = mu._get_optional_param(layer, "w2_weight_bias", "w2_bias")

        moe_cfg = getattr(layer, "moe_runner_config", None)
        num_shards = 1 if (moe_cfg is not None and not moe_cfg.is_gated) else 2
        E = w13.shape[0]
        inter = w13.shape[1] // num_shards
        hidden = w13.shape[2] * 2

        if (
            w13_s_param is None
            or w2_s_param is None
            or hidden % 128 != 0
            or inter % 64 != 0
            or not w13.is_contiguous()
            or not w2.is_contiguous()
        ):
            return orig_prep(layer)

        w13_bias_data = (w13_bias.data if hasattr(w13_bias, "data") else w13_bias) if w13_bias is not None else None
        w2_bias_data = (w2_bias.data if hasattr(w2_bias, "data") else w2_bias) if w2_bias is not None else None
        param_dtype = getattr(
            layer,
            "orig_dtype",
            w13_bias_data.dtype if w13_bias_data is not None else torch.bfloat16,
        )
        device = w13.device
        layer.workspace = mu.marlin_make_workspace(device, 4)
        perm = torch.empty(0, dtype=torch.int, device=device)
        group_size = 32
        chunk = 16

        def _repack_w_inplace(w_t: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
            w_u8 = w_t.view(torch.uint8)
            flat = w_u8.reshape(E, -1)
            out_shape = None
            out_dt = None
            for i in range(0, E, chunk):
                n = min(chunk, E - i)
                sub = mu._repack_moe_fp4_weight_for_marlin(
                    w_u8[i : i + n].contiguous(),
                    num_experts=n,
                    size_n=size_n,
                    size_k=size_k,
                    perm=perm,
                )
                if out_shape is None:
                    out_shape = sub.shape[1:]
                    out_dt = sub.dtype
                flat[i : i + n].copy_(sub.view(torch.uint8).reshape(n, -1))
                del sub
            return flat.view(out_dt).reshape(E, *out_shape)

        def _repack_s_inplace(s_t: torch.Tensor, size_n: int, size_k: int) -> torch.Tensor:
            if not s_t.is_contiguous():
                s_t = s_t.contiguous()
            flat = s_t.view(torch.uint8).reshape(E, -1)
            out_shape = None
            out_dt = None
            proc = lambda ms: mu.mxfp4_marlin_process_scales(ms, input_dtype=param_dtype)
            for i in range(0, E, chunk):
                n = min(chunk, E - i)
                sn = mu._normalize_scale_tensor(s_t[i : i + n].contiguous(), param_dtype)
                sub = mu._permute_moe_fp4_scales_for_marlin(
                    sn,
                    num_experts=n,
                    size_n=size_n,
                    size_k=size_k,
                    group_size=group_size,
                    process_scales=proc,
                )
                if out_shape is None:
                    out_shape = sub.shape[1:]
                    out_dt = sub.dtype
                flat[i : i + n].copy_(sub.view(torch.uint8).reshape(n, -1))
                del sn, sub
            return flat.view(out_dt).reshape(E, *out_shape)

        def _permute_bias(bias: Any) -> Any:
            if bias is None:
                return None
            return torch.stack([mu.marlin_permute_bias(bias[i].to(param_dtype)) for i in range(E)])

        w13_s = w13_s_param.data if hasattr(w13_s_param, "data") else w13_s_param
        w2_s = w2_s_param.data if hasattr(w2_s_param, "data") else w2_s_param

        w13_m = _repack_w_inplace(w13, inter * num_shards, hidden)
        w2_m = _repack_w_inplace(w2, hidden, inter)
        w13_sm = _repack_s_inplace(w13_s, inter * num_shards, hidden)
        w2_sm = _repack_s_inplace(w2_s, hidden, inter)

        layer.w13_weight = torch.nn.Parameter(w13_m, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_m, requires_grad=False)
        layer.w13_weight_scale = torch.nn.Parameter(w13_sm, requires_grad=False)
        layer.w2_weight_scale = torch.nn.Parameter(w2_sm, requires_grad=False)
        if w13_bias_data is not None:
            layer.w13_weight_bias = torch.nn.Parameter(_permute_bias(w13_bias_data), requires_grad=False)
        if w2_bias_data is not None:
            layer.w2_weight_bias = torch.nn.Parameter(_permute_bias(w2_bias_data), requires_grad=False)
        for stale in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
            if hasattr(layer, stale):
                delattr(layer, stale)
        torch.cuda.empty_cache()

    mu.prepare_moe_mxfp4_layer_for_marlin = _inplace_prepare_moe_mxfp4_layer_for_marlin

def _patch_speculators_dspark_config(hfc_mod: Any) -> None:
    if getattr(hfc_mod, "_KIMI_SPECULATORS_CFG_PATCHED", False):
        return
    hfc_mod._KIMI_SPECULATORS_CFG_PATCHED = True
    parser_cls = getattr(hfc_mod, "HfModelConfigParser", None)
    if parser_cls is None:
        return
    orig_parse = parser_cls.parse

    def _patched_parse(
        self: Any,
        model: Any,
        trust_remote_code: bool,
        revision: Optional[str] = None,
        **kwargs: Any,
    ):
        import json as _json

        cfg_file = os.path.join(str(model), "config.json") if isinstance(model, (str, os.PathLike)) else ""
        if cfg_file and os.path.isfile(cfg_file):
            try:
                raw = _json.load(open(cfg_file, "r"))
            except Exception:
                raw = None
            if (
                isinstance(raw, dict)
                and not raw.get("model_type")
                and raw.get("speculators_model_type") == "dspark"
                and isinstance(raw.get("transformer_layer_config"), dict)
            ):
                from transformers import AutoConfig

                tlc = dict(raw["transformer_layer_config"])
                layer_model_type = tlc.pop("model_type", "qwen3")
                merged = {**tlc}
                for k, v in raw.items():
                    if k not in ("transformer_layer_config", "auto_map"):
                        merged[k] = v
                aux_ids = raw.get("aux_hidden_state_layer_ids")
                if aux_ids and "target_layer_ids" not in merged:
                    env_aux = os.environ.get("KIMI_TEST_DSPARK_AUX_IDS", "")
                    if env_aux:
                        aux_ids = [int(x) for x in env_aux.split(",") if x.strip()]
                    merged["target_layer_ids"] = list(aux_ids)
                    merged.setdefault("num_target_layers", max(int(max(aux_ids)) + 1, int(os.environ.get("KIMI_TEST_NUM_LAYERS", "93"))))
                merged["architectures"] = raw.get("architectures") or ["DSparkDraftModel"]
                cfg_obj = AutoConfig.for_model(layer_model_type, **merged)
                for k, v in merged.items():
                    if not hasattr(cfg_obj, k):
                        setattr(cfg_obj, k, v)
                cfg_obj._name_or_path = str(model)
                return cfg_obj
        return orig_parse(self, model, trust_remote_code, revision=revision, **kwargs)

    parser_cls.parse = _patched_parse

def _patch_kimi_k3_spec_sm121(kh: Any) -> None:
    if getattr(kh, "_KIMI_SM121_SPEC_PATCHED", False):
        return
    kh._KIMI_SM121_SPEC_PATCHED = True
    orig_apply = kh.apply_kimi_k3_spec_backend_defaults

    def _sm121_spec_defaults(server_args: Any) -> None:
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.runtime_context import get_platform

        cfg = resolving_view(server_args)
        plat = get_platform()
        if cfg.speculative_algorithm is not None and getattr(plat, "is_cuda", False) and getattr(plat, "device_sm", 0) >= 120:
            if cfg.linear_attn_verify_backend is None:
                declare_resolution(
                    server_args,
                    "apply_kimi_k3_spec_backend_defaults",
                    linear_attn_verify_backend="triton",
                )
            if cfg.speculative_draft_attention_backend is None:
                declare_resolution(
                    server_args,
                    "apply_kimi_k3_spec_backend_defaults",
                    speculative_draft_attention_backend="triton",
                )
            return
        return orig_apply(server_args)

    kh.apply_kimi_k3_spec_backend_defaults = _sm121_spec_defaults

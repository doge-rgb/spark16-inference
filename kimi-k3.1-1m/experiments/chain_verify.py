"""Opt-in KDA verification experiment for one static eight-position graph.

Bind only in a disposable process using the pinned source. The callback
selects the test graph during construction. All other graph captures and
unsupported shapes retain the runtime dispatch. No files are patched.
"""
from functools import wraps
from hashlib import sha256
import inspect

BACKEND = "eb6abe38f89f8817ca96f290e64a94dd470824334ee8ff515bb0173a62fef6bd"
FUSED = "7b8a2e5005a495c604527fe8fdb7f109ebfbc70ae0e4eadc3f1cc28187e3c77a"


def eligible(backend, torch, args):
    x = args["mixed_qkv"]
    layer = args["layer"]
    if (not x.is_cuda or torch.cuda.get_device_capability(x.device) != (12, 1)
            or x.dtype != torch.bfloat16 or x.shape != (8, 2304) or x.stride(-1) != 1
            or args["draft_token_num"] != 8 or layer.bias is not None
            or layer.lower_bound != -5.0 or backend.accept_lens_pool is not None
            or (layer.num_q_heads, layer.num_k_heads, layer.num_v_heads) != (6, 6, 6)
            or (layer.head_q_dim, layer.head_k_dim, layer.head_v_dim) != (128, 128, 128)
            or any(args[k] is not None for k in (
                "retrieve_next_token", "retrieve_next_sibling",
                "retrieve_parent_token", "intermediate_state_cache"))):
        return False

    def packed(t, dtype, n):
        return (isinstance(t, torch.Tensor) and t.device == x.device
                and t.dtype == dtype and t.numel() == n and t.is_contiguous())

    if (not packed(layer.conv_weights, torch.float32, 2304 * 4)
            or layer.conv_weights.shape != (2304, 4)
            or not packed(layer.A_log, torch.float32, 6)
            or not packed(layer.dt_bias, torch.float32, 768)
            or not all(packed(args[k], torch.int32, 1) and args[k].ndim == 1
                       for k in ("cache_indices", "intermediate_state_indices"))):
        return False
    for name, count in (("a", 6144), ("b", 48)):
        t = args[name]
        if (t.dtype != x.dtype or t.device != x.device or t.numel() != count
                or t.ndim < 2 or t.stride(-1) != 1):
            return False
    conv, state = args["conv_states"], args["ssm_states"]
    win = args["intermediate_conv_window_cache"]
    if (conv.ndim != 3 or conv.shape[1:] != (3, 2304) or conv.shape[0] < 1
            or not packed(conv, x.dtype, conv.shape[0] * 3 * 2304)
            or state.shape != (conv.shape[0], 6, 128, 128)
            or not packed(state, torch.float32, state.shape[0] * 6 * 128 * 128)
            or win.ndim != 4 or win.device != x.device or win.dtype != x.dtype
            or win.shape[1:] != (8, 3, 2304) or not win.is_contiguous()
            or win.shape[0] < 1):
        return False
    ring = {k: args[k] for k in (
        "replayssm_rawv", "replayssm_rawk", "replayssm_g", "replayssm_beta")}
    raw = ring["replayssm_rawv"]
    return (raw is not None and raw.ndim == 4 and raw.shape[2] in (8, 16)
            and raw.shape[0] > 0
            and backend._replayssm_ring_ok(layer=layer, draft_token_num=8,
                                            mixed_qkv=x, **ring)
            and all(t.shape[0] == raw.shape[0] for t in ring.values()))


def bind_chain(module, active, captured):
    """Return a binder for isolated operator checks. Invoke once per process."""
    if sha256(inspect.getsource(module).encode()).hexdigest() != BACKEND:
        raise RuntimeError("unexpected KDA backend revision")
    import torch
    from sglang.kernels.ops.attention.linear import fused_kda_conv_recurrent_verify as op
    if (sha256(inspect.getsource(op).encode()).hexdigest() != FUSED
            or op.KDA_VERIFY_BLOCK_V != 4):
        raise RuntimeError("unexpected KDA verifier revision or tile")
    backend = module.KDAAttnBackend
    original, check = backend.__init__, backend._can_run_fused_chain_verify
    if getattr(check, "_chain_bound", False):
        raise RuntimeError("only one experiment per backend")

    def single_warp(**kw):
        if not active() or not kw.get("cache_ring") or op.KDA_VERIFY_BLOCK_V != 4:
            raise RuntimeError("chain verifier outside selected replay graph")
        ring_id = kw.get("ring_indices")
        if ring_id is not None and (ring_id.dtype != torch.int32 or ring_id.shape != (1,)
                                    or ring_id.device != kw["mixed_qkv"].device):
            raise RuntimeError("unsupported ring index")
        return op.fused_kda_conv_gating_verify(num_warps=1, **kw)

    def bind(instance):
        vk = instance.kernel_dispatcher.verify_kernel
        if (instance._fused_chain_verify_fn is None
                and type(vk) is module.TritonKDAKernel and vk.supports_fused_chain_verify):
            instance._fused_chain_verify_fn = single_warp

    @wraps(original)
    def init(instance, *a, **kw):
        original(instance, *a, **kw)
        bind(instance)

    @wraps(check)
    def select(instance, **kw):
        if instance._fused_chain_verify_fn is not single_warp:
            return check(instance, **kw)
        if not active() or not eligible(instance, torch, kw):
            return False
        if torch.cuda.is_current_stream_capturing():
            captured(kw["layer"].layer_id)
        return True

    select._chain_bound = True
    backend.__init__, backend._can_run_fused_chain_verify = init, select
    return bind

"""Experimental single-request, six-head attention on the native 128K pool."""
from functools import wraps

from experiments import ordered_index
from experiments.dense_verify import local_verify
from experiments.resident_prefill import resident_prefill
from owner_cache import LATENT_BYTES, LAYERS


CAPACITY = 131200


def layer_addresses(pool):
    """Accept only full, disjoint FP8 histories. Inspect metadata, never KV values."""
    import torch

    buffers = pool.kv_buffer
    if (len(buffers) != LAYERS or pool.size != CAPACITY or
            pool.kv_cache_dim != LATENT_BYTES or not pool.dsa_kv_cache_store_fp8 or
            pool.store_dtype != torch.uint8):
        raise RuntimeError("expected the native daily DSA pool")
    device = buffers[0].device
    if device.type != "cuda" or torch.cuda.get_device_capability(device) != (12, 1):
        raise RuntimeError("resident6 requires SM121")
    spans = []
    for buf in buffers:
        if (buf.device != device or buf.dtype != torch.uint8 or not buf.is_contiguous()
                or buf.shape[1:] != (1, LATENT_BYTES) or buf.shape[0] < pool.size
                or not buf.data_ptr()):
            raise RuntimeError("unexpected resident DSA layer")
        spans.append((buf.data_ptr(), buf.data_ptr() + buf.numel()))
    spans.sort()
    if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
        raise RuntimeError("resident DSA layers overlap")
    return {buf.data_ptr(): layer for layer, buf in enumerate(buffers)}


def install(register):
    """Keep native storage and accounting. Only intercept the target DSA pool."""
    layers = {}
    coverage = {"rows8_top2048": set(), "rows_gt8": set()}
    ordered_index.install(register, order=True)

    def storage(module):
        cls = module.DSATokenToKVPool
        create = cls._create_buffers

        @wraps(create)
        def allocate(pool, *args, **kwargs):
            result = create(pool, *args, **kwargs)
            if pool.layer_num == LAYERS:
                if layers:
                    raise RuntimeError("expected one resident target pool")
                layers.update(layer_addresses(pool))
                print(f"Resident6 layers={len(layers)} capacity={pool.size}", flush=True)
            return result

        cls._create_buffers = allocate

    def intercept(name):
        def patch(module):
            original = getattr(module, name)

            @wraps(original)
            def dispatch(q_nope, q_rope, kv, indices, *args, **options):
                rows = q_nope.shape[0]
                layer = layers.get(kv.data_ptr())
                if not rows or (layer is None and kv.shape[-1] != LATENT_BYTES):
                    return original(q_nope, q_rope, kv, indices, *args, **options)
                if layer is None:
                    raise RuntimeError("unregistered resident DSA layer")
                if (args or options.pop("lengths", None) is not None or
                        not 1 <= rows <= 1024 or indices.shape[:2] != (rows, 1) or
                        indices.ndim != 3 or not 1 <= indices.shape[2] <= 2048 or
                        any(x.device != kv.device for x in (q_nope, q_rope, indices))):
                    raise ValueError("unsupported resident attention arguments")
                # An eight-row prompt tail has the same split policy as DSpark
                # verification. Either Triton entry point can receive that shape.
                block = rows == 8 and indices.shape[2] == 2048
                kernel = local_verify if block else resident_prefill
                answer = kernel(q_nope, q_rope, kv, indices, **options)
                if answer.shape != (1, rows, 6, 512) or answer.dtype != q_nope.dtype:
                    raise RuntimeError("unexpected resident attention output")
                # Count Python dispatches, including graph capture. Replays run
                # without these hooks. Never read device data for diagnostics.
                if block or rows > 8:
                    shape = "rows8_top2048" if block else "rows_gt8"
                    seen = coverage[shape]
                    if layer not in seen:
                        seen.add(layer)
                        if len(seen) == LAYERS:
                            print(f"Resident6 shape={shape} layers={LAYERS}", flush=True)
                return answer

            setattr(module, name, dispatch)
        return patch

    register("sglang.srt.mem_cache.memory_pool", storage)
    base = "sglang.kernels.ops.attention.dsa."
    register(base + "triton_sparse_mla", intercept("triton_sparse_mla_fwd"))
    register(base + "triton_sparse_mla_decode", intercept("triton_sparse_mla_decode_splitk"))

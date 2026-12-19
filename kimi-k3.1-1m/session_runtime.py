"""Experimental 1M single-request adapter for the pinned SGLang interfaces.

Local-only FULL + recurrent cache. This module owns no CUDA buffers and
cannot convert a metadata match into a hit without the native cache.
"""
from functools import wraps
import json
from pathlib import Path

from experiments.edit_history import History, PAGE


def identity():
    pins = json.loads(Path(__file__).with_name("benchmarks").joinpath("manifest.json").read_text())
    target = pins["target"]["commit"]
    return {"target": target, "draft": pins["draft"]["commit"],
            "tokenizer": target, "template": target, "layout": "joined-1m-session-v1",
            "precision": "fp8-kv/native-kda/mxfp4", "runtime": pins["sglang_commit"]}


def attach(cls, name, handler):
    """Wrap one pinned method while retaining its original calling convention."""
    native = getattr(cls, name)

    @wraps(native)
    def dispatch(*args, **kwargs):
        return handler(native, *args, **kwargs)

    setattr(cls, name, dispatch)


def local_hybrid(cache):
    if (cache.page_size != PAGE or cache.disable or cache.is_swa_enabled
            or cache.request_mamba_only or not cache.is_mamba_enabled
            or not cache.enable_mamba_extra_buffer or cache.tree_core.is_eagle
            or cache.linker is not None or cache.cache_controller is not None
            or len(cache._components_tuple) != 2
            or any(getattr(c, "quantizes_checkpoints", False) for c in cache._components_tuple)):
        raise RuntimeError("session requires 64-position pages and native local KV + KDA")


def complete(req):
    reason = req.finished_reason
    return (type(reason).__name__ in ("FINISH_LENGTH", "FINISH_MATCHED_TOKEN",
                                      "FINISHED_MATCHED_REGEX", "FINISH_MATCHED_STR")
            and getattr(reason, "matched", None) != "NaN happened"
            and not req.discard_output_reason and not req.retraction_count)


class Session:
    def __init__(self):
        self.history = History(identity())

    def bind(self, native, req, *args, **kwargs):
        native(req, *args, **kwargs)
        plain = not req.skip_radix_cache_insert and all(getattr(req, key) is None for key in (
            "session", "positional_embed_overrides", "input_embeds", "multimodal_inputs"))
        turn = self.history.open(req.origin_input_ids if plain else (), req.cache_salt,
                                 req.extra_key, text_only=plain)
        req._k3_turn = turn
        req.extra_key = turn.ticket.namespace
        req.skip_radix_cache_insert = not turn.ticket.writable

    def forward(self, native, worker, batch, *args, **kwargs):
        result = native(worker, batch, *args, **kwargs)
        if batch.forward_mode.is_idle():
            return result
        if worker._kv_injector.swa_ring_size is not None or len(batch.reqs) > 1:
            raise RuntimeError("expected one request with page-addressable draft history")
        for i, req in enumerate(batch.reqs):
            turn = getattr(req, "_k3_turn", None)
            if turn is not None:
                turn.injected = int(batch.extend_lens[i]) + int(batch.prefix_lens[i])
        return result

    def lookup(self, native, cache, params, result):
        turn = getattr(params.req, "_k3_turn", None)
        if result.host_hit_length or result.mamba_host_hit_length:
            raise RuntimeError("offloaded checkpoints are unsupported")
        if result.device_prefix_len and not self.history.accepts(turn, result.device_prefix_len):
            # This includes evicted or partial matches. Reject before native COW.
            result = cache.tree_core.empty_match_result
        match = native(cache, params, result)
        if match.device_prefix_len:
            if not self.history.accepts(turn, match.device_prefix_len):
                raise RuntimeError("native match changed after validation")
            if params.cow_mamba:
                self.history.record_copy(turn, match.device_prefix_len,
                                         params.req.kv.mamba_cow_src_index)
        return match

    def save(self, native, cache, req, *, up_to, **kwargs):
        turn = getattr(req, "_k3_turn", None)
        boundary = req.kv.mamba_last_track_seqlen
        if (req.skip_radix_cache_insert or req.finished()
                or not self.history.can_save(turn, up_to, boundary)):
            return
        local_hybrid(cache)
        native(cache, req, up_to=up_to, **kwargs)
        self.history.stage(turn, req.origin_input_ids, req.kv.cache_protected_len, boundary)

    def defer(self, component, req, token_ids_len, checkpoint_len):
        return req.finished() or not self.history.can_save(
            getattr(req, "_k3_turn", None), token_ids_len, checkpoint_len)

    def release(self, native, cache, req, *, checkpointed):
        if checkpointed:
            self.history.clear()
            raise RuntimeError("decode must release its private tail without insertion")
        turn = getattr(req, "_k3_turn", None)
        try:
            result = native(cache, req, checkpointed=False)
        except BaseException:
            self.history.close(turn, success=False)
            raise
        saved = self.history.close(turn, success=complete(req)) if turn is not None else False
        if turn and turn.ticket.writable:
            print(f"Session input={turn.ticket.input_length} restored={turn.ticket.restored} "
                  f"published={int(saved)}", flush=True)
        return result

    def tree(self, module):
        cls = module.UnifiedRadixCache

        def initialize(native, cache, *args, **kwargs):
            native(cache, *args, **kwargs)
            local_hybrid(cache)

        def reset(native, cache, *args, **kwargs):
            self.history.clear()
            return native(cache, *args, **kwargs)

        def claim(native, cache, req):
            # Native release reads the skip flag after claiming the row.
            req.skip_radix_cache_insert = True
            return native(cache, req)

        for method, handler in (("__init__", initialize), ("reset", reset),
                                ("_finalize_match_result", self.lookup), ("checkpoint", self.save),
                                ("claim_kv_row", claim), ("on_release", self.release)):
            attach(cls, method, handler)

    def recurrent(self, module):
        if not hasattr(module.MambaComponent, "_defers_checkpoint"):
            raise RuntimeError("incompatible recurrent cache API")
        def defer(component, req, token_ids_len, checkpoint_len):
            return self.defer(component, req, token_ids_len, checkpoint_len)
        module.MambaComponent._defers_checkpoint = defer


def install(register):
    from experiments.grammar_exchange import install as install_grammar
    session = Session()
    register("sglang.srt.constrained.grammar_manager", install_grammar)
    register("sglang.srt.managers.schedule_batch", lambda mod: attach(mod.Req, "__init__", session.bind))
    register("sglang.srt.mem_cache.unified_cache.components.mamba", session.recurrent)
    register("sglang.srt.mem_cache.unified_radix_cache", session.tree)
    register("sglang.srt.speculative.dspark_components.dspark_worker_v2",
             lambda mod: attach(mod.DSparkWorkerV2, "_forward_prefill", session.forward))
    return session

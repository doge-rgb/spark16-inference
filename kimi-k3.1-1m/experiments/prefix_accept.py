"""Use the pinned greedy verifier on the admitted prefix, with an 8-slot result.

The full target score tensor stays in the original layout. Only rows known
to have executed the experts can supply a prediction or bonus. Sampling,
folded acceptance, grammar and simulated acceptances are outside this trial.
"""
from hashlib import sha256
import inspect

VERIFY_SOURCE = "7e7170256cae078fd1affa4fc18d1699d5274b6f29949ee0a4f85785c5b92176"


def bind_prefix_accept():
    from sglang.srt.speculative.dspark_components import dspark_verify as verify
    from sglang.kernels.ops.speculative.dspark import dspark_accept as accept
    from sglang.kernels.ops.speculative.dspark import dspark_verify_window as window
    for mod,pin in [(verify,VERIFY_SOURCE),
                    (accept,"e83c6eeff03d611e8a014afab15113c8922d45368599252bd0ba7ab6f04a433f"),
                    (window,"97feb894b134dd414dea89a9bccc57067768857e49182685ae0d4f8084fa5685")]:
        if sha256(inspect.getsource(mod).encode()).hexdigest()!=pin:
            raise RuntimeError("unexpected verification build")

    def commit(executor,gate,kw,guard):
        guard(executor,gate,kw)
        width=gate.width
        if type(width) is not int or width not in (2,4,6,8):
            raise ValueError("unsupported greedy prefix")
        count,bonus,trim=accept.AcceptGreedy.execute(
            candidates=kw["verify_ids_2d"][:,:width],
            target_logits=kw["target_logits"][:width],
            verify_num_draft_tokens=width)
        return verify.build_accept_outs(
            correct_len=count,bonus=bonus,cap_trim_lens=trim,
            prefix_lens=kw["prefix_lens"],draft_tokens=kw["draft_tokens"],
            gamma=7,verify_num_draft_tokens=8,
            tp_sync=executor._tp_sync,sync_site=verify.SpecTpSyncSite.DSPARK_ACCEPT_GREEDY)
    return commit

"""Try complete K reductions for Kimi's small MXFP4 expert tiles on SM121.

Diagnostic only. This changes the placement of FP32 partial sums and can
change BF16 outputs. It must be compared with the stock arithmetic as well
as with itself under different proposal counts. Compile private copies of
the pinned open-source headers in a disposable process.
"""
import hashlib
import inspect
from pathlib import Path
import tempfile

PINS = {
    "marlin_template.h": "c9aba6affa47a35db390f526d566247422bd619667ea2fc5fd8b80b4419d8e75",
    "kernel.h": "f42c7952f3e0e61216e926f8ec5c8ef375e1077f88b43c2331a5ce26167f076f",
    "moe_wna16_marlin.cuh": "f32a4c584f63c663581c1794af4c51002ef5dc9aa76b6dadacbe651e48847d84",
}
WRAPPER = "ce5f1d5e78acc4465c87053cff78d0fb6b963c6ef5f9ebc0435a6e251bbcaaab"
ANCHOR = "  int slice_row = (iters * blockIdx.x) % k_tiles;"
CHANGE = """
  // Local experiment: make every small K3 projection tile reduce all K
  // fragments in one CTA. Adjacent candidate counts may change the number
  // of experts and grid tail, but cannot insert a split inside a K stripe.
  if constexpr (kIsEP && m_block_size_8 && w_type == host::kFE2M1f &&
                s_type == host::kFE8M0fnu && group_blocks == 2) {
    if ((prob_k == 3584 && prob_n == 768 && top_k == 16 && prob_m <= 8) ||
        (prob_k == 384 && prob_n == 3584 && top_k == 1 && prob_m <= 128)) {
      iters = k_tiles * div_ceil(n_tiles * parallel, gridDim.x);
    }
  }
"""


def patched_header(text):
    if text.count(ANCHOR) != 1:
        raise ValueError("unknown Marlin partition layout")
    return text.replace(ANCHOR, CHANGE + ANCHOR)


def prepare_headers(root, dst):
    directory=Path(dst)/"marlin_moe"
    directory.mkdir()
    for name, expected in PINS.items():
        raw=(Path(root)/"marlin_moe"/name).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError("unexpected Marlin source: "+name)
        if name=="marlin_template.h":
            raw=patched_header(raw.decode()).encode()
        (directory/name).write_bytes(raw)
    (Path(dst)/"marlin").symlink_to((Path(root)/"marlin").resolve(),target_is_directory=True)
    return str(directory/"moe_wna16_marlin.cuh")


def build_small_gemm():
    """Precompile the two specializations. No model or global hook is installed."""
    import importlib
    import torch
    from sglang.kernels.jit.utils import load_jit, make_cpp_args
    if torch.cuda.get_device_capability() != (12,1):
        raise ValueError("SM121 only")
    mod=importlib.import_module("sglang.kernels.ops.moe.moe_wna16_marlin")
    code=inspect.getsource(mod)
    if hashlib.sha256(code.encode()).hexdigest()!=WRAPPER:
        raise ValueError("unexpected Marlin wrapper")
    root=Path(mod.__file__).resolve().parents[2]/"jit"/"csrc"/"gemm"
    kernels={}
    with tempfile.TemporaryDirectory(prefix="whole-k-") as folder:
        header=prepare_headers(root,folder)
        for down in (False, True):
            key=(torch.bfloat16,True,True,False,down,False)
            args=make_cpp_args(*key)
            kernels[key]=load_jit("moe_whole_k_"+hashlib.sha256(CHANGE.encode()).hexdigest()[:12],
                *args,cuda_files=[header],
                cuda_wrappers=[("moe_wna16_marlin_gemm",f"moe_wna16_marlin_gemm<{args}>")])
    env=dict(vars(mod))
    exec(compile(code,mod.__file__,"exec"),env)
    env["_jit_moe_wna16_marlin_module"]=lambda *k:kernels[k]
    return env["moe_wna16_marlin_gemm"]

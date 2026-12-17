"""One-device correctness test for the optional eight-shard CUDA layout.

Run with python -m experiments.projection_layout on SM121. The caller fills
both banks in device memory. No training, weights or transport are required.
"""
from hashlib import sha256
from pathlib import Path
import ctypes
import json
import subprocess
import tempfile

HEADER = Path(__file__).with_suffix(".cuh")
DIGEST = "e7d21efdfe44dccb099de49a9d0e95d1207dbeef44c8138888a3e7046f8f4ac0"
ROW_BYTES = (2240, 1344, 1792)

CALL = r"""
#include "projection_layout.cuh"
using namespace projection_layout;

extern "C" int rearrange(cudaStream_t stream, int kind, int rows, int slot,
                         const float* input, char* send, char* peers_in,
                         const unsigned* selected, void* output, void* dense) {
    if (rows < 1 || rows > 8 || slot < 0 || slot >= 8 ||
        !send || !peers_in || !output || !selected) return 1;
    if (kind < 2 && (!input || !dense)) return 1;
    unsigned blocks = (rows * (part/4) + 127) / 128;
    if (kind == 0) {
        unsigned pitch = rows * part * 4;
        send_front<false><<<blocks,128,0,stream>>>(input, send, rows);
        receive_front<false><<<dim3(blocks,peers),128,0,stream>>>(
            send,peers_in,selected,pitch,peers*pitch,slot,rows,
            static_cast<float*>(output),static_cast<__nv_bfloat16*>(dense));
    } else if (kind == 1) {
        unsigned pitch = rows * (gate * 4 + latent * 2);
        send_front<true><<<blocks,128,0,stream>>>(input, send, rows);
        receive_front<true><<<dim3(blocks,peers),128,0,stream>>>(
            send,peers_in,selected,pitch,peers*pitch,slot,rows,
            static_cast<float*>(output),static_cast<__nv_bfloat16*>(dense));
    } else if (kind == 2) {
        unsigned pitch = rows * up * 2;
        receive_up<<<dim3((rows * (up/8) + 127) / 128,peers),128,0,stream>>>(
            send,peers_in,selected,pitch,peers*pitch,slot,rows,
            static_cast<__nv_bfloat16*>(output));
    } else return 1;
    return (int)cudaPeekAtLastError();
}
"""


def build():
    data = HEADER.read_bytes()
    if sha256(data).hexdigest() != DIGEST:
        raise ValueError("layout revision mismatch")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / HEADER.name).write_bytes(data)
        (root / "check.cu").write_text(CALL)
        subprocess.run(["nvcc", "-std=c++17", "-O3", "-arch=sm_121",
                        "-Xcompiler=-fPIC", "--shared", "check.cu", "-o", "check.so"],
                       cwd=root, check=True, timeout=120)
        lib = ctypes.CDLL(str(root / "check.so"))
    ptr = ctypes.c_void_p
    lib.rearrange.argtypes = [ptr] + [ctypes.c_int] * 3 + [ptr] * 6
    return lib.rearrange


def compare(torch, actual, expected):
    if (actual.dtype != expected.dtype or actual.shape != expected.shape
            or not actual.is_contiguous()):
        raise ValueError("shape or dtype mismatch")
    if not torch.equal(actual.view(torch.uint8), expected.contiguous().view(torch.uint8)):
        raise ValueError("different representation")
    return expected.numel()


def run(seed=711):
    import torch
    if torch.cuda.get_device_capability() != (12, 1):
        raise ValueError("this example requires SM121")
    torch.manual_seed(seed)
    call = build()
    stream = torch.cuda.current_stream().cuda_stream
    checks = 0
    elements = 0
    for rows in (8, 7, 4, 1):
        for kind, size in enumerate(ROW_BYTES):
            for bank in (1, 0):
                shape = (8, rows)
                if kind == 2:
                    plain = torch.randn(*shape, 896, device="cuda", dtype=torch.bfloat16)
                    wire = plain.view(torch.uint8)
                    ref = plain.permute(1, 0, 2).reshape(rows, -1)
                else:
                    matrix = torch.randn(*shape, 1328, device="cuda")
                    router = matrix[:, :, 768:880]
                    hidden = matrix[:, :, 880:]
                    ref = router.permute(1, 0, 2).reshape(rows, -1)
                    routed = hidden.permute(1, 0, 2).reshape(rows, -1).bfloat16()
                    wire = torch.cat((router.view(torch.uint8),
                                      (hidden.bfloat16() if kind else hidden).view(torch.uint8)), -1)
                wire = wire.reshape(8, -1)
                if wire.shape != (8, size * rows):
                    raise ValueError("unexpected message shape")
                others = torch.full((2, 8, size * rows), 0xA3, dtype=torch.uint8, device="cuda")
                selected = torch.tensor([bank], dtype=torch.int32, device="cuda")
                out = torch.empty_like(ref, memory_format=torch.contiguous_format)
                dense = None if kind == 2 else torch.empty_like(routed)
                for sender in range(8):
                    local = wire[sender].clone() if kind == 2 else torch.empty_like(wire[sender])
                    others[bank].copy_(wire)
                    others[bank, sender].fill_(0xEC)
                    err = call(stream, kind, rows, sender,
                               None if kind == 2 else matrix[sender].data_ptr(),
                               local.data_ptr(), others.data_ptr(), selected.data_ptr(),
                               out.data_ptr(), None if dense is None else dense.data_ptr())
                    if err or not torch.equal(local, wire[sender]):
                        raise ValueError("launch or sender layout error")
                    elements += compare(torch, out, ref)
                    if dense is not None:
                        elements += compare(torch, dense, routed)
                    checks += 1
    return dict(seed=seed, checks=checks, output_elements=elements, header=DIGEST)


if __name__ == "__main__":
    print(json.dumps(run()))

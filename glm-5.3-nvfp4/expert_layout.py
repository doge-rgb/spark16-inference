"""Logical expert placement for a 753B GLM checkpoint. Standard library only."""
import argparse
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Slice:
    first_expert: int
    stop_expert: int
    intermediate_start: int
    intermediate_stop: int

    def local_id(self, expert):
        if type(expert) is not int or not 0 <= expert < 256:
            raise ValueError("expected a global routed expert ID")
        return expert - self.first_expert if self.first_expert <= expert < self.stop_expert else None

    def interval(self, projection, component):
        """Return (axis, start, stop) for a single matrix, before gate/up fusion."""
        if projection not in {"gate", "up", "down"}:
            raise ValueError("unknown projection")
        if component in {"global_scale", "input_scale"}:
            return None
        if component not in {"packed_nvfp4", "block_scale", "draft_bf16"}:
            raise ValueError("unknown representation")
        start, stop = self.intermediate_start, self.intermediate_stop
        if projection != "down":
            return 0, start, stop
        stride = {"packed_nvfp4": 2, "block_scale": 16, "draft_bf16": 1}[component]
        return 1, start // stride, stop // stride

    def select(self, tensor, projection, component):
        """Slice a tensor supporting narrow(). Keep replicated scalars intact."""
        span = self.interval(projection, component)
        if span is None:
            if tensor.numel() != 1:
                raise ValueError("expected a single expert scale")
            return tensor
        axis, start, stop = span
        columns = {"packed_nvfp4": 2, "block_scale": 16, "draft_bf16": 1}[component]
        full = (6144, 2048) if projection == "down" else (2048, 6144)
        if tuple(tensor.shape) != (full[0], full[1] // columns):
            raise ValueError("unexpected unsharded projection")
        return tensor.narrow(axis, start, stop - start)


def placement(rank, ep=8):
    if type(rank) is not int or rank not in range(16) or type(ep) is not int or ep not in (8, 16):
        raise ValueError("expected logical rank 0..15 and EP8 or EP16")
    copies = 16 // ep
    block, part = divmod(rank, copies)
    width = 2048 // copies
    count = 256 // ep
    return Slice(block * count, (block + 1) * count, part * width, (part + 1) * width)


def audit(ep):
    plan = [placement(i, ep) for i in range(16)]
    for expert in range(256):
        owners = [s for s in plan if s.local_id(expert) is not None]
        if len(owners) != 16 // ep:
            raise ValueError("incorrect expert multiplicity")
        for projection in ("gate", "up", "down"):
            for name, divisor in (("packed_nvfp4", 2), ("block_scale", 16), ("draft_bf16", 1)):
                cursor = 0
                for owner in owners:
                    axis, lo, hi = owner.interval(projection, name)
                    if axis != int(projection == "down") or lo != cursor or hi <= lo:
                        raise ValueError("overlap or hole in projection")
                    cursor = hi
                if cursor != (2048 // divisor if projection == "down" else 2048):
                    raise ValueError("incomplete projection")
    return [asdict(row) for row in plan]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ep", type=int, choices=[8, 16], default=8)
    print(json.dumps(audit(parser.parse_args().ep), indent=2))

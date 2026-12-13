"""Inference rank layout. Physical asset tags and network addressing stay external."""
from dataclasses import dataclass, asdict
import json

# Pair slots are ordered by the cache assignment. Two carry the TP ring.
# Last position on each switch has no direct peer.
GROUPS = ((0, 5, 3, 4, 15, 1, 6, 2), (10, 11, 8, 13, 14, 12, 7, 9))

@dataclass(frozen=True)
class Assignment:
    rank: int
    switch: str
    slot: int
    partner: int | None
    experts: tuple[int,int]
    tensor_slice: int
    cache_layers: tuple[int,int,int]

def layout():
    assert sorted(sum(GROUPS,()))==list(range(16))
    out={}
    for side,group in enumerate(GROUPS):
        for slot,rank in enumerate(group):
            ep,tensor_slice=divmod(rank,8)
            out[rank]=Assignment(rank,'AB'[side],slot,GROUPS[1-side][slot] if slot<7 else None,
                                 (448*ep,448*(ep+1)-1),tensor_slice,(slot,slot+8,slot+16))
    for rank,row in out.items():
        nxt=out[(rank+1)%16]
        if row.switch!=nxt.switch:
            assert row.partner==nxt.rank
    return [out[r] for r in range(16)]

if __name__=='__main__':
    print(json.dumps(list(map(asdict,layout())),indent=2))

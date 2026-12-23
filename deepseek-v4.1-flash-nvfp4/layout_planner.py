#!/usr/bin/env python3
"""Host-independent 16-GPU sharding & collective geometry planner for DeepSeek-V4.1-Flash-1214 NVFP4.

Models the exact rank assignment across two 8-port 200 GbE switches bridged by 7 or 8 direct
200 GbE cross-island links:
  - TP = 16 across all 16 GB10 GPUs (4 local query heads per rank out of 64; 8 KV/O groups
    paired across intra-switch siblings {2g, 2g + 1}).
  - EP = 8 (MoE-TP = 2): each intra-switch pair {2g, 2g + 1} co-owns 48 routed experts out of
    384, slicing the 1,152-wide expert intermediate dimension into 576 channels per rank.
  - Shared experts (2,304 intermediate width): zero-padded cleanly to 2,560 (160 per rank,
    an exact multiple of 32 for block-32 E8M0 scale tensors) so TP = 16 shards both gate/up
    and down projections without extra communication.
  - 104.8 GB MXFP4 Engram embedding tables (layers 1, 14, 27): column-sharded 16-way (320 dims
    out of 5,120 per rank = ~6.55 GB/GPU) so 100% of Engram lookups stay in GPU LPDDR5X with
    zero PCIe/host page-table stalls.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from typing import List, Tuple

TOTAL_RANKS = 16
NUM_HEADS = 64
NUM_O_GROUPS = 8
ROUTED_EXPERTS = 384
ROUTED_INTERMEDIATE = 1152
SHARED_INTERMEDIATE_RAW = 2304
SHARED_INTERMEDIATE_PADDED = 2560
ENGRAM_HIDDEN = 5120
ENGRAM_LAYERS = (1, 14, 27)
BACKBONE_LAYERS = 40
DSPARK_LAYERS = 3


@dataclass(frozen=True)
class RankPlacement:
    tp_rank: int
    switch_island: int
    island_slot: int
    sibling_tp_rank: int
    cross_island_peer_rank: int | None
    local_q_heads: Tuple[int, int]
    o_group_id: int
    o_group_half: int
    ep_rank: int
    expert_id_range: Tuple[int, int]
    expert_intermediate_slice: Tuple[int, int]
    shared_intermediate_slice: Tuple[int, int]
    engram_col_slice: Tuple[int, int]


def collective_geometry(lanes: int = 8) -> Tuple[List[int], List[int]]:
    """Return `(island_a_ranks, island_b_ranks)` ordered by slot `0..7`.

    Every adjacent slot pair `(2k, 2k + 1)` on the same switch is an exact `{2g, 2g + 1}`
    TP / EP8 sibling pair, and every `pos in 0..lanes-1` bridges directly to the opposite
    switch at the same `pos`. Slot 7 is the 8th direct link omitted in `--lanes 7` ablations.
    """
    if lanes not in (7, 8):
        raise ValueError(f"lanes must be 7 or 8, got {lanes}")
    # Slots (0,1), (2,3), (4,5), (6,7) keep {2g, 2g+1} co-located on the same 8-port switch
    island_a = [14, 15, 12, 13, 10, 11, 1, 0]
    island_b = [4, 5, 6, 7, 8, 9, 2, 3]
    return island_a, island_b


def plan_rank(tp_rank: int, *, ep: int = 8, lanes: int = 8) -> RankPlacement:
    if not (0 <= tp_rank < TOTAL_RANKS):
        raise ValueError(f"tp_rank must be in 0..15, got {tp_rank}")
    if ep not in (8, 16):
        raise ValueError(f"ep must be 8 or 16, got {ep}")
    island_a, island_b = collective_geometry(lanes)
    if tp_rank in island_a:
        island = 0
        slot = island_a.index(tp_rank)
        peer = island_b[slot] if slot < lanes else None
    else:
        island = 1
        slot = island_b.index(tp_rank)
        peer = island_a[slot] if slot < lanes else None

    heads_per_rank = NUM_HEADS // TOTAL_RANKS
    q_range = (tp_rank * heads_per_rank, (tp_rank + 1) * heads_per_rank)
    o_group = tp_rank // 2
    o_half = tp_rank & 1

    if ep == 8:
        ep_rank = tp_rank // 2
        experts_per_ep = ROUTED_EXPERTS // 8
        exp_range = (ep_rank * experts_per_ep, (ep_rank + 1) * experts_per_ep)
        half_w = ROUTED_INTERMEDIATE // 2
        exp_inter = (o_half * half_w, (o_half + 1) * half_w)
    else:
        ep_rank = tp_rank
        experts_per_ep = ROUTED_EXPERTS // 16
        exp_range = (ep_rank * experts_per_ep, (ep_rank + 1) * experts_per_ep)
        exp_inter = (0, ROUTED_INTERMEDIATE)

    sh_w = SHARED_INTERMEDIATE_PADDED // TOTAL_RANKS
    assert sh_w % 32 == 0, "Shared-expert shard must align to 32-element E8M0 scale blocks"
    sh_slice = (tp_rank * sh_w, (tp_rank + 1) * sh_w)

    eng_w = ENGRAM_HIDDEN // TOTAL_RANKS
    eng_slice = (tp_rank * eng_w, (tp_rank + 1) * eng_w)

    return RankPlacement(
        tp_rank=tp_rank,
        switch_island=island,
        island_slot=slot,
        sibling_tp_rank=tp_rank ^ 1,
        cross_island_peer_rank=peer,
        local_q_heads=q_range,
        o_group_id=o_group,
        o_group_half=o_half,
        ep_rank=ep_rank,
        expert_id_range=exp_range,
        expert_intermediate_slice=exp_inter,
        shared_intermediate_slice=sh_slice,
        engram_col_slice=eng_slice,
    )


def audit_plan(ep: int = 8, lanes: int = 8) -> List[RankPlacement]:
    placements = [plan_rank(r, ep=ep, lanes=lanes) for r in range(TOTAL_RANKS)]
    by_rank = {p.tp_rank: p for p in placements}

    # 1. Disjoint full coverage of 64 query heads and 5,120 Engram columns
    q_cov = [h for p in placements for h in range(*p.local_q_heads)]
    assert q_cov == list(range(NUM_HEADS))
    eng_cov = [c for p in placements for c in range(*p.engram_col_slice)]
    assert eng_cov == list(range(ENGRAM_HIDDEN))

    # 2. Intra-switch co-location of every {2g, 2g + 1} wo_a / EP8 pair on adjacent slots
    for g in range(NUM_O_GROUPS):
        r0, r1 = by_rank[2 * g], by_rank[2 * g + 1]
        assert r0.switch_island == r1.switch_island
        assert (r0.island_slot ^ 1) == r1.island_slot

    # 3. Routed expert x channel coverage equals 384 * 1152 exactly
    routed_cells = set()
    for p in placements:
        for e in range(*p.expert_id_range):
            for ch in range(*p.expert_intermediate_slice):
                cell = (e, ch)
                assert cell not in routed_cells, f"duplicate expert cell {cell}"
                routed_cells.add(cell)
    assert len(routed_cells) == ROUTED_EXPERTS * ROUTED_INTERMEDIATE

    # 4. Direct cross-island bridge symmetry
    active_bridges = [p for p in placements if p.cross_island_peer_rank is not None]
    assert len(active_bridges) == 2 * lanes
    for p in active_bridges:
        peer = by_rank[p.cross_island_peer_rank]
        assert peer.cross_island_peer_rank == p.tp_rank
        assert peer.switch_island == (1 - p.switch_island)
        assert peer.island_slot == p.island_slot

    return placements


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ep", type=int, choices=(8, 16), default=8)
    ap.add_argument("--lanes", type=int, choices=(7, 8), default=8)
    args = ap.parse_args()
    plan = audit_plan(ep=args.ep, lanes=args.lanes)
    print(json.dumps([asdict(p) for p in plan], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

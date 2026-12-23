#!/usr/bin/env python3
"""Host-independent 16-GPU sharding, OwnerCache, & collective geometry planner for Kimi K3.1 Pro MXFP4 (1M).

Models the exact rank assignment across two 8-port 200 GbE switches bridged by 7 or 8 direct
200 GbE cross-island links on 16x NVIDIA GB10 (sm_121a, 128 GB unified LPDDR5X):
  - TP = 16 across all 16 GPUs (6 local query heads per rank out of 96; 6 local KDA linear
    attention heads per rank out of 96 across 69 KDA layers).
  - Intra-switch 8-GPU `OwnerCache + JoinedHeads (H = 48)` across 24 MLA layers:
    Each island slot `pos in 0..7` stores 3 owned 656-byte FP8 MLA latent layers (`layer_idx % 8 == pos`)
    plus all 24 replicated 132-byte FP8 DSA Index-K layers (`5,200 B/token` vs `18,912 B/token`,
    saving 13.47 GiB/GPU to fit 1,049,600 physical KV tokens alongside target + DSpark CUDA graphs).
  - EP = 8 (MoE-TP = 2) across 92 routed MoE layers (896 experts, intermediate = 3,072, latent = 3,584):
    Each intra-switch sibling pair `{2g, 2g + 1}` co-owns 112 routed experts and splits the 3,072
    expert intermediate dimension into 1,536 channels per GPU (`flashinfer_mxfp4` CUTLASS Situ).
  - 16-way TP-sharded dense projections (`-9.97 GiB` persistent GPU RAM & `-9.97 GB` HBM read/step):
    `KimiK3MoE.gate` (56/896), `routed_expert_down_proj` (224/3584), `routed_expert_up_proj` (448/7168),
    `MLA fused_qkv_a_proj_with_mqa` (132/2112 padded to 136 for 16B RDMA alignment), and `DSpark.fc` (448/7168).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from typing import List, Tuple

TOTAL_RANKS = 16
ISLAND_SIZE = 8
NUM_ATTN_HEADS = 96
NUM_MLA_LAYERS = 24
NUM_KDA_LAYERS = 69
NUM_MOE_LAYERS = 92
ROUTED_EXPERTS = 896
ROUTED_INTERMEDIATE = 3072
LATENT_HIDDEN = 3584
MODEL_HIDDEN = 7168
MLA_QKV_A_OUT = 2112
MLA_KV_BYTES = 656
DSA_INDEX_K_BYTES = 132


@dataclass(frozen=True)
class RankPlacement:
    tp_rank: int
    switch_island: int
    island_slot: int
    sibling_tp_rank: int
    cross_island_peer_rank: int | None
    local_attn_heads: Tuple[int, int]
    owned_mla_cache_slots: Tuple[int, ...]
    kv_bytes_per_token: int
    ep_rank: int
    moe_tp_rank: int
    expert_id_range: Tuple[int, int]
    expert_intermediate_slice: Tuple[int, int]
    gate_row_slice: Tuple[int, int]
    latent_down_row_slice: Tuple[int, int]
    latent_up_row_slice: Tuple[int, int]
    mla_qkv_a_row_slice: Tuple[int, int]


def collective_geometry(lanes: int = 8) -> Tuple[List[int], List[int]]:
    """Return `(island_a_ranks, island_b_ranks)` ordered by switch slot `0..7`.

    Adjacent slots `(2k, 2k + 1)` on the same switch form an exact `{2g, 2g + 1}` TP / EP8
    sibling pair, and every `slot in 0..lanes-1` bridges 1-to-1 across islands at the same slot.
    Slot 0 (`0 <-> 3` in 7-lane vs slot 7 `0 <-> 3` in 8-lane) keeps Rank 0 on a direct bridge;
    in `--lanes 7` ablations slot 7 is left unbridged.
    """
    if lanes not in (7, 8):
        raise ValueError(f"lanes must be 7 or 8, got {lanes}")
    island_a = [14, 15, 12, 13, 10, 11, 1, 0]
    island_b = [4, 5, 6, 7, 8, 9, 2, 3]
    if lanes == 7:
        # Keep Rank 0 on an active bridge slot (0..6) when slot 7 has no cross-island link
        island_a = [0, 1, 14, 15, 12, 13, 10, 11]
        island_b = [2, 3, 4, 5, 6, 7, 8, 9]
    return island_a, island_b


def plan_rank(tp_rank: int, *, ep: int = 8, lanes: int = 8, owner_kv: bool = True) -> RankPlacement:
    if not (0 <= tp_rank < TOTAL_RANKS):
        raise ValueError(f"tp_rank must be in 0..15, got {tp_rank}")
    if ep not in (2, 8, 16):
        raise ValueError(f"ep must be 2, 8, or 16, got {ep}")

    island_a, island_b = collective_geometry(lanes)
    if tp_rank in island_a:
        island = 0
        slot = island_a.index(tp_rank)
        peer = island_b[slot] if slot < lanes else None
    else:
        island = 1
        slot = island_b.index(tp_rank)
        peer = island_a[slot] if slot < lanes else None

    heads_per_rank = NUM_ATTN_HEADS // TOTAL_RANKS
    head_slice = (tp_rank * heads_per_rank, (tp_rank + 1) * heads_per_rank)

    if owner_kv:
        owned_mla = tuple(idx for idx in range(NUM_MLA_LAYERS) if (idx % ISLAND_SIZE) == slot)
        kv_bytes = len(owned_mla) * MLA_KV_BYTES + NUM_MLA_LAYERS * DSA_INDEX_K_BYTES + 64
    else:
        owned_mla = tuple(range(NUM_MLA_LAYERS))
        kv_bytes = NUM_MLA_LAYERS * (MLA_KV_BYTES + DSA_INDEX_K_BYTES)

    moe_tp_size = TOTAL_RANKS // ep
    ep_rank = tp_rank // moe_tp_size
    moe_tp_rank = tp_rank % moe_tp_size
    experts_per_ep = ROUTED_EXPERTS // ep
    exp_range = (ep_rank * experts_per_ep, (ep_rank + 1) * experts_per_ep)
    inter_w = ROUTED_INTERMEDIATE // moe_tp_size
    assert inter_w % 128 == 0, "MXFP4 CUTLASS intermediate shard must align to 128"
    exp_inter = (moe_tp_rank * inter_w, (moe_tp_rank + 1) * inter_w)

    gate_w = ROUTED_EXPERTS // TOTAL_RANKS
    down_w = LATENT_HIDDEN // TOTAL_RANKS
    up_w = MODEL_HIDDEN // TOTAL_RANKS
    qkv_w = MLA_QKV_A_OUT // TOTAL_RANKS

    return RankPlacement(
        tp_rank=tp_rank,
        switch_island=island,
        island_slot=slot,
        sibling_tp_rank=tp_rank ^ 1,
        cross_island_peer_rank=peer,
        local_attn_heads=head_slice,
        owned_mla_cache_slots=owned_mla,
        kv_bytes_per_token=kv_bytes,
        ep_rank=ep_rank,
        moe_tp_rank=moe_tp_rank,
        expert_id_range=exp_range,
        expert_intermediate_slice=exp_inter,
        gate_row_slice=(tp_rank * gate_w, (tp_rank + 1) * gate_w),
        latent_down_row_slice=(tp_rank * down_w, (tp_rank + 1) * down_w),
        latent_up_row_slice=(tp_rank * up_w, (tp_rank + 1) * up_w),
        mla_qkv_a_row_slice=(tp_rank * qkv_w, (tp_rank + 1) * qkv_w),
    )


def audit_plan(ep: int = 8, lanes: int = 8, owner_kv: bool = True) -> List[RankPlacement]:
    placements = [plan_rank(r, ep=ep, lanes=lanes, owner_kv=owner_kv) for r in range(TOTAL_RANKS)]
    by_rank = {p.tp_rank: p for p in placements}

    # 1. Disjoint full coverage of 96 attention heads and all 16-way sharded projections
    assert [h for p in placements for h in range(*p.local_attn_heads)] == list(range(NUM_ATTN_HEADS))
    assert [r for p in placements for r in range(*p.gate_row_slice)] == list(range(ROUTED_EXPERTS))
    assert [r for p in placements for r in range(*p.latent_down_row_slice)] == list(range(LATENT_HIDDEN))
    assert [r for p in placements for r in range(*p.latent_up_row_slice)] == list(range(MODEL_HIDDEN))
    assert [r for p in placements for r in range(*p.mla_qkv_a_row_slice)] == list(range(MLA_QKV_A_OUT))

    # 2. Intra-switch co-location of every {2g, 2g + 1} sibling pair on adjacent slots
    for g in range(TOTAL_RANKS // 2):
        r0, r1 = by_rank[2 * g], by_rank[2 * g + 1]
        assert r0.switch_island == r1.switch_island
        assert (r0.island_slot ^ 1) == r1.island_slot

    # 3. Routed expert x channel coverage equals 896 * 3072 with zero overlap
    routed_cells = set()
    for p in placements:
        for e in range(*p.expert_id_range):
            for ch in range(*p.expert_intermediate_slice):
                cell = (e, ch)
                assert cell not in routed_cells, f"duplicate expert cell {cell}"
                routed_cells.add(cell)
    assert len(routed_cells) == ROUTED_EXPERTS * ROUTED_INTERMEDIATE

    # 4. Each 8-GPU switch island owns a complete disjoint partition of all 24 MLA KV layers (48 joined heads)
    if owner_kv:
        for isl in (0, 1):
            island_ranks = [p for p in placements if p.switch_island == isl]
            assert len(island_ranks) == ISLAND_SIZE
            owned = sorted(idx for p in island_ranks for idx in p.owned_mla_cache_slots)
            assert owned == list(range(NUM_MLA_LAYERS))
            joined_heads = sum(p.local_attn_heads[1] - p.local_attn_heads[0] for p in island_ranks)
            assert joined_heads == 48

    # 5. Direct cross-island bridge symmetry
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
    ap.add_argument("--ep", type=int, choices=(2, 8, 16), default=8)
    ap.add_argument("--lanes", type=int, choices=(7, 8), default=8)
    ap.add_argument("--replicated-kv", action="store_true")
    args = ap.parse_args()
    plan = audit_plan(ep=args.ep, lanes=args.lanes, owner_kv=not args.replicated_kv)
    print(json.dumps([asdict(p) for p in plan], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

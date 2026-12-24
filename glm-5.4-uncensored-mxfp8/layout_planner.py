#!/usr/bin/env python3
"""Host-independent 16-GPU sharding, Hybrid LoopLM OwnerCache, & collective geometry planner
for GLM-5.4-Uncensored MXFP8 (1M context, LoopLM 78 physical -> 106 effective layers + NextN MTP).

Models the rank assignment across two 8-port 200 GbE switches bridged by 7 or 8 direct
200 GbE cross-island links on 16x NVIDIA GB10 (sm_121a, 128 GB unified LPDDR5X):
  - TP = 16 across all 16 GPUs (`4` local query heads per rank out of `64`; `32` joined heads
    per 8-GPU switch island during OwnerCache attention).
  - LoopLM 2-cycle backbone (`78` physical layers + `1` NextN MTP layer `78`):
    Prelude `0..25` (`26` full Sparse-MLA), Cycle-0 `26..53` (`28` full Sparse-MLA),
    Cycle-1 `54..81` (`28` dual-bank `loop_swa_window=128` Sparse-MLA reusing Cycle-0 Top-K
    and parameters), Coda `82..105` (`24` full Sparse-MLA) => `106` effective layers (`78` full + `28` SWA),
    with `21` full backbone DSA indexers (`topk=2,048`) + `1` NextN DSA indexer.
  - Intra-switch 8-GPU `Hybrid LoopLM OwnerCache + JoinedHeads (H = 32)`:
    Each island slot `pos in 0..7` owns physical layers `phys_id % 8 == pos`, guaranteeing
    every Cycle-1 dual-bank SWA slot (`54..81`) is co-owned by the exact same GPU as its paired
    Cycle-0 full slot (`26..53`) (`F <= 10` full banks + `W <= 4` SWA banks + `21` replicated
    132-byte DSA Index-K banks => `<= 9,464 B/full-token` vs `53,940 B/token`, fitting `1,049,600`
    KV tokens in `8.68 GiB`/GPU with `>50 GiB`/GPU unified memory headroom).
  - EP = 8 (MoE-TP = 2) across `75` physical (`103` effective) + `1` NextN routed MXFP8 MoE layers
    (`256` experts, `top_k = 8`, `moe_intermediate_size = 2,048`):
    Each intra-switch sibling pair `{2g, 2g + 1}` co-owns `32` routed experts and splits the
    `2,048` intermediate dimension into `1,024` channels per GPU (`D // 8 = 128 >= E_local = 32`,
    enabling SM121 DeepGEMM masked grouped GEMM in decode and NextN verification).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from typing import List, Tuple

TOTAL_RANKS = 16
ISLAND_SIZE = 8
NUM_ATTN_HEADS = 64
PHYSICAL_LAYERS = 78
PRELUDE_LAYERS = 26
LOOP_LAYERS = 28
LOOP_CYCLES = 2
CODA_LAYERS = 24
EFFECTIVE_LAYERS = PRELUDE_LAYERS + LOOP_LAYERS * LOOP_CYCLES + CODA_LAYERS  # 106
FULL_ATTN_LAYERS = PRELUDE_LAYERS + LOOP_LAYERS + CODA_LAYERS  # 78
SWA_ATTN_LAYERS = LOOP_LAYERS * (LOOP_CYCLES - 1)  # 28
BACKBONE_INDEXER_LAYERS = 21
NEXTN_MTP_LAYERS = 1
ROUTED_EXPERTS = 256
ROUTED_INTERMEDIATE = 2048
SHARED_INTERMEDIATE = 2048
DENSE_INTERMEDIATE = 18432
MODEL_HIDDEN = 6144
VOCAB_SIZE = 154880
MLA_KV_BYTES = 656
DSA_INDEX_K_BYTES = 132
SWA_FULL_RATIO = 0.1


def effective_to_physical_layer(effective_slot: int) -> int:
    """Map effective LoopLM slot `0..105` to physical layer `0..77`."""
    if not (0 <= effective_slot < EFFECTIVE_LAYERS):
        raise ValueError(f"effective_slot must be in 0..{EFFECTIVE_LAYERS - 1}, got {effective_slot}")
    if effective_slot < PRELUDE_LAYERS + LOOP_LAYERS:
        return effective_slot
    if effective_slot < PRELUDE_LAYERS + LOOP_LAYERS * LOOP_CYCLES:
        return PRELUDE_LAYERS + ((effective_slot - PRELUDE_LAYERS) % LOOP_LAYERS)
    return effective_slot - LOOP_LAYERS * (LOOP_CYCLES - 1)


def is_dual_bank_swa_slot(effective_slot: int) -> bool:
    return (PRELUDE_LAYERS + LOOP_LAYERS) <= effective_slot < (PRELUDE_LAYERS + LOOP_LAYERS * LOOP_CYCLES)


@dataclass(frozen=True)
class RankPlacement:
    tp_rank: int
    switch_island: int
    island_slot: int
    sibling_tp_rank: int
    cross_island_peer_rank: int | None
    local_attn_heads: Tuple[int, int]
    owned_full_effective_slots: Tuple[int, ...]
    owned_swa_effective_slots: Tuple[int, ...]
    full_cell_bytes: int
    swa_cell_bytes: int
    effective_bytes_per_full_token: float
    ep_rank: int
    moe_tp_rank: int
    expert_id_range: Tuple[int, int]
    expert_intermediate_slice: Tuple[int, int]
    shared_expert_intermediate_slice: Tuple[int, int]
    dense_mlp_intermediate_slice: Tuple[int, int]
    vocab_slice: Tuple[int, int]


def collective_geometry(lanes: int = 8) -> Tuple[List[int], List[int]]:
    """Return `(island_a_ranks, island_b_ranks)` ordered by switch slot `0..7`.

    Adjacent slots `(2k, 2k + 1)` on the same switch form an exact `{2g, 2g + 1}` TP / EP8
    sibling pair, and every `slot in 0..lanes-1` bridges 1-to-1 across islands at the same slot.
    In `--lanes 7` ablations slot 7 is left unbridged while keeping Rank 0 on slot 0.
    """
    if lanes not in (7, 8):
        raise ValueError(f"lanes must be 7 or 8, got {lanes}")
    island_a = [14, 15, 12, 13, 10, 11, 1, 0]
    island_b = [4, 5, 6, 7, 8, 9, 2, 3]
    if lanes == 7:
        island_a = [0, 1, 14, 15, 12, 13, 10, 11]
        island_b = [2, 3, 4, 5, 6, 7, 8, 9]
    return island_a, island_b


def plan_rank(
    tp_rank: int,
    *,
    ep: int = 8,
    lanes: int = 8,
    owner_kv: bool = True,
    include_nextn_draft: bool = True,
) -> RankPlacement:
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

    full_slots = [s for s in range(EFFECTIVE_LAYERS) if not is_dual_bank_swa_slot(s)]
    swa_slots = [s for s in range(EFFECTIVE_LAYERS) if is_dual_bank_swa_slot(s)]

    draft_full_bytes = (MLA_KV_BYTES + DSA_INDEX_K_BYTES) if include_nextn_draft else 0
    if owner_kv:
        owned_full = tuple(s for s in full_slots if (effective_to_physical_layer(s) % ISLAND_SIZE) == slot)
        owned_swa = tuple(s for s in swa_slots if (effective_to_physical_layer(s) % ISLAND_SIZE) == slot)
        full_bytes = len(owned_full) * MLA_KV_BYTES + BACKBONE_INDEXER_LAYERS * DSA_INDEX_K_BYTES + draft_full_bytes
        swa_bytes = len(owned_swa) * MLA_KV_BYTES
    else:
        owned_full = tuple(full_slots)
        owned_swa = tuple(swa_slots)
        full_bytes = FULL_ATTN_LAYERS * MLA_KV_BYTES + BACKBONE_INDEXER_LAYERS * DSA_INDEX_K_BYTES + draft_full_bytes
        swa_bytes = SWA_ATTN_LAYERS * MLA_KV_BYTES

    eff_bytes = round(full_bytes + SWA_FULL_RATIO * swa_bytes, 2)

    moe_tp_size = TOTAL_RANKS // ep
    ep_rank = tp_rank // moe_tp_size
    moe_tp_rank = tp_rank % moe_tp_size
    experts_per_ep = ROUTED_EXPERTS // ep
    exp_range = (ep_rank * experts_per_ep, (ep_rank + 1) * experts_per_ep)
    inter_w = ROUTED_INTERMEDIATE // moe_tp_size
    assert inter_w % 128 == 0, "MXFP8 intermediate shard must align to 128"
    exp_inter = (moe_tp_rank * inter_w, (moe_tp_rank + 1) * inter_w)

    shared_w = SHARED_INTERMEDIATE // TOTAL_RANKS
    dense_w = DENSE_INTERMEDIATE // TOTAL_RANKS
    vocab_w = VOCAB_SIZE // TOTAL_RANKS

    return RankPlacement(
        tp_rank=tp_rank,
        switch_island=island,
        island_slot=slot,
        sibling_tp_rank=tp_rank ^ 1,
        cross_island_peer_rank=peer,
        local_attn_heads=head_slice,
        owned_full_effective_slots=owned_full,
        owned_swa_effective_slots=owned_swa,
        full_cell_bytes=full_bytes,
        swa_cell_bytes=swa_bytes,
        effective_bytes_per_full_token=eff_bytes,
        ep_rank=ep_rank,
        moe_tp_rank=moe_tp_rank,
        expert_id_range=exp_range,
        expert_intermediate_slice=exp_inter,
        shared_expert_intermediate_slice=(tp_rank * shared_w, (tp_rank + 1) * shared_w),
        dense_mlp_intermediate_slice=(tp_rank * dense_w, (tp_rank + 1) * dense_w),
        vocab_slice=(tp_rank * vocab_w, (tp_rank + 1) * vocab_w),
    )


def audit_plan(ep: int = 8, lanes: int = 8, owner_kv: bool = True) -> List[RankPlacement]:
    placements = [plan_rank(r, ep=ep, lanes=lanes, owner_kv=owner_kv) for r in range(TOTAL_RANKS)]
    by_rank = {p.tp_rank: p for p in placements}

    # 1. Disjoint full coverage of 64 attention heads, shared experts, dense MLPs, and vocabulary
    assert [h for p in placements for h in range(*p.local_attn_heads)] == list(range(NUM_ATTN_HEADS))
    assert [c for p in placements for c in range(*p.shared_expert_intermediate_slice)] == list(range(SHARED_INTERMEDIATE))
    assert [c for p in placements for c in range(*p.dense_mlp_intermediate_slice)] == list(range(DENSE_INTERMEDIATE))
    assert [v for p in placements for v in range(*p.vocab_slice)] == list(range(VOCAB_SIZE))

    # 2. Intra-switch co-location of every {2g, 2g + 1} sibling pair on adjacent slots
    for g in range(TOTAL_RANKS // 2):
        r0, r1 = by_rank[2 * g], by_rank[2 * g + 1]
        assert r0.switch_island == r1.switch_island
        assert (r0.island_slot ^ 1) == r1.island_slot

    # 3. Routed expert x channel coverage equals 256 * 2048 with zero overlap
    routed_cells = set()
    for p in placements:
        for e in range(*p.expert_id_range):
            for ch in range(*p.expert_intermediate_slice):
                cell = (e, ch)
                assert cell not in routed_cells, f"duplicate expert cell {cell}"
                routed_cells.add(cell)
    assert len(routed_cells) == ROUTED_EXPERTS * ROUTED_INTERMEDIATE

    # 4. Each 8-GPU switch island owns a complete disjoint partition of all 78 full + 28 SWA slots,
    #    and every Cycle-1 dual-bank SWA slot (54..81) is co-owned with its paired Cycle-0 full slot (26..53).
    if owner_kv:
        exp_full = [s for s in range(EFFECTIVE_LAYERS) if not is_dual_bank_swa_slot(s)]
        exp_swa = [s for s in range(EFFECTIVE_LAYERS) if is_dual_bank_swa_slot(s)]
        for isl in (0, 1):
            island_ranks = [p for p in placements if p.switch_island == isl]
            assert len(island_ranks) == ISLAND_SIZE
            assert sorted(s for p in island_ranks for s in p.owned_full_effective_slots) == exp_full
            assert sorted(s for p in island_ranks for s in p.owned_swa_effective_slots) == exp_swa
            joined_heads = sum(p.local_attn_heads[1] - p.local_attn_heads[0] for p in island_ranks)
            assert joined_heads == 32
        for p in placements:
            for swa_slot in p.owned_swa_effective_slots:
                paired_cycle0 = swa_slot - LOOP_LAYERS
                assert paired_cycle0 in p.owned_full_effective_slots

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

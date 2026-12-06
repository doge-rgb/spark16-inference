#!/usr/bin/env python3
"""Network-topology & minimax pipeline-stage planner for Kimi-K3.1-Pro-DERISKED-v2 (1T MoE, 1M context).

Reads optional cluster inventory from NODES_CONF (see ../docs/nodes.example.conf),
defaulting to generic aliases node01..node15 across Switch A (8 nodes) + Switch B (7 nodes)
bridged by 3 x 200GbE dual-rail direct DAC links:
  - link-2-14 : node02 (port 1) <-> node14 (port 1)  [10.20.33.0/24, 10.20.34.0/24] (forward hop)
  - link-1-13 : node13 (port 1) <-> node01 (port 1)  [10.20.31.0/24, 10.20.32.0/24] (return hop)
  - link-3-15 : node03 (port 0) <-> node15 (port 0)  [10.20.35.0/24, 10.20.36.0/24] (hot spare failover)

Synthesizes:
  1. Dual-island Hamiltonian PP=15 ring (or automatic PP=14 / link-3-15 failover).
  2. Exact byte-accurate layer partition (7,7,6,6,6,6,6,6,7,6,6,6,7,6,5) across 93 layers
     so max per-GPU weight footprint stays <= 110.007 GiB while leaving >20 GiB headroom on
     the last stage (node13) for DSparkDraftModel (5.14 GiB) + 1M FP8 draft KV (10.00 GiB).
  3. Non-overlapping /24 RoCEv2 subnet & HCA map for pp_edge_roce.py isolated-DSO P2P channels.
  4. Stage-scoped model.safetensors.index.json metadata so each rank only stages its own 6-7 shards.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
from typing import Dict, List, Optional, Set, Tuple

MODEL_REPO = "Blackfrost-Research/Kimi-K3.1-Pro-DERISKED-v2"
MODEL_REV = "85018f0b8b8724ae033e283a58e4562b7b6e2584"
MODEL_DIR_NAME = "Kimi-K3.1-Pro-DERISKED-v2"
DRAFT_REPO = "Inferact/Kimi-K3.1-Pro-DSpark"
DRAFT_REV = "50f5a10c9385fb9a225c534dda8f7a1f5ae87110"
NUM_LAYERS = 93

DSA_ZERO_INDEXED_LAYERS = {
    3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47,
    51, 55, 59, 63, 67, 71, 75, 79, 83, 87, 91, 92,
}

DEFAULT_INVENTORY: List[Tuple[int, str, str, int, str]] = [
    (1, "node01", "A", 0, "Q4-1"),
    (2, "node02", "A", 0, "Q4-2"),
    (3, "node03", "A", 1, "Q3-1"),
    (4, "node04", "A", 1, "Q3-2"),
    (5, "node05", "A", 1, "Q2-1"),
    (6, "node06", "A", 0, "Q2-2"),
    (7, "node07", "A", 1, "Q1-1"),
    (8, "node08", "A", 0, "Q1-2"),
    (9, "node09", "B", 1, "Q4-2"),
    (10, "node10", "B", 0, "Q4-1"),
    (11, "node11", "B", 0, "Q3-1"),
    (12, "node12", "B", 1, "Q3-2"),
    (13, "node13", "B", 0, "Q2-1"),
    (14, "node14", "B", 0, "Q2-2"),
    (15, "node15", "B", 1, "Q1-1"),
]

# (bridge_id, node_id_a, port_a, node_id_b, port_b, sub_rail0, sub_rail1)
BRIDGES = [
    ("link-1-13", 1, 1, 13, 1, "10.20.31", "10.20.32"),
    ("link-2-14", 2, 1, 14, 1, "10.20.33", "10.20.34"),
    ("link-3-15", 3, 0, 15, 0, "10.20.35", "10.20.36"),
]

# Default 15-node dual-island Hamiltonian ring order:
#   Island A (8 stages): node01 -> node06 -> node08 -> node07 -> node05 -> node03 -> node04 -> node02
#   Forward bridge     : node02 -> node14 (link-2-14)
#   Island B (7 stages): node14 -> node12 -> node10 -> node09 -> node11 -> node15 -> node13
#   Return bridge      : node13 -> node01 (link-1-13)
#   Hot spare bridge   : node03 <-> node15 (link-3-15)
DEFAULT_RING_15 = [1, 6, 8, 7, 5, 3, 4, 2, 14, 12, 10, 9, 11, 15, 13]
PARTITION_15 = [7, 7, 6, 6, 6, 6, 6, 6, 7, 6, 6, 6, 7, 6, 5]


def exact_shard_size_bytes(shard_1idx: int) -> int:
    if shard_1idx == 1:
        return 2341216234
    if 2 <= shard_1idx <= 93:
        lid = shard_1idx - 1
        if lid in (3, 7):
            return 16582378603
        if lid == 11:
            return 16582384006
        if lid in DSA_ZERO_INDEXED_LAYERS:
            return 16582385056
        if lid in (1, 2, 4, 5, 6, 8, 9):
            return 16990910121
        if lid == 10:
            return 16990915525
        return 16990916912
    if shard_1idx == 94:
        return 4697664072
    if shard_1idx == 95:
        return 92289328
    if shard_1idx == 96:
        return 802448352
    raise ValueError(f"Invalid shard index: {shard_1idx}")


def port_ifaces(port: int) -> Tuple[str, str, str, str]:
    return (
        f"enp1s0f{port}np{port}",
        f"enP2p1s0f{port}np{port}",
        f"rocep1s0f{port}",
        f"roceP2p1s0f{port}",
    )


def load_inventory(conf_path: str = "") -> Dict[int, dict]:
    inv: Dict[int, dict] = {}
    if conf_path and os.path.isfile(conf_path):
        with open(conf_path) as f:
            for raw in f:
                line = raw.split("#", 1)[0].strip()
                if not line:
                    continue
                parts = line.split()
                nid = int(parts[0])
                inv[nid] = {
                    "num": nid,
                    "host": parts[1],
                    "island": parts[2],
                    "sw_port": int(parts[3]),
                    "crs_qsfp": parts[4] if len(parts) > 4 else "",
                }
    if not inv:
        for nid, host, isl, swp, qsfp in DEFAULT_INVENTORY:
            inv[nid] = {"num": nid, "host": host, "island": isl, "sw_port": swp, "crs_qsfp": qsfp}
    return inv


def stage_shards_for_rank(pp_rank: int, pp_size: int, counts: List[int]) -> Tuple[int, int, List[str]]:
    start_layer = sum(counts[:pp_rank])
    end_layer = start_layer + counts[pp_rank]
    shards = [f"model-{lid + 1:05d}-of-000096.safetensors" for lid in range(start_layer, end_layer)]
    if pp_rank in (0, pp_size - 1):
        shards.append("model-00094-of-000096.safetensors")
    return start_layer, end_layer, shards


def _resolve_hop(src_nid: int, dst_nid: int, inv: Dict[int, dict], down_links: Set[str]) -> dict:
    s_info, d_info = inv[src_nid], inv[dst_nid]
    if s_info["island"] == d_info["island"]:
        _, _, s_ha, s_hb = port_ifaces(s_info["sw_port"])
        _, _, d_ha, d_hb = port_ifaces(d_info["sw_port"])
        sub_a = "10.20.11" if s_info["island"] == "A" else "10.20.21"
        return {
            "kind": f"switch-{s_info['island']}",
            "src_hcas": f"{s_ha},{s_hb}",
            "dst_hcas": f"{d_ha},{d_hb}",
            "src_ip": f"{sub_a}.{10 + src_nid}",
            "dst_ip": f"{sub_a}.{10 + dst_nid}",
        }
    for bid, na, pa, nb, pb, sr0, _ in BRIDGES:
        if bid in down_links:
            continue
        if (src_nid, dst_nid) == (na, nb):
            _, _, s_ha, s_hb = port_ifaces(pa)
            _, _, d_ha, d_hb = port_ifaces(pb)
            return {
                "kind": bid,
                "src_hcas": f"{s_ha},{s_hb}",
                "dst_hcas": f"{d_ha},{d_hb}",
                "src_ip": f"{sr0}.{src_nid}",
                "dst_ip": f"{sr0}.{dst_nid}",
            }
        if (src_nid, dst_nid) == (nb, na):
            _, _, s_ha, s_hb = port_ifaces(pb)
            _, _, d_ha, d_hb = port_ifaces(pa)
            return {
                "kind": bid,
                "src_hcas": f"{s_ha},{s_hb}",
                "dst_hcas": f"{d_ha},{d_hb}",
                "src_ip": f"{sr0}.{src_nid}",
                "dst_ip": f"{sr0}.{dst_nid}",
            }
    raise RuntimeError(f"No direct 200GbE hop between node{src_nid:02d} and node{dst_nid:02d}")


def build_plan(conf_path: str = "", down_links_csv: str = "", nfs_low_disk_nids: Optional[Set[int]] = None) -> dict:
    inv = load_inventory(conf_path)
    down_links = {x.strip() for x in down_links_csv.split(",") if x.strip()}
    low_disk = nfs_low_disk_nids if nfs_low_disk_nids is not None else {1}

    # Select ring with automatic hot-spare failover onto link-3-15 if link-2-14 or link-1-13 is marked down
    if "link-2-14" in down_links and "link-3-15" not in down_links:
        ring = [1, 6, 8, 7, 5, 2, 4, 3, 15, 14, 12, 10, 9, 11, 13]
        fwd_id, ret_id, spare_id = "link-3-15", "link-1-13", "none"
    elif "link-1-13" in down_links and "link-3-15" not in down_links:
        ring = [3, 6, 8, 7, 5, 1, 4, 2, 14, 12, 10, 9, 11, 13, 15]
        fwd_id, ret_id, spare_id = "link-2-14", "link-3-15", "none"
    else:
        ring = list(DEFAULT_RING_15)
        fwd_id, ret_id, spare_id = "link-2-14", "link-1-13", "link-3-15"

    counts = list(PARTITION_15)
    pp_size = len(ring)
    s94_half = exact_shard_size_bytes(94) // 2

    dlinks_by_nid: Dict[int, List[dict]] = {nid: [] for nid in ring}
    for bid, na, pa, nb, pb, sr0, sr1 in BRIDGES:
        if bid in down_links:
            continue
        if na in dlinks_by_nid:
            ifa, ifb, ha, hb = port_ifaces(pa)
            dlinks_by_nid[na].append({
                "id": bid, "port": pa, "if_a": ifa, "if_b": ifb,
                "hca_a": ha, "hca_b": hb, "ip_a": f"{sr0}.{na}", "ip_b": f"{sr1}.{na}",
            })
        if nb in dlinks_by_nid:
            ifa, ifb, ha, hb = port_ifaces(pb)
            dlinks_by_nid[nb].append({
                "id": bid, "port": pb, "if_a": ifa, "if_b": ifb,
                "hca_a": ha, "hca_b": hb, "ip_a": f"{sr0}.{nb}", "ip_b": f"{sr1}.{nb}",
            })

    stages = []
    for r, nid in enumerate(ring):
        info = inv[nid]
        isl = info["island"]
        sw_ifa, sw_ifb, sw_ha, sw_hb = port_ifaces(info["sw_port"])
        sub_a, sub_b = ("10.20.11", "10.20.12") if isl == "A" else ("10.20.21", "10.20.22")
        sw_ip_a, sw_ip_b = f"{sub_a}.{10 + nid}", f"{sub_b}.{10 + nid}"

        hcas = [sw_ha, sw_hb]
        for dl in dlinks_by_nid[nid]:
            for h in (dl["hca_a"], dl["hca_b"]):
                if h not in hcas:
                    hcas.append(h)

        nxt_nid = ring[(r + 1) % pp_size]
        prv_nid = ring[(r - 1) % pp_size]
        nxt_hop = _resolve_hop(nid, nxt_nid, inv, down_links)
        prv_hop = _resolve_hop(prv_nid, nid, inv, down_links)

        s_layer, e_layer, shards = stage_shards_for_rank(r, pp_size, counts)
        layer_bytes = sum(exact_shard_size_bytes(lid + 1) for lid in range(s_layer, e_layer))
        if r in (0, pp_size - 1):
            layer_bytes += s94_half
        weight_gib = round(layer_bytes / (1024 ** 3), 3)

        stages.append({
            "rank": r,
            "pp_rank": r,
            "node_id": nid,
            "node": info["host"],
            "island": isl,
            "crs_qsfp": info["crs_qsfp"],
            "sw_port": info["sw_port"],
            "sw_if_a": sw_ifa,
            "sw_if_b": sw_ifb,
            "sw_hcas": f"{sw_ha},{sw_hb}",
            "sw_ip_a": sw_ip_a,
            "sw_ip_b": sw_ip_b,
            "nccl_hcas": ",".join(hcas),
            "direct_links": dlinks_by_nid[nid],
            "start_layer": s_layer,
            "end_layer": e_layer,
            "num_layers": counts[r],
            "weight_gib": weight_gib,
            "shards": shards,
            "storage_mode": "island-nfs-ro" if nid in low_disk else "local-nvme",
            "next_node": inv[nxt_nid]["host"],
            "next_hop": nxt_hop,
            "prev_node": inv[prv_nid]["host"],
            "prev_hop_hcas_local": prv_hop["dst_hcas"],
            "prev_hop_local_ip": prv_hop["dst_ip"],
        })

    return {
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "draft_repo": DRAFT_REPO,
        "draft_revision": DRAFT_REV,
        "topology_kind": f"dual-island-pp{pp_size}",
        "tp_size": 1,
        "pp_size": pp_size,
        "world_size": pp_size,
        "partition_csv": ",".join(str(c) for c in counts),
        "max_stage_weight_gib": max(s["weight_gib"] for s in stages),
        "forward_bridge": fwd_id,
        "return_bridge": ret_id,
        "spare_bridge": spare_id,
        "seed_island_a": inv[7]["host"],
        "seed_island_b": inv[14]["host"],
        "head_node": stages[0]["node"],
        "stages": stages,
    }


def write_stage_index(full_index_path: str, out_path: str, pp_rank: int, pp_size: int, start_layer: int, end_layer: int) -> None:
    with open(full_index_path) as f:
        full = json.load(f)
    wmap = full.get("weight_map", {})
    keep = {}
    for k, shard in wmap.items():
        if ".layers." in k:
            lid = int(k.split(".layers.", 1)[1].split(".", 1)[0])
            if start_layer <= lid < end_layer:
                keep[k] = shard
        elif pp_rank == 0 and any(p in k for p in ("embed_tokens",)):
            keep[k] = shard
        elif pp_rank == pp_size - 1 and any(p in k for p in ("lm_head", "model.norm", "output_attn_res")):
            keep[k] = shard
    out = {
        "metadata": {
            "pp_rank": pp_rank,
            "pp_size": pp_size,
            "start_layer": start_layer,
            "end_layer": end_layer,
        },
        "weight_map": keep,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, sort_keys=True)


def print_plan(plan: dict) -> None:
    print(f"Model        : {plan['model_repo']} @ {plan['model_revision']}")
    print(f"Draft        : {plan['draft_repo']} @ {plan['draft_revision']} (lossless DSpark, gamma=7)")
    print(f"Topology     : {plan['topology_kind']} (TP={plan['tp_size']}, PP={plan['pp_size']}, world={plan['world_size']})")
    print(f"Bridges      : fwd={plan['forward_bridge']} | ret={plan['return_bridge']} | spare={plan['spare_bridge']}")
    print(f"Partition    : {plan['partition_csv']} (max stage = {plan['max_stage_weight_gib']} GiB)")
    print("-" * 116)
    print(f"{'Rank':<5} {'Node':<8} {'Isl':<4} {'Layers':<11} {'Wt(GiB)':<9} {'Switch IPs (2x100G)':<29} {'Next Hop':<26} {'Storage'}")
    print("-" * 116)
    for s in plan["stages"]:
        lspan = f"L{s['start_layer']:02d}..L{s['end_layer'] - 1:02d}({s['num_layers']})"
        ips = f"{s['sw_ip_a']}, {s['sw_ip_b']}"
        nh = f"-> {s['next_node']} ({s['next_hop']['kind']})"
        print(f"r{s['rank']:<4} {s['node']:<8} {s['island']:<4} {lspan:<11} {s['weight_gib']:<9.2f} {ips:<29} {nh:<26} {s['storage_mode']}")


def emit_env(plan: dict) -> None:
    print(f"PLAN_TOPO={shlex.quote(plan['topology_kind'])}")
    print(f"PLAN_TP_SIZE={plan['tp_size']}")
    print(f"PLAN_PP_SIZE={plan['pp_size']}")
    print(f"PLAN_WORLD_SIZE={plan['world_size']}")
    print(f"PLAN_PARTITION={shlex.quote(plan['partition_csv'])}")
    print(f"PLAN_HEAD={shlex.quote(plan['head_node'])}")
    print(f"PLAN_SEED_A={shlex.quote(plan['seed_island_a'])}")
    print(f"PLAN_SEED_B={shlex.quote(plan['seed_island_b'])}")
    nodes_arr = " ".join(shlex.quote(s["node"]) for s in plan["stages"])
    print(f"PLAN_NODES=({nodes_arr})")
    for s in plan["stages"]:
        dlinks_enc = ";".join(
            f"{dl['id']}:{dl['port']}:{dl['if_a']}:{dl['ip_a']}:{dl['if_b']}:{dl['ip_b']}"
            for dl in s["direct_links"]
        )
        fields = [
            s["node"],
            s["island"],
            str(s["sw_port"]),
            s["sw_if_a"],
            s["sw_ip_a"],
            s["sw_if_b"],
            s["sw_ip_b"],
            s["nccl_hcas"],
            s["next_hop"]["src_hcas"],
            s["prev_hop_hcas_local"],
            s["storage_mode"],
            str(s["start_layer"]),
            str(s["end_layer"]),
            ",".join(s["shards"]),
            dlinks_enc,
            s["next_hop"]["dst_ip"],
            s["prev_hop_local_ip"],
            str(s["pp_rank"]),
            s["sw_hcas"],
        ]
        print(f"STAGE_{s['rank']}_SPEC={shlex.quote('|'.join(fields))}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Kimi-K3.1-Pro 15-node dual-island PP=15 topology planner")
    ap.add_argument("cmd", choices=["plan", "json", "emit-env", "write-stage-index"], nargs="?", default="plan")
    ap.add_argument("--nodes-conf", default=os.environ.get("NODES_CONF", ""))
    ap.add_argument("--down-links", default=os.environ.get("DOWN_LINKS", ""))
    ap.add_argument("--full-index", default="")
    ap.add_argument("--out-index", default="")
    ap.add_argument("--pp-rank", type=int, default=0)
    args = ap.parse_args()

    plan = build_plan(conf_path=args.nodes_conf, down_links_csv=args.down_links)
    if args.cmd == "write-stage-index":
        st = plan["stages"][args.pp_rank]
        write_stage_index(args.full_index, args.out_index, st["pp_rank"], plan["pp_size"], st["start_layer"], st["end_layer"])
    elif args.cmd == "json":
        print(json.dumps(plan, indent=2))
    elif args.cmd == "emit-env":
        emit_env(plan)
    else:
        print_plan(plan)


if __name__ == "__main__":
    main()

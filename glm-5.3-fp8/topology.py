#!/usr/bin/env python3
"""Deterministic network & parallelism planner for Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8 on NVIDIA GB10 (SM121).

Reads optional cluster inventory from NODES_CONF (see ../docs/nodes.example.conf),
defaulting to generic aliases node01..node15.
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Tuple

MODEL_REPO = "Blackfrost-Research/GLM-5.3-DERISKED-RED-FP8"
MODEL_REV = "1f452641878417d5fe261871c68a55e01883f545"
MODEL_DIR_NAME = "GLM-5.3-DERISKED-RED-FP8"
DRAFT_REPO = "incoai/GLM-5.3-DFlash2"
DRAFT_REV = "425aa615ce320caac34400208b30808c8f14f76c"
NUM_LAYERS = 78
TOTAL_WEIGHT_GIB = 703.723

# Documentation-only placement. Supply the actual site inventory separately.
DEFAULT_INVENTORY: List[Tuple[int, str, str, int, str]] = [
    (n, f"node{n:02}", "A" if n <= 8 else "B", 0, f"Q{1+(n-1)%8//2}-{1+(n-1)%2}")
    for n in range(1, 16)
]


def example_address(island: str, rail: int, nid: int) -> str:
    from ipaddress import IPv4Network
    docs = {"A0": "192.0.2.0/25", "A1": "192.0.2.128/25",
            "B0": "198.51.100.0/25", "B1": "198.51.100.128/25"}
    key = f"{island}{rail}"
    net = IPv4Network(os.getenv(f"GLM_{key}_CIDR", docs[key]))
    if not 0 < 10 + nid < net.num_addresses - 1:
        raise ValueError("insufficient rail subnet size")
    return str(net[10 + nid])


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


def port_ifaces(port: int) -> Tuple[str, str, str, str]:
    return (
        f"enp1s0f{port}np{port}",
        f"enP2p1s0f{port}np{port}",
        f"rocep1s0f{port}",
        f"roceP2p1s0f{port}",
    )


def build_plan(mode: str = "tp8", context_len: int = 0, spec_mode: str = "dflash", conf_path: str = "") -> dict:
    inv = load_inventory(conf_path)
    if mode == "tp8":
        ctx = context_len or (131072 if spec_mode != "none" else 196608)
        per_gpu_gib = round(TOTAL_WEIGHT_GIB / 8.0 + (1.63 if spec_mode == "nextn" else 1.35 if spec_mode == "dflash" else 0.0), 2)
        # Balanced 200GbE read-only NFS mapping (nodes 6, 7, 8 hold local NVMe copies; nodes 1..5 mount over 200GbE)
        nfs_server_for = {n: example_address("A", 0, source) for n, source in enumerate((8, 8, 7, 7, 6), 1)}
        stages = []
        for r, nid in enumerate(range(1, 9)):
            info = inv[nid]
            ifa, ifb, ha, hb = port_ifaces(info["sw_port"])
            stages.append({
                "rank": r,
                "pp_rank": 0,
                "tp_rank": r,
                "node_id": nid,
                "node": info["host"],
                "island": info["island"],
                "crs_qsfp": info["crs_qsfp"],
                "sw_port": info["sw_port"],
                "sw_if_a": ifa,
                "sw_if_b": ifb,
                "sw_ip_a": example_address(info["island"], 0, nid),
                "sw_ip_b": example_address(info["island"], 1, nid),
                # Bind NCCL strictly to the Switch-A port's 2 RoCEv2 HCAs so bridge nodes never route collectives onto cross-island cables
                "nccl_hcas": f"{ha},{hb}",
                "num_layers": NUM_LAYERS,
                "weight_gib": per_gpu_gib,
                "storage_mode": "island-nfs-ro" if nid in nfs_server_for else "local-nvme",
                "nfs_server_ip": nfs_server_for.get(nid, ""),
            })
        return {
            "model_repo": MODEL_REPO,
            "model_revision": MODEL_REV,
            "draft_repo": DRAFT_REPO,
            "draft_revision": DRAFT_REV,
            "topology_kind": "switch-a-tp8",
            "tp_size": 8,
            "pp_size": 1,
            "world_size": 8,
            "context_length": ctx,
            "spec_mode": spec_mode,
            "head_node": inv[1]["host"],
            "stages": stages,
        }

    # Optional 15-node dual-island PP=15 layout for 1M context
    ring_ids = [1, 6, 8, 7, 5, 3, 4, 2, 14, 15, 12, 10, 11, 9, 13]
    counts = [5, 6, 6, 5, 5, 5, 5, 5, 6, 5, 5, 5, 5, 5, 5]
    ctx = context_len or 1048576
    stages = []
    pos = 0
    for r, nid in enumerate(ring_ids):
        info = inv[nid]
        isl = info["island"]
        ifa, ifb, ha, hb = port_ifaces(info["sw_port"])
        c = counts[r]
        stages.append({
            "rank": r,
            "pp_rank": r,
            "tp_rank": 0,
            "node_id": nid,
            "node": info["host"],
            "island": isl,
            "crs_qsfp": info["crs_qsfp"],
            "sw_port": info["sw_port"],
            "sw_if_a": ifa,
            "sw_if_b": ifb,
            "sw_ip_a": example_address(info["island"], 0, nid),
            "sw_ip_b": example_address(info["island"], 1, nid),
            "nccl_hcas": f"{ha},{hb}",
            "start_layer": pos,
            "end_layer": pos + c,
            "num_layers": c,
            "weight_gib": round(c * 9.02, 2),
            "storage_mode": "local-nvme",
            "nfs_server_ip": "",
        })
        pos += c
    return {
        "model_repo": MODEL_REPO,
        "model_revision": MODEL_REV,
        "topology_kind": "dual-island-pp15",
        "tp_size": 1,
        "pp_size": 15,
        "world_size": 15,
        "context_length": ctx,
        "spec_mode": spec_mode,
        "partition_csv": ",".join(map(str, counts)),
        "head_node": inv[1]["host"],
        "stages": stages,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="GLM-5.3-DERISKED-RED-FP8 topology planner")
    ap.add_argument("action", nargs="?", default="plan", choices=["plan"])
    ap.add_argument("--mode", default=os.environ.get("TOPO_MODE", "tp8"), choices=["tp8", "pp15"])
    ap.add_argument("--context-length", type=int, default=int(os.environ.get("CONTEXT_LEN", "0") or 0))
    ap.add_argument("--spec-mode", default=os.environ.get("SPEC_MODE", "dflash"), choices=["dflash", "nextn", "none"])
    ap.add_argument("--nodes-conf", default=os.environ.get("NODES_CONF", ""))
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    plan = build_plan(mode=args.mode, context_len=args.context_length, spec_mode=args.spec_mode, conf_path=args.nodes_conf)
    if args.json:
        print(json.dumps(plan, indent=2))
        return

    print(f"Model    : {plan['model_repo']} @ {plan['model_revision'][:12]}")
    print(f"Topology : {plan['topology_kind']} (TP={plan['tp_size']}, PP={plan['pp_size']}, Context={plan['context_length']:,}, Spec={plan['spec_mode']})")
    print("-" * 92)
    print(f"{'Rank':<5} {'Node':<10} {'Isl':<4} {'SW-Port':<9} {'Fabric IP':<15} {'RoCEv2 HCAs':<26} {'Storage'}")
    print("-" * 92)
    for s in plan["stages"]:
        print(f"r{s['rank']:<4} {s['node']:<10} {s['island']:<4} P{s['sw_port']}({s['crs_qsfp']})  {s['sw_ip_a']:<15} {s['nccl_hcas']:<26} {s['storage_mode']}")


if __name__ == "__main__":
    main()

# Dual-Island 200G RoCEv2 Fabric & Switch Configuration Guide

This document describes how to wire **15× NVIDIA GB10 (Blackwell `SM121`, 128 GB Unified Memory, ConnectX-7 dual-port 200GbE)** nodes across **two 4-port 400G switches (`MikroTik CRS804-4DDQ`)** plus **three direct 200G QSFP56 cross-island DAC bridges**.

---

## 1. Physical Cabling Bill of Materials

- **Compute Nodes**: 15× NVIDIA GB10 (`SM121`, 128 GB LPDDR5X unified memory, dual-port ConnectX-7 `200GbE` QSFP56).
  - Note: Each physical ConnectX-7 QSFP56 port on GB10 uses a **Socket-Direct `2× PCIe Gen5 x4` dual-rail layout**. Plugging in **1 physical 200G cable** exposes **2 Ethernet interfaces + 2 RoCEv2 HCAs** in Linux:
    - Physical Port `P0`: `enp1s0f0np0` + `enP2p1s0f0np0` (`rocep1s0f0` + `roceP2p1s0f0`)
    - Physical Port `P1`: `enp1s0f1np1` + `enP2p1s0f1np1` (`rocep1s0f1` + `roceP2p1s0f1`)
- **Switches**: 2× `MikroTik CRS804-4DDQ` (4× `400G QSFP-DD` cages per switch, RouterOS `7.24+`).
- **Cables (11 high-speed passive DACs total)**:
  1. **7× `400G QSFP-DD → 2× 200G QSFP56` breakout DACs**:
     - Switch A (`Port 1..4`): 4 breakout cables → `node01..node08` (8 nodes × 200G).
     - Switch B (`Port 2..4`): 3 breakout cables → `node09..node14` (6 nodes × 200G).
     - **Orientation rule**: Always plug the **8-lane `QSFP-DD` trunk head** into the switch cage, and the **two 4-lane `QSFP56` tails** into two GB10 nodes. Reversing a breakout cable leaves the two tails electrically isolated.
  2. **1× straight `200G QSFP56` DAC**:
     - Switch B `Port 1` (`qsfpdd1-1` sub-interface, first 4 lanes) → `node15` (`qsfpdd1-5` remains free for an optional 16th node `node16`).
  3. **3× straight `200G QSFP56` cross-island direct DACs** (cabled between the unused second QSFP56 cage of 3 Island-A nodes and 3 Island-B nodes):
     - `link-1-13`: `node01 P1` ↔ `node13 P1`
     - `link-2-14`: `node02 P1` ↔ `node14 P1`
     - `link-3-15`: `node03 P0` ↔ `node15 P0`

---

## 2. MikroTik CRS804-4DDQ Switch Configuration (`RouterOS 7.24+`)

Apply the same hardware-offloaded L2 `fabric` bridge configuration on **both Switch A and Switch B**:

1. **Disable auto-negotiation and force `200G-baseCR4`** on all eight `200G` breakout lanes (`qsfpdd{1..4}-{1,5}`);
2. **Place all eight `200G` sub-interfaces into a single hardware-offloaded L2 bridge** (`qos-hw-offloading=yes`);
3. **Keep management Ethernet (`ether1`, `ether2`) out of the `fabric` bridge** so high-speed RoCEv2 traffic never leaks onto the management plane.

```rsc
# Minimal sanitized RouterOS configuration template for CRS804-4DDQ (Switch A & Switch B)
/interface bridge
add name=fabric protocol-mode=none

/interface ethernet
set [ find default-name=qsfpdd1-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd1-5 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd2-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd2-5 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd3-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd3-5 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd4-1 ] auto-negotiation=no speed=200G-baseCR4
set [ find default-name=qsfpdd4-5 ] auto-negotiation=no speed=200G-baseCR4

/interface ethernet switch
set 0 qos-hw-offloading=yes

/interface bridge port
add bridge=fabric interface=qsfpdd1-1
add bridge=fabric interface=qsfpdd1-5
add bridge=fabric interface=qsfpdd2-1
add bridge=fabric interface=qsfpdd2-5
add bridge=fabric interface=qsfpdd3-1
add bridge=fabric interface=qsfpdd3-5
add bridge=fabric interface=qsfpdd4-1
add bridge=fabric interface=qsfpdd4-5
```

---

## 3. Non-Overlapping `/24` Dual-Rail IP Addressing Plan

**Critical NCCL 2.31+ requirement**: Never reuse the same `/24` IPv4 subnet on two disconnected L2 switches, and never pack multiple `/30` point-to-point links into the same `10.x.y.0/24` block — `NCCL_IB_SUBNET_AWARE_ROUTING=1` matches RoCEv2 GIDs using a `/24` mask by default and will misroute traffic across disconnected islands if prefixes overlap.

| Plane / Link | Rail 0 Subnet (`enp1s0f*`) | Rail 1 Subnet (`enP2p1s0f*`) | Host Octet Rule (`N = 1..15`) |
| --- | --- | --- | --- |
| **Switch A** (`node01..node08`) | `10.20.11.0/24` | `10.20.12.0/24` | `.10 + N` (`.11` .. `.18`) |
| **Switch B** (`node09..node15`) | `10.20.21.0/24` | `10.20.22.0/24` | `.10 + N` (`.19` .. `.25`) |
| **Bridge `link-1-13`** (`node01 ↔ node13`) | `10.20.31.0/24` | `10.20.32.0/24` | `.1` ↔ `.13` |
| **Bridge `link-2-14`** (`node02 ↔ node14`) | `10.20.33.0/24` | `10.20.34.0/24` | `.2` ↔ `.14` |
| **Bridge `link-3-15`** (`node03 ↔ node15`) | `10.20.35.0/24` | `10.20.36.0/24` | `.3` ↔ `.15` |

### Measured Network Baseline (`NCCL 2.31.2`, `nccl-tests 2.19.7`, RoCEv2 `gid_index=3`)
- **Island A 8-node All-Reduce (`1–8 GiB`)**: **`22.37 GB/s`** bus bandwidth, bit-exact.
- **Island B 7-node All-Reduce (`1–8 GiB`)**: **`22.65–22.73 GB/s`** bus bandwidth, bit-exact.
- **Cross-Island Direct Dual-Rail RDMA Write (`4 MiB` / `16 B`)**: **`108.72–108.80 Gb/s`** single-rail, **`184.72 Gb/s`** concurrent dual-rail, **`1.43–1.46 µs`** latency.
- **15-Node Directed GPU Pipeline Ring (`edge-roce`)**: `16 KiB` **`0.76 ms/ring`** (`50.4 µs/hop`), `16 MiB` **`13.99 ms/ring`** (`17.99 GB/s` per hop including kernel launch).

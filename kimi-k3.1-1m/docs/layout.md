# Two switches, seven direct pairs

Each switch has four cages in 2 × 200 GbE breakout mode. All eight branches on each switch lead to different systems. The second high-speed port on each system connects directly to its partner where present. The two switches have no spare breakout branch for a trunk. The rank numbers below are logical identifiers.

```mermaid
flowchart LR
    A["Switch A<br/>4 × (2 × 200 GbE)"]
    B["Switch B<br/>4 × (2 × 200 GbE)"]
    A --- R0["R0"] === R10["R10"] --- B
    A --- R5["R5"] === R11["R11"] --- B
    A --- R3["R3"] === R8["R8"] --- B
    A --- R4["R4"] === R13["R13"] --- B
    A --- R15["R15"] === R14["R14"] --- B
    A --- R1["R1"] === R12["R12"] --- B
    A --- R6["R6"] === R7["R7"] --- B
    A --- R2["R2 · spare port"]
    R9["R9 · spare port"] --- B
    classDef open fill:#fdf0dc,stroke:#b5640c,color:#65330b
    class R2,R9 open
```

Thick links are 200 GbE point-to-point connections. The TP ring follows ascending ranks, then returns to R0. It crosses switches at R6 ↔ R7 and R14 ↔ R15. A separate reduction path can split a large tensor into seven pieces, reduce corresponding parts over the active pairs and gather the result within each switch. Both systems with a free port still participate in all local collectives and all model layers.

| Cache slot | Switch A rank | Switch B rank | Direct link | Owned attention ordinals in each group |
|---:|---:|---:|---|---|
| 0 | 0 | 10 | Yes | 0, 8, 16 |
| 1 | 5 | 11 | Yes | 1, 9, 17 |
| 2 | 3 | 8 | Yes | 2, 10, 18 |
| 3 | 4 | 13 | Yes | 3, 11, 19 |
| 4 | 15 | 14 | Yes | 4, 12, 20 |
| 5 | 1 | 12 | Yes | 5, 13, 21 |
| 6 | 6 | 7 | Yes | 6, 14, 22 |
| 7 | 2 | 9 | Open | 7, 15, 23 |

## Three partitions serve different purposes

1. All 16 tensor ranks participate in every layer of the target. A single pipeline stage removes stage-to-stage token handoffs.
2. The 896 routed experts are split into two sets of 448. Ranks 0–7 have the first set and ranks 8–15 have the second set. Each group shards its expert matrices eight ways.
3. Two switch-local groups split the router and latent projection rows. Each group also holds a full copy of the attention history distributed by layer. The two expert groups and two switch groups have different membership.

## Memory at 1,048,576 positions

The text path has 69 linear-attention layers and 24 sparse attention layers. A latent row costs 656 bytes. The indexer needs 132 bytes per position per sparse layer. One rank keeps three complete latent histories, one reusable write buffer for other layers, and the 24 index histories. Queries are sent to the rank that owns the layer, and each rank gets back its own six attention heads. All history remains addressable.

| Target buffers per GPU | Bytes per position | GiB at the context limit |
|---|---:|---:|
| Layer-owned | 4 × 656 + 24 × 132 = 5,792 | 5.65625 |
| All layers on every GPU | 24 × (656 + 132) = 18,912 | 18.46875 |

The difference is 12.8125 GiB per GPU before rounding, page padding and workspace. The draft holds another 640 bytes per position. Linear-attention state, temporary activations, weights, allocator overhead and operating system memory are additional. Context capacity belongs to a shared pool. Two simultaneous requests cannot both consume one million tokens.

The [rank planner](../topology.py) and [tests](../test_recipe.py) check every peer, both ring crossings, expert ownership, and exactly one owner for each of the 24 attention layers per switch.

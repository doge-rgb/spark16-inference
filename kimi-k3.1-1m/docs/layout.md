# Two switches, seven direct pairs

Each switch has four cages in 2 × 200 GbE breakout mode. All eight branches on each switch lead to different systems. The second high-speed port on each system connects directly to its partner where present. The two switches have no spare breakout branch for a trunk. The rank numbers below are logical identifiers.

![Seven direct pairs across two switch groups. R2 and R9 each have an open port.](wiring.svg)

[Full-size vector drawing](wiring.svg) · [Rank planner](../topology.py) · [Diagram generator](../draw_wiring.py)

The drawing uses logical ranks R0–R15. Each row is one cache slot, in order from 0 to 7. Q1–Q4 and branches a/b show an example breakout order. Match the ranks and their peers when assigning physical ports. The diagram omits management links.

| Cable | Count | Connection |
|---|---:|---|
| 400 GbE to dual 200 GbE breakout | 8 | Four per switch, one branch per system |
| 200 GbE direct link | 7 | One per solid horizontal pair, including both purple pairs |
| Optional eighth direct link | 0 installed | R2 and R9 have a free port each. Adding a cable also requires revisiting the seven-pair reduction plan. |

Regenerate the SVG with `python3 -B draw_wiring.py` from the model directory. It reads only the rank planner. The layout test checks the diagram against every assignment.

## Why two links are highlighted

One tensor-parallel ring visits all 16 ranks. Starting at R0 and following ascending ranks, it leaves group A at **R6 → R7**, visits R7 through R14 in group B, then returns to A at **R14 → R15**. R15 closes the loop through switch A to R0. All other neighbors use their local switch. This traversal illustrates the ring order. The physical links are full duplex.

Both purple links have the same 200 GbE line rate as the other five direct links. Purple marks the two crossings of this one ring. A separate reduction path can split a large tensor into seven pieces, reduce corresponding parts over the active pairs and gather the result within each switch. Both systems with a free port still participate in all local collectives and all model layers.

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

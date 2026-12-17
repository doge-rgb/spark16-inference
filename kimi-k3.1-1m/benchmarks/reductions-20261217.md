# Seven-link reduction controls · 2026-12-17

These [pinned runtime](manifest.json) component runs use 16 SM121 GPUs, two groups of eight, seven direct pairs and the serving rank order. They contain no model weights or text generation. The question is how much time the current small-message backend saves on decode-shaped traffic.

Each set contains two BF16 sums across all ranks with widths 7,168 and 10,752. One row gives 14,336 and 21,504 bytes per rank, eight rows give 114,688 and 172,032 bytes. The ring uses one NCCL channel. The hierarchical path uses two channels within each group and seven cross-group slices. The small path uses stream-ordered verbs. The all-gather probes have different producer counts and are excluded here.

| Rows | Path | Median ms | p95 ms |
|---:|---|---:|---:|
| 8 | TP ring, two crossings | 51.7425 | 52.9009 |
| 8 | Seven slices | 39.4361 | 42.8730 |
| 8 | Small-message verbs | 12.0200 | 13.7486 |
| 1 | TP ring, two crossings | 40.3268 | 41.4425 |
| 1 | Seven slices | 30.8533 | 31.9505 |
| 1 | Small-message verbs | 9.9170 | 10.2072 |

Each observation times five replays of a 12-set graph and scales the 60 sets to 92. Use the maximum rank duration for each of five observations. Nearest-rank p95 equals the maximum here. All ranks completed. The sampled direct-link transmit rate ranged from 0.01292 to 0.01323 Gbit/s across the 14 cabled endpoints in the small path and from 0.02686 to 0.02724 Gbit/s on the hierarchical path. The ring was uneven at 0 to 0.64059 Gbit/s. These windows include setup, other collectives and teardown. No sampled adaptive retransmits, timeouts or receive buffer overruns were recorded.

Retain the existing small-message path for the next tests. Keep the real inference comparison separate because the components ran in series. Seven- and eight-lane sources compiled on SM121. The eight-lane hardware comparison remains blocked by the missing link.

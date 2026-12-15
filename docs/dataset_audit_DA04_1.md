# DA04.1 — Similarity graph analysis

Date: 2026-12-15  
Environment: Kaggle, Paddy Doctor competition input  
Evidence: operator-supplied notebook output.

## Method

Construct an undirected graph with one vertex per SHA-256 representative (DA02) and one edge per perceptual candidate pair (DA03, Hamming distance at most four). Compute connected components using NetworkX. Assign a deterministic component identifier by decreasing component size, then minimum image identifier.

## Results

| Metric | Value |
| --- | ---: |
| Vertices | 10333 |
| Edges | 2829 |
| Connected components | 8461 |
| Singleton components | 7530 |
| Multi-image components | 931 |
| Images in multi-image components | 2803 |
| Largest component | 26 |
| Mixed-label components | 23 |

Component size histogram (size: frequency): 1:7530, 2:583, 3:159, 4:72, 5:40, 6:30, 7:9, 8:7, 9:8, 10:7, 11:4, 12:1, 13:4, 14:2, 16:3, 21:1, 26:1.

Arithmetic checks: sum of histogram frequencies = 8461; size-weighted sum = 10333; 2803/10333 = 27.1267%; 23/931 = 2.4705%.

## Partition design

Use complete connected components as conservative grouping constraints. Retain original labels in mixed-label groups and inspect representative cross-label and same-label candidates. Allocate representatives to approximately 70/15/15 partitions with a fixed seed, targeting class proportions and total sample sizes. Verify component and candidate-edge separation, unique image identifiers and SHA-256 representatives, coverage and class counts. Preserve split manifest and checksum locally. Freeze the manifest after review and use it in all comparable experiments. The similarity graph provides a proxy for acquisition dependence; plant/farm-level validation remains conditional on acquisition identifiers.

DA04.2: candidate review and provisional group-aware partition generation. Empirical classification experiments follow partition validation.

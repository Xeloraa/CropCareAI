# DA04.2 — Group-aware experimental partition

Date: 2026-12-15
Environment: Kaggle, Paddy Doctor competition input
Evidence: operator-supplied split report; aggregate arithmetic independently checked.

## Allocation method

Randomly permute the 8,461 connected components using NumPy seed 42; generate 200 allocations targeting 70/15/15 by component count. Minimise the sum of mean squared relative class-count error and mean squared relative image-count proportion error. Assign complete components to individual partitions. Select the minimum objective among the sampled allocations.

## Results

| Metric | Value |
| --- | ---: |
| Images | 10333 |
| Training | 7207 (69.747%) |
| Validation | 1556 (15.059%) |
| Test | 1570 (15.194%) |
| Allocation objective | 0.0025479390817347547 |
| Cross-partition candidate edges | 0 |

| Class | Training | Validation | Test |
| --- | ---: | ---: | ---: |
| bacterial_leaf_blight | 324 | 70 | 77 |
| bacterial_leaf_streak | 268 | 53 | 59 |
| bacterial_panicle_blight | 230 | 51 | 55 |
| blast | 1210 | 252 | 266 |
| brown_spot | 645 | 146 | 162 |
| dead_heart | 982 | 211 | 236 |
| downy_mildew | 434 | 92 | 92 |
| hispa | 1111 | 243 | 235 |
| normal | 1250 | 268 | 231 |
| tungro | 753 | 170 | 157 |

All class counts reconcile with split sizes and the 74 removed redundant copies. Minimum class support is 230, 51 and 55 for train, validation and test respectively.

## Manifest

DA04_split_manifest.csv
Reported SHA-256: 404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4

Retain the manifest and candidate/group reports in the authorised computing environment. Recompute the checksum before training. The split is provisional pending candidate review. Component isolation is a proxy for acquisition dependence; site/plant independence requires acquisition identifiers. Subsequent model comparisons must load the frozen manifest instead of randomly repartitioning images. Reserve test labels for final evaluation under a predeclared protocol.

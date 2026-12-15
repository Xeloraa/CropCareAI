# E02.2 — Multi-task class and selective prediction review

Date: 2026-12-15. Source: uploaded E02 validation_diagnostics (1).json. Epoch 14; S01 validation. Confusion matrix independently summed: 1556 observations, 1481 correct, 75 errors.

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| bacterial_leaf_blight | .957143 | .957143 | .957143 | 70 |
| bacterial_leaf_streak | .912281 | .981132 | .945455 | 53 |
| bacterial_panicle_blight | .978261 | .882353 | .927835 | 51 |
| blast | .892989 | .960317 | .925430 | 252 |
| brown_spot | .971631 | .938356 | .954704 | 146 |
| dead_heart | .985981 | 1.000000 | .992941 | 211 |
| downy_mildew | .930233 | .869565 | .898876 | 92 |
| hispa | .977778 | .905350 | .940171 | 243 |
| normal | .963370 | .981343 | .972274 | 268 |
| tungro | .947977 | .964706 | .956268 | 170 |

Compared to E01, downy mildew F1 rises 5.85 percentage points and blast 2.46 points; bacterial panicle blight falls 4.30 points. Blast -> downy mildew errors fall from 16 to 3; downy mildew -> blast increases from 6 to 8. Hispa -> blast increases from 13 to 14. Single-seed validation evidence; compare repeated seeds.

## Calibrated selective prediction

| Confidence threshold | Accepted | Correct accepted | Incorrect accepted | Deferred |
| --- | ---: | ---: | ---: | ---: |
| .50 | 1534 | 1471 | 63 | 22 |
| .60 | 1507 | 1453 | 54 | 49 |
| .70 | 1477 | 1433 | 44 | 79 |
| .80 | 1428 | 1397 | 31 | 128 |
| .90 | 1370 | 1349 | 21 | 186 |
| .95 | 1284 | 1269 | 15 | 272 |
| .99 | 917 | 911 | 6 | 639 |

At .90, E02 coverage is 88.05%, accepted accuracy 98.47%, 54/75 errors deferred; E01 coverage 86.44%, accepted accuracy 98.81%, 66/82 errors deferred. Compare risk at matched coverage using validation logits rather than a single common threshold. These are validation-set diagnostics after fitting temperature; test remains reserved. No deployment threshold selected.

Next: controlled architecture comparison, followed by repeated-seed and matched-coverage analysis.

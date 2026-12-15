# E01.4 — Class-level and selective prediction diagnostics

Date: 2026-12-15. Source: uploaded validation_diagnostics.json, epoch 15, S01 validation partition. Confusion matrix totals independently checked: 1,556 images, 1,474 correct, 82 errors.

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| bacterial_leaf_blight | .970588 | .942857 | .956522 | 70 |
| bacterial_leaf_streak | .894737 | .962264 | .927273 | 53 |
| bacterial_panicle_blight | .961538 | .980392 | .970874 | 51 |
| blast | .900794 | .900794 | .900794 | 252 |
| brown_spot | .944056 | .924658 | .934256 | 146 |
| dead_heart | .995261 | .995261 | .995261 | 211 |
| downy_mildew | .822917 | .858696 | .840426 | 92 |
| hispa | .978261 | .925926 | .951374 | 243 |
| normal | .967033 | .985075 | .975970 | 268 |
| tungro | .959770 | .982353 | .970930 | 170 |

Principal directed errors: blast to downy mildew (16), hispa to blast (13), downy mildew to blast (6), brown spot to bacterial leaf streak (5), hispa to normal (5). The first three account for 35/82 errors. These are candidate targets for evidence-acquisition research.

## Selective prediction using fitted temperature 1.4619717287883374

| Threshold | Accepted | Correct accepted | Errors accepted | Deferred |
| --- | ---: | ---: | ---: | ---: |
| .50 | 1536 | 1467 | 69 | 20 |
| .60 | 1509 | 1453 | 56 | 47 |
| .70 | 1483 | 1435 | 48 | 73 |
| .80 | 1440 | 1404 | 36 | 116 |
| .90 | 1345 | 1329 | 16 | 211 |
| .95 | 1249 | 1240 | 9 | 307 |
| .99 | 865 | 861 | 4 | 691 |

At threshold .90, coverage is 86.4396%, accepted accuracy 98.8104%, and 66/82 (80.4878%) initial errors are deferred. This quantifies selective prediction on the calibration/model-selection validation set. Additional-observation benefit requires linked observations and an explicit acquisition experiment. Threshold .90 is an illustrative operating point, not a frozen deployment threshold. Keep the test set reserved.

Next: E02 matched MobileNetV2 multi-task comparison, with disease, variety, and standardized age prediction from the shared image representation. Assess disease macro-F1, per-class F1, auxiliary metrics and calibration, followed by multiple seeds for robust comparison.

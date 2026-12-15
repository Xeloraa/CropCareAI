# E03.2 — Class-level and selective diagnosis review

Source: uploaded E03_Diagnostics.zip, 75,400 bytes, ZIP CRC passed, two expected files. Fresh local inspection: 1556 × 10 finite logits, 1556 unique image IDs, exact S01 validation ID set and matching labels in saved prediction order. Manifest file hash independently matches frozen S01. E03 and E04 saved image IDs and labels also match in order. Reported E03 checkpoint SHA-256 matches the recorded recovery digest.

Recomputed from E03 logits: 1498/1556 correct, 58 errors, macro-F1 0.9632149400593937; confusion matrix exactly matches report. NLL .1790007214055942 → .15040155787826628; Brier .06723198210541073 → .06382431456633786; 15-bin ECE .027619272614438976 → .014080222603643056 (T=1.4603928752907798).

| Class | F1 | Support |
|---|---:|---:|
| bacterial_leaf_blight | .978723 | 70 |
| bacterial_leaf_streak | .971963 | 53 |
| bacterial_panicle_blight | .990291 | 51 |
| blast | .938931 | 252 |
| brown_spot | .950704 | 146 |
| dead_heart | 1.000000 | 211 |
| downy_mildew | .903955 | 92 |
| hispa | .945378 | 243 |
| normal | .981273 | 268 |
| tungro | .970930 | 170 |

Most frequent confusion directions: hispa → blast (14), downy_mildew → blast (7), brown_spot → tungro (6). At calibrated threshold .90: 1450 accepted, 1428 correct, coverage .9318766066838047, accepted accuracy .9848275862068966; 106 deferred, including 36 of 58 errors. At .95: coverage .8791773778920309, accepted accuracy .9890350877192983 (archived report). E03 has greatest observed coverage at .90 among four primary configurations; E01 has slightly higher accepted accuracy. Calibration and selection share validation data, so comparisons are exploratory. No test inference, no fresh model inference.

Next: collect E02 raw logits and explicit image IDs, and E01 logits with IDs exported from the exact verified validation row order. Perform aligned group-level paired bootstrap comparisons, not an independent-image significance test. Keep E02 and E03 as primary candidates pending repeated seeds and held-out evaluation.

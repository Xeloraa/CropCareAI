# V03 — Paired E02/E03 validation comparison

Date: 2026-12-16. Inputs: uploaded E02_Diagnostics.zip, E03_Diagnostics.zip and DA04_split_manifest.csv. Fresh Python inspection of both ZIPs: CRC checks passed, logits finite (1556 × 10), unique image IDs exactly equal the validation set, labels match manifest, confusion matrices match reports. Manifest SHA-256 404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4 verified; 1269 similarity groups in validation; no group crosses a partition. Align by image_id before comparisons. Test predictions not used.

## Paired results

| Outcome | Images |
|---|---:|
| Both correct | 1469 |
| E02 correct only | 12 |
| E03 correct only | 29 |
| Both wrong | 46 |

E03 makes 58 errors versus E02's 75 (17 fewer errors, 22.67% relative error reduction). Class F1 improves for nine of ten classes; brown spot declines from .954704 to .950704. Largest increase is bacterial panicle blight, .927835 to .990291.

## Paired similarity-group bootstrap

Resample 1269 group IDs with replacement, 10,000 replicates, NumPy default_rng seed 42. Each sampled group contributes its entire confusion matrix for both models, with the same multiplicity. Compute image-weighted accuracy and unweighted mean of ten class F1 scores from each resampled confusion matrix; zero denominator maps to zero. Compute paired E03 minus E02 differences and 2.5th/97.5th percentile bounds.

| Metric | Observed difference (percentage points) | 95% percentile interval (percentage points) |
|---|---:|---:|
| Accuracy | +1.092545 | [+0.255910, +1.950585] |
| Macro-F1 | +1.610526 | [+0.475057, +2.869740] |

Fractions of replicates with positive differences: .9938 and .9976 respectively (not p-values). Both intervals exclude zero. This supports E03's improvement conditional on these selected checkpoints and the S01 validation sample; group similarity does not guarantee independent plants or sites, and validation was also used for selection/calibration. Intervals do not capture training-seed variability or constitute independent confirmatory test evidence.

## Calibration and selective prediction

Independently recomputed calibrated NLL: E02 .17152183773300064; E03 .15040155787826628. Brier: E02 .07711642362411728; E03 .06382431456633786. At .90 threshold E02 1370 accepted/1349 correct; E03 1450 accepted/1428 correct. E03 covers 80 additional images while conditional accuracy is similar. 

Next: predefine matched-protocol additional seed runs for E02/E03, benchmark efficiency and determine adaptive diagnosis dataset suitability before held-out test evaluation. No fresh model inference or training performed for this analysis.

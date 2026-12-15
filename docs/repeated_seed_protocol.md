# V04 — Repeated-seed protocol (predeclared before execution)

Objective: assess sensitivity to training randomness for the two leading multi-task configurations, E02 MobileNetV2 and E03 EfficientNetV2-S. Existing seed 42 results serve as the first run for each configuration. Recovery runs with seed 42 do not count as independent replicates.

## Run matrix

| Model | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| E02 | Existing | Planned | Planned |
| E03 | Existing | Planned | Planned |

All runs use S01 manifest SHA-256 404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4; 15 epochs, batch 32, 224x224, AdamW LR 1e-4, weight decay .01, original augmentation, full fine-tuning, disease CE + .2 variety CE + .2 standardized age MSE, selected by maximum validation disease macro-F1 (first epoch in a tie). Preserve original architecture-specific ImageNet initialization. The comparison therefore concerns the full configurations, rather than isolating architecture from pretraining. Use one T4 and record actual software and hardware. Same validation partition for all runs; no test images accessed for inference or tuning.

Primary endpoint: validation macro-F1; secondary: disease accuracy, auxiliary accuracy/MAE, calibrated NLL, Brier and ECE, selective coverage and conditional accuracy at 0.90. Report all seed results, mean, sample SD, range and paired seed differences; three seeds provide a preliminary variability estimate, not a strong significance claim. Bootstrap intervals from V03 address sampled validation groups, not seed variation. Retain every successful run; record any failures without selecting seeds retrospectively. Decide deployment candidate considering observed variation, accuracy, calibration and efficiency, prior to final test.

## Execution and retention

- E02 script: experiments/replication/e02_replicate.py, commit 52da4aa38409161c4ada6bc5f3cfce8d92c7e040.
- E03 script: experiments/replication/e03_replicate.py, commit e0872e3ba0b787ba5407ab3b0ae922ee4cdb62bc.
- Default seed 43; change only SEED to 44 for second run. Unique output paths and fail-if-directory-exists guard preserve original and replication runs. Archive training outputs before running diagnostics, then refresh archive with calibration report and aligned validation logits, CRC-check ZIP, and display relative download link. Download locally after each run; Kaggle persistence not guaranteed.
- Source scripts were retrieved and replication revisions committed/read back; new scripts have not yet been executed in Kaggle. Report actual runtime errors and verify outputs/checksums before interpreting results.

Planned sequence: E02/43, E03/43, E02/44, E03/44. No new architecture sweep.
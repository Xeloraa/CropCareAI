# E01.3 — Validation diagnostics and temperature scaling

Date: 2026-12-15. Evidence: operator-supplied Kaggle console output.

## Checkpoint verification

S01 validation partition: 1,556 observations. Epoch 15 checkpoint SHA-256:
`5d3ded00ff838a50befbc5dcf7e37bcf84a9135dd4246559380a2f54e2918f16`

Reloaded accuracy 0.9473007712082262 and macro-F1 0.9423679019274835 reproduce the selected training checkpoint's reported metrics. Diagnostics completed using the scoped TorchVersion allowlist correction (commit 4d5f559).

## Calibration

Fit a positive scalar temperature to validation logits by minimizing multiclass negative log likelihood. Fitted T = 1.4619717287883374.

| Metric | Original | Temperature-scaled |
| --- | ---: | ---: |
| Negative log likelihood | 0.21279289510994248 | 0.18503661334838575 |
| Multiclass Brier score (summed over classes) | 0.08675386237213353 | 0.08170293739267516 |
| ECE (15 equal-width confidence bins) | 0.030073667128254482 | 0.010707243262838872 |
| Mean top-class confidence | 0.9768806441825697 | 0.9515272684605505 |

Relative reductions: NLL 13.0438%, Brier 5.8221%, ECE 64.3966%. Positive scalar temperature scaling preserves argmax class predictions. The average confidence minus observed accuracy decreased from approximately 2.958 to 0.423 percentage points.

## Interpretation and evidence retention

The reported results demonstrate improved in-sample calibration diagnostics after temperature fitting. The validation partition also served model selection; final held-out evaluation remains reserved. The full validation_diagnostics.json (per-class metrics, confusion matrix, reliability bins and risk/coverage summaries) and validation_logits.npz remain in the authorised Kaggle environment and await inspection. Retain these outputs and best.pt alongside config.json and history.csv. The recorded checkpoint digest is operator-reported, pending independent file verification if needed.

Next: inspect class-level and selective prediction diagnostics; compare disease-only and multi-task models under matched S01 training conditions, with the held-out test set reserved.

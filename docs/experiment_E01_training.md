# E01.2 — MobileNetV2 baseline training

Date: 2026-12-15. S01 partition. Source: operator-supplied Kaggle console output; original history/config/checkpoint files to be retained in the authorised environment.

Training protocol: [train_baseline.py](../experiments/e01/train_baseline.py), commit c6abfb8. Single T4, 15 epochs, seed 42, AdamW 1e-4, batch 32, unweighted cross-entropy. Selection metric: validation macro-F1.

## Epoch history (console precision)

| Epoch | Training loss | Validation loss | Validation accuracy | Validation macro-F1 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.5977 | 1.0214 | 0.6497 | 0.4880 |
| 2 | 0.7752 | 0.6238 | 0.7956 | 0.7344 |
| 3 | 0.4576 | 0.4221 | 0.8593 | 0.8173 |
| 4 | 0.2931 | 0.3511 | 0.8728 | 0.8391 |
| 5 | 0.2002 | 0.2983 | 0.9113 | 0.8928 |
| 6 | 0.1490 | 0.2493 | 0.9274 | 0.9164 |
| 7 | 0.1142 | 0.2608 | 0.9274 | 0.9130 |
| 8 | 0.0967 | 0.2229 | 0.9319 | 0.9212 |
| 9 | 0.0735 | 0.2317 | 0.9306 | 0.9235 |
| 10 | 0.0659 | 0.2293 | 0.9402 | 0.9326 |
| 11 | 0.0596 | 0.2409 | 0.9306 | 0.9220 |
| 12 | 0.0453 | 0.2135 | 0.9383 | 0.9332 |
| 13 | 0.0522 | 0.2182 | 0.9357 | 0.9250 |
| 14 | 0.0439 | 0.2037 | 0.9434 | 0.9311 |
| 15 | 0.0412 | 0.2128 | 0.9473 | 0.9424 |

## Selected checkpoint (full reported precision)

- Epoch: 15
- Training loss: 0.04119471233765593
- Validation loss: 0.21279289540391808
- Validation accuracy: 0.9473007712082262
- Validation macro-F1: 0.9423679019274835
- Epoch duration: 47.84 s (epoch 15 only)

Accuracy corresponds to 1,474/1,556 correct predictions. The minimum observed validation loss is 0.2037 at epoch 14. Macro-F1 selects epoch 15 under the predefined rule. Training and validation losses diverge late in the run, motivating confidence analysis and model comparison.

## Next stage

Reload best.pt and verify its configuration and validation metrics; compute per-class precision/recall/F1, confusion matrix, negative log likelihood, multiclass Brier score and calibration error. Fit temperature on validation logits. Post-fit validation metrics describe the fitting set; the locked test partition remains reserved for final comparison after model selection and evaluation protocol are fixed. Preserve aggregate results in the repository.

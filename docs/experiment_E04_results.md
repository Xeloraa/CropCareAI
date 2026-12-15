# E04 — Frozen DINOv2 ViT-S/14 representation pilot

Date: 2026-12-16. Evidence: operator-supplied Kaggle console output. Protocol: script 80be4ff, S01, seed 42, 224px deterministic inputs, frozen encoder and three trainable linear prediction heads. All 15 epochs completed. Optional xFormers acceleration unavailable; execution completed with fallback implementation.

Feature extraction: 7,207 training images in 42.58 s; 1,556 validation images in 7.82 s. Total reported feature extraction time 50.40 s; excludes loading, head training and backup creation.

## Epoch history (console precision)

```csv
epoch,val_accuracy,val_macro_f1,val_variety_accuracy,val_age_mae_days
1,.6144,.5630,.7796,5.84
2,.6722,.6049,.8233,5.49
3,.6960,.6226,.8361,5.59
4,.6857,.6180,.8560,5.35
5,.7082,.6428,.8644,5.43
6,.7063,.6235,.8593,5.33
7,.7275,.6628,.8599,5.25
8,.7217,.6691,.8779,5.41
9,.7333,.6815,.8663,5.35
10,.7481,.6827,.8657,5.20
11,.7301,.6755,.8830,5.24
12,.7294,.6868,.8702,5.24
13,.7256,.6829,.8580,5.07
14,.7204,.6851,.8907,5.63
15,.7275,.6743,.8772,5.80
```

## Selected checkpoint and calibration

Epoch 12 selected by disease validation macro-F1. Accuracy 0.7294344473007712 (1135/1556 correct; 421 errors); macro-F1 0.6867865158927744. Maximum observed accuracy was 0.7481 at epoch 10; checkpoint selection follows the predefined macro-F1 rule. Reported head checkpoint SHA-256: 73e0ef832b3946f39bb0cb93e5eb09bdf1d835a9aeb2bf836cf363d17e60f637.

Temperature 0.9242192925907124. 

| Metric | Before | After |
| --- | ---: | ---: |
| NLL | 0.7793609749996264 | 0.7769642217797674 |
| Multiclass Brier | 0.37382194810696157 | 0.373248292546138 |
| ECE (15 bins) | 0.03390639041389514 | 0.028708455826132143 |
| Mean confidence | 0.7058822018976448 | 0.7267519282190097 |

Variety accuracy 0.8701799485861182; variety macro-F1 0.7391434213890209; majority baseline accuracy 0.6863753213367609. Age MAE 5.243623630201495 days; training median baseline 7.22172236503856 days. Calibration fitted and measured on model-selection validation partition.

## Pilot comparison and decision

| Experiment | Accuracy | Macro-F1 | Calibrated NLL | Calibrated ECE |
| --- | ---: | ---: | ---: | ---: |
| E01 | .947301 | .942368 | .185037 | .010707 |
| E02 | .951799 | .947110 | .171522 | .008234 |
| E03 | .962725 | .963215 | .150402 | .014080 |
| E04 | .729434 | .686787 | .776964 | .028708 |

Frozen DINOv2 with linear heads substantially underperforms the end-to-end fine-tuned CNN configurations on S01 validation. This tests the frozen representation protocol, not the performance ceiling of fine-tuned transformers. Differences in trainable parameters, augmentation, learning rate and pretraining qualify the comparison. Retain E04 as a negative exploratory result; E02 and E03 are provisional candidates for targeted replication and deployment tradeoff analysis. Test remains reserved; no additional training tonight.

Operator reports creation of CropCare_E04_Backup.zip. Download and verify encoder.pt, best.pt, config.json, history.csv, best_epoch.json, validation_diagnostics.json and validation_logits.npz. Actual archive integrity and source/encoder digests await inspection. Full E03/E04 class and selective prediction review pending. Preserve outputs before ending the session.

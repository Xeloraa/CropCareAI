# E02.1 — Multi-task calibration and auxiliary baselines

Date: 2026-12-15. Source: operator-supplied Kaggle diagnostic output. S01 validation, 1,556 images, epoch 14.

Checkpoint SHA-256 (reported): 6710d28ce7f7b5481d0c8d039eb4a5cd53d4d1bbe05decbcb706927f1fb609bb

Accuracy 0.9517994858611826; macro-F1 0.9471096807399363. Reload reproduces selected training metrics.

Temperature = 1.3182256392398006.

| Metric | Before | After |
| --- | ---: | ---: |
| NLL | 0.18519313797164524 | 0.17152183773300064 |
| Multiclass Brier | 0.07869644403876257 | 0.07711642362411728 |
| ECE (15 bins) | 0.02514769407185579 | 0.008233848690123405 |
| Mean confidence | 0.9706839559534546 | 0.952410700371374 |

Relative reductions: NLL 7.3822%, Brier 2.0077%, ECE 67.2580%. Temperature fitted and assessed on model-selection validation partition; test remains reserved.

## Auxiliary tasks

Variety accuracy 0.9717223650385605; macro-F1 0.908155756724215; training-majority baseline accuracy 0.6863753213367609. Age MAE 2.2494120263660933 days; training-median baseline MAE 7.22172236503856 days (relative reduction 68.8521%). These establish improvement over simple constant predictors on S01 validation; acquisition or dataset-specific correlations may contribute.

## Historical portfolio comparison

Original Portfolio (1).pdf (May 2026 upload) reports MobileNetV2 transfer learning on Paddy Doctor, disease accuracy 81.33%, variety accuracy 91.70%, age MAE 0.1064. Evaluation split and age units are unspecified. Current E02 validation results are 13.84995 and 5.47224 percentage points higher in reported disease and variety accuracy, respectively; this historical comparison does not establish a controlled improvement. E01 versus E02 is the matched S01 pilot comparison. 

Next: review full E02 validation_diagnostics.json for class and selective prediction performance before E03 architecture comparison. Retain all original experiment outputs locally.
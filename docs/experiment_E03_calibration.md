# E03.1 — EfficientNetV2-S calibration and auxiliary evaluation

Date: 2026-12-16. Evidence: operator-supplied Kaggle diagnostic output. S01 validation (1556 images), selected epoch 12. Regenerated checkpoint digest matches verified recovery archive: 3aa0801e6150328c669865da93953bbf18f13331150842557af95d8742976ef1.

Accuracy 0.9627249357326478, macro-F1 0.9632149400593937. Reload reproduces selected checkpoint metrics. Fitted temperature 1.4603928752907798.

| Metric | Before | After |
| --- | ---: | ---: |
| NLL | 0.1790007214055942 | 0.15040155787826628 |
| Multiclass Brier | 0.06723198210541073 | 0.06382431456633786 |
| ECE (15 bins) | 0.02761927261443898 | 0.014080222603643059 |
| Mean confidence | 0.9854262271560674 | 0.965732755888821 |

Auxiliary variety accuracy 0.9916452442159382; variety macro-F1 0.9846780877374535; majority baseline accuracy 0.6863753213367609. Age MAE 1.600034092314663 days; training median baseline 7.22172236503856 days.

E03 has the strongest observed validation accuracy, disease macro-F1 and calibrated NLL/Brier among E01–E03; E02 retains the lowest calibrated 15-bin ECE (0.008233848690123405). Calibration was fitted and summarized on the model-selection validation set; final test remains reserved. Full class and selective prediction JSON still awaits review.

Retain E03 diagnostics and validation logits alongside the verified checkpoint archive. Next: frozen DINOv2-S/14 feature probe, then targeted comparisons.

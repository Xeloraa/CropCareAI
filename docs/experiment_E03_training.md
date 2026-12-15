# E03 — EfficientNetV2-S multi-task pilot

Date: 2026-12-15. Evidence: operator-supplied Kaggle console output. Training script 7765ab1; S01, seed 42, matched E02 training protocol, ImageNet V1 initialization. 20,204,389 parameters; single Tesla T4.

## Epoch history (display precision)

```csv
epoch,train_total_loss,val_disease_loss,val_accuracy,val_macro_f1,val_variety_accuracy,val_age_mae_days
1,1.5800,.5421,.8278,.7789,.8265,4.19
2,.5216,.2705,.9190,.8977,.8907,3.00
3,.2900,.2348,.9287,.9195,.9229,2.63
4,.1865,.1877,.9434,.9430,.9576,2.28
5,.1435,.1856,.9460,.9432,.9640,1.96
6,.1195,.1944,.9563,.9557,.9743,2.04
7,.1018,.2081,.9557,.9561,.9769,1.83
8,.0889,.1657,.9576,.9571,.9749,1.84
9,.0728,.1774,.9582,.9585,.9775,1.86
10,.0747,.1850,.9595,.9585,.9852,1.66
11,.0702,.1608,.9582,.9561,.9794,1.70
12,.0631,.1790,.9627,.9632,.9916,1.60
13,.0607,.1743,.9531,.9541,.9801,1.69
14,.0561,.1659,.9582,.9543,.9884,1.50
15,.0456,.2083,.9569,.9567,.9781,1.58
```

All epochs report peak allocated GPU memory 4.87 GiB. Selected checkpoint: epoch 12 by predeclared validation macro-F1.

- Peak allocated GPU memory: 4.866296291351318 GiB
- Training total loss: 0.06305506754735314
- Training disease loss: 0.03848951745716811
- Validation disease loss: 0.17900071996515546
- Validation accuracy: 0.9627249357326478
- Validation macro-F1: 0.9632149400593937
- Validation variety accuracy: 0.9916452442159382
- Validation age MAE: 1.600034080623422 days
- Selected epoch duration: 100.28 s (total duration not provided)

Validation accuracy corresponds to 1,498 correct / 1,556 and 58 errors. Compared with E02, 17 additional correct predictions, +1.0925 percentage points accuracy, +1.6105 percentage points macro-F1. E03 reaches higher validation macro-F1 than E02's best by epoch 6. Lowest reported validation disease loss is 0.1608 at epoch 11, distinct from selected checkpoint. Late loss fluctuations motivate calibration diagnostics.

These are single-seed model-selection validation results; pretrained recipes differ. Retain S01 test for final assessment. Model size and compute costs must be evaluated against practical deployment requirements.

Next: reload epoch 12 and evaluate class metrics, calibration, selective prediction and auxiliary baselines using E03.1 script (86d6b87). Preserve original checkpoint, history, configuration and best epoch output.
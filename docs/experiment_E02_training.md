# E02 — Multi-task MobileNetV2 pilot

Date: 2026-12-15. Source: operator-supplied printed history.csv (rounded display precision); checkpoint reload pending. Training script 8aaaf02, S01, seed 42, disease/variety/standardized age loss weights 1/.2/.2.

## Epoch history

```csv
epoch,train_loss,train_disease_loss,val_variety_accuracy,val_age_mae_days,val_loss,val_accuracy,val_macro_f1,seconds
1,2.008589,1.614179,0.733290,4.818132,1.050871,0.642674,0.477531,61.55
2,1.040958,0.793680,0.774422,4.123626,0.629735,0.796915,0.736121,58.07
3,0.668542,0.473791,0.829692,3.653800,0.440280,0.845758,0.799029,60.27
4,0.460892,0.307247,0.861825,3.391385,0.351298,0.878535,0.841898,58.49
5,0.338662,0.209889,0.882391,3.146938,0.297334,0.899743,0.874635,60.21
6,0.269903,0.158805,0.895887,2.931126,0.251910,0.925450,0.909901,59.69
7,0.214609,0.118511,0.909383,2.820655,0.260312,0.921594,0.906523,62.18
8,0.180349,0.098786,0.917738,2.759057,0.223201,0.929306,0.918984,60.24
9,0.149651,0.079425,0.943445,2.566329,0.201410,0.940231,0.936410,61.64
10,0.133108,0.067843,0.955013,2.466334,0.208696,0.943445,0.939999,58.17
11,0.118531,0.061271,0.946658,2.557431,0.207633,0.939589,0.935029,57.29
12,0.098856,0.047322,0.965296,2.377621,0.203713,0.949229,0.946390,55.44
13,0.093958,0.046827,0.959512,2.283089,0.202263,0.939589,0.933001,58.00
14,0.087422,0.042547,0.971722,2.249412,0.185193,0.951799,0.947110,57.62
15,0.077763,0.036964,0.966581,2.221960,0.214208,0.946658,0.943287,57.69
```

All 15 epochs completed; recorded epoch times sum to 886.55 seconds (excludes setup). The selected epoch under validation disease macro-F1 is 14: accuracy .951799, macro-F1 .947110, disease CE .185193, variety accuracy .971722, age MAE 2.249412 days. E01 selected epoch 15 accuracy .94730077, macro-F1 .94236790, disease CE .21279290. E02 has 1481 correct and 75 errors versus E01's 1474 correct and 82 errors on the 1556-image validation partition. Pilot gains are 0.45 and 0.47 percentage points in accuracy and macro-F1 respectively. This is a single-seed validation comparison, not evidence of statistically established improvement or external generalisation. Auxiliary targets may reflect dataset correlations; compare with majority variety and training median age baselines. Test remains reserved.

Next: checkpoint reload, class diagnostics, auxiliary baselines and temperature scaling using E02 validation_diagnostics.py (af841d1). Preserve original checkpoint/history/config files.
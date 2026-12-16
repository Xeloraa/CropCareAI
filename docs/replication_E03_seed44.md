# V04 — E03 seed 44 (operator-reported completion)

Operator supplied all 15 epochs and completed validation diagnostics. E03 seed 44, Tesla T4, 20,204,389 parameters, selected epoch 11. Accuracy .9659383033419023 (1503/1556), macro-F1 .9661989391819622, disease loss .16046265479186814, variety accuracy .9858611825192802, variety macro-F1 .9753070909665935, age MAE 1.5940505976740473 days (diagnostic reload), peak allocated 4.866296291351318 GiB, selected epoch runtime 106.7 s. Temperature 1.2783148013314487; NLL .1604626556142179 -> .1494143330850106; Brier .05780448481147179 -> .05771074003196965; ECE .0186453890485641 -> .009019167128470767. Reported best.pt SHA-256 ec9ffca53a076a69b3660f3ba1db62ac9585d8e5b81879921d7f96275197ee95. Console confirms archive CropCare_E03_seed44_Backup.zip. Archive bytes not yet inspected.

All six training runs now reported complete. Preliminary seed-level statistics (fractions; SD is sample SD):
```json
{
  "E02": {
    "accuracy": {
      "mean": 0.9562982005141388,
      "sd": 0.003909230417929417,
      "min": 0.9517994858611826,
      "max": 0.9588688946015425
    },
    "f1": {
      "mean": 0.9502952440248976,
      "sd": 0.0029960684922081243,
      "min": 0.9471096807399363,
      "max": 0.9530566001528656
    }
  },
  "E03": {
    "accuracy": {
      "mean": 0.965509854327335,
      "sd": 0.0025973341158916055,
      "min": 0.9627249357326478,
      "max": 0.967866323907455
    },
    "f1": {
      "mean": 0.9641535072566111,
      "sd": 0.0017733935929912547,
      "min": 0.9630466425284773,
      "max": 0.9661989391819622
    }
  },
  "pairedF1": {
    "mean": 0.013858263231713427,
    "sd": 0.0033645574567433456,
    "min": 0.00999004237561163,
    "max": 0.016105259319457388
  },
  "pairedAccuracy": {
    "mean": 0.009211653813196219,
    "sd": 0.0019634000406837313,
    "min": 0.007069408740359884,
    "max": 0.010925449871465265
  }
}
```
E03 has higher validation macro-F1 for all three paired seeds. These descriptive results are conditional on the frozen validation partition and checkpoint selection; three seeds are insufficient for a strong inference about the full training-randomness distribution. Archive checks remain outstanding for E03/43, E02/44 and E03/44. No held-out test evaluation authorised. Next collect all three archives and perform V04A full verification before V05 review.
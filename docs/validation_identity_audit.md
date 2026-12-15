# V02 — Cross-artifact and S01 validation identity audit

Fresh inspection of uploaded artifacts, 2026-12-16. S01 manifest SHA-256 404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4 verified. Counts: train 7207, validation 1556, test 1570. Every identified similarity group occurs in a single split.

All three uploaded ZIPs (E02 8,515,501 bytes; E03 75,766,133 bytes; E04 82,078,597 bytes) pass ZIP CRC tests. E01 standalone checkpoint and E02/E03/E04 heads match the previously logged SHA-256 digests. E04 encoder digest matches its recorded config. E04 saved logits contain 1556 unique IDs; ID set exactly equals S01 validation IDs; every class label matches the manifest in prediction-row order. Confusion matrix matches stored diagnostics exactly. Independent calculations from saved logits reproduce accuracy .7294344473007712, macro-F1 .6867865158927744, NLL .7793609749996264 to .7769642217797674, Brier .37382194810696157 to .373248292546138 and ECE .03390639041389514 to .028708455826132143.

## Selective diagnosis at calibrated probability threshold 0.90

| Model | Coverage | Accuracy among accepted |
| --- | ---: | ---: |
| E01 | 86.4396% | 98.8104% |
| E02 | 88.0463% | 98.4672% |
| E04 | 31.6838% | 98.7830% |

E01/E02 values from uploaded diagnostic reports, not recomputed from raw logits in this audit. E04 values from validated prediction evidence. E04 can achieve comparable accepted-example accuracy but defers over two thirds of images; coverage is essential when reporting selective prediction.

Next evidence request: E03 validation_diagnostics.json and validation_logits.npz, which were generated after the original E03 ZIP was created. Preserve both in a separate small diagnostics archive. Full paired analysis requires aligned raw logits from E01/E02 as well. No new training or held-out test inference needed for this audit. Calibration and checkpoint selection used the same validation partition, so metrics remain exploratory. Similarity grouping does not establish same-plant observation identity. No independent model inference was performed.

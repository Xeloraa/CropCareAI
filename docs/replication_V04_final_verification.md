# V04 — Completed repeated-seed archive audit

16 December 2026. Executed the retained V04A verify_replications.py collector against the actual frozen DA04 manifest and all six available run archives, including the separate seed42 diagnostics archives. Result: complete=true, missing=[], errors=[], pretest_approved=false. All six checkpoint digests distinct; environment recorded consistently as Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, Tesla T4. Checks include manifest digest, split counts and group isolation, config, train-derived label mapping and age statistics, complete epoch history, maximum-F1 checkpoint selection, checkpoint digest, saved validation IDs/labels, confusion matrix and disease classification and calibrated probability metrics.

Final E03/44 archive: 75,838,274 bytes, six entries, CRC passed, SHA-256 a695d6cd1bacc81cf6b8cd69f67cc0c2b9b11c89e592179ee062df2291ac5e07; checkpoint ec9ffca53a076a69b3660f3ba1db62ac9585d8e5b81879921d7f96275197ee95. Epoch 11, accuracy .9659383033419023, macro-F1 .9661989391819622. Recomputed both pre/post calibration NLL .1604626556142179/.1494143330850106, Brier .05780448481147179/.05771074003196965, ECE .0186453890485641/.009019167128470767. At calibrated .90 threshold 1413/1556 accepted, 1396 correct, 17 incorrect accepted.

## Six-run summary
Means and sample SDs across three seeds per model, conditional on the same validation partition and selected epochs.

| Metric | E02 mean | E02 SD | E03 mean | E03 SD |
|---|---:|---:|---:|---:|
| Accuracy | .956298201 | .003909230 | .965509854 | .002597334 |
| Macro-F1 | .950295244 | .002996068 | .964153507 | .001773394 |
| Calibrated NLL | .155091877 | .014977074 | .141790046 | .014069277 |
| Calibrated Brier | .069184398 | .007478485 | .057347870 | .006665292 |
| Calibrated ECE | .009162962 | .001118366 | .011157498 | .002620120 |
| Coverage at .90 | .887317909 | .011873527 | .923093402 | .013050124 |
| Accepted accuracy at .90 | .986469104 | .001637090 | .986321729 | .001576215 |

Paired macro-F1 differences (E03 minus E02) for seeds 42,43,44: .0161052593, .0099900424, .0154794880; mean .0138582632, sample SD .0033645575. E03 higher F1 and coverage on each seed; mean accepted accuracy effectively similar, mean ECE slightly higher for E03. Auxiliary metrics retained as reported, not recomputed. This audit does not establish training independence, fresh image inference or unseen-site generalisation. No held-out image inference performed. V04 archive audit complete; V05 remains locked pending protocol review and separate approval. Do not select seed44 for test simply because its validation F1 is highest; retain originally specified seed42 checkpoints.
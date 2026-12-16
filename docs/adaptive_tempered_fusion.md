# AD02 — Cross-fitted tempered metadata fusion

Executed locally 2026-12-16 on saved E02/E03 diagnostic ZIPs and S01 manifest. Both ZIP CRC checks pass; exact manifest digest, validation IDs/labels and non-crossing similarity groups checked. No Kaggle, fresh CNN inference or test inference.

Protocol: same train-only smoothed joint P(variety, age bin | disease) as AD01 (age edges 51,61,71). Five shuffled GroupKFold folds (seed 42, 1269 validation groups). Fit temperature on four folds, then fit scalar lambda in [0,1] by minimizing disease NLL among low-confidence (<.90) fitting examples. Evaluate only the remaining fold. Both metadata answers requested for every low-confidence image if lambda>0; compare image-only, naive joint likelihood lambda=1 and fitted tempered likelihood. This differs from AD01's sequential stopping and question selection; isolates evidence weighting at fixed question count. All fold weights were positive. Evidence is actual recorded metadata, with assumed availability. Formula softmax(z/T + lambda log P(m|y)). No claim of coherent conditional likelihood or independent metadata. Original classifiers selected using the full validation set; cross-fitting separates postprocessor fitting from fold evaluation but cannot undo original model selection. Exploratory, not independent confirmation.

| Model/policy | Accuracy % | Macro-F1 % | Coverage % | Accepted accuracy % | Accepted correct/wrong | NLL | AURC |
|---|---:|---:|---:|---:|---|---:|---:|
| E02 image |95.1799|94.7110|87.5964|98.4593|1342/21|.17257944|.00831597|
| E02 naive |94.2159|93.1897|90.1028|98.2882|1378/24|.19599972|.00866010|
| E02 tempered |95.3085|94.8362|88.3676|98.4727|1354/21|.17457082|.00833037|
| E03 image |96.2725|96.3215|93.5733|98.3516|1432/24|.15128015|.01026746|
| E03 naive |96.0154|96.0320|94.8586|98.0352|1447/29|.15744125|.01092163|
| E03 tempered |96.4010|96.5548|93.9589|98.1532|1435/27|.15168771|.01028712|

Fitted lambdas E02: .112949,.317531,.106132,.037235,.105053. E03: .368826,.176243,.372883,.127737,.178537. Mean questions per image .248072 E02, .128535 E03 for either fusion policy. At matched accepted count of image-only, tempered accuracy identical for both architectures (E02 1342/1363, E03 1432/1456); neither improves NLL or AURC relative to image-only. E02 tempered adds 12 correct accepted without additional wrong accepted in aggregate; E03 adds 3 correct and 3 wrong accepted. Both improve all-image accuracy by two images only. No demonstrated consistent utility gain; retain as research result, do not deploy metadata fusion. AURC is empirical mean cumulative error risk after sorting confidence descending.

Next: real linked-view data provenance/identity check; if unavailable, implement explicitly labeled simulation for policy verification, not evidence of field effectiveness. For learned conditional fusion, obtain training-only out-of-fold logits and separate calibration before confirmatory test. Replication runs still pending.
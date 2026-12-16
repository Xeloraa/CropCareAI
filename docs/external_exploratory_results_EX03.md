# EX03 — Exploratory external evaluation results

Performed CPU inference on all 1,387 pre-frozen folder-labelled RiceLeafBD candidates after approval and lock commit c54cdc50e0c461093913cb18bdef780ace8862af. Every image byte digest matched the locked cohort; both original seed42 checkpoints loaded using the exact V05 model and loader sources. PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, two threads, batch eight, EX01C preprocessing including EXIF transpose. No fitting, tuning or post-inference exclusion. All ten outputs retained. Reference labels are provisional; strict EX01 annotation admission remains false.

| Metric | E02 | E03 |
|---|---:|---:|
| Accuracy | .11607786589762076 | .1910598413842826 |
| Four-reference-class macro-F1 | .14218529986493866 | .251498494905367 |
| Predictions outside reference taxonomy | 919 | 668 |
| Calibrated NLL | 3.412711338300395 | 3.1745557167822 |
| Calibrated Brier | 1.2103116851228872 | 1.1678370882370612 |
| ECE | .4744243231080575 | .42088428164021624 |
| Coverage .90 | .10598413842826243 | .18601297764960345 |
| Correct accepted | 31 | 27 |
| Wrong accepted | 116 | 231 |
| Accepted accuracy | .2108843537414966 | .10465116279069768 |
| Secondary restricted 4-class accuracy | .3193943763518385 | .36553713049747655 |

Correct classifications 161 and 265; paired counts 67 both correct, 94 E02 only, 198 E03 only, 1028 neither. Majority folder-label baseline 486/1387 (35.04%). Both full-taxonomy configurations fail even that descriptive baseline. Prevalence-standardised same-source reference from EX02A 95.89%/96.74% accuracy; difference is large but not causally attributable solely to geographic shift (reference-label uncertainty, acquisition and preprocessing differences, taxonomy and selection may contribute). At frozen .90 threshold the externally accepted predictions frequently disagree with folder labels; calibration transfer not demonstrated. Do not deploy as reliable on unfamiliar images. No external tuning or new independent confidence intervals because physical grouping is unavailable.

Saved NPZ IDs/labels and all calibrated metrics checked; independent sklearn accuracy, macro-F1, NLL and confusion matrix match. Eight evenly spaced images re-inferred, max absolute logit difference 0/E02 and 1.78814e-6/E03. Reconstructed CLI syntax checked, not rerun end-to-end. Package CropCare_EX03_Exploratory_External_Evaluation.zip, 346096 bytes, SHA-256 33408579cafb18124d462ff1790c7ec39c901f734ec51def78356ea179dbf575, CRC passed. Results JSON SHA-256 07154a0387d5daef7320dd6d1f4d6ed5fcba5a35297b54dc651ccfaf82a0e3f3. Cite DOI 10.17632/kx9rx8p2mz.1 and Rimi et al. arXiv:2501.08912. No source images redistributed. Next: preserve negative external findings, retain research-only deployment status, obtain genuine linked specimens for central hypothesis.
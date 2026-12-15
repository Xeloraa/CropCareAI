# DA04.3 — Visual review and partition freeze (S01)

Date: 2026-12-15

## Visual review

Review the operator-supplied ten-pair cross-label contact sheet generated using seed 42. The sampled pairs exhibit closely corresponding plant arrangements, leaf positions and backgrounds. The sheet includes Hispa/normal, bacterial leaf streak/brown spot, downy mildew/tungro, blast/downy mildew and blast/tungro examples, with Hamming distances 0, 2 or 4. These observations support conservative grouping of visually similar images. Original annotations remain intact. The sample is qualitative and does not establish the correct diagnosis or validate all candidate edges.

## Independent manifest verification

The uploaded DA04_split_manifest.csv was read directly and its SHA-256 recalculated:
`404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4`

| Check | Result |
| --- | --- |
| Rows and unique image IDs | 10,333 |
| Missing fields | 0 |
| Unique components | 8,461 |
| Components spanning partitions | 0 |
| Component size consistency | Passed |
| Mixed-label components | 23 |
| Training / validation / test | 7,207 / 1,556 / 1,570 |
| Class allocation vs DA04.2 | Exact agreement |

Freeze this exact manifest as S01. Retain the original file in the authorised computing environment and local project backup. Recheck its checksum in every experiment. Candidate-edge isolation is supported by the DA04.2 operator report and the verified component allocation; the complete edge list was not supplied for independent verification.

## Next experiment

E01: disease-only MobileNetV2 baseline, with the frozen manifest, ImageNet initialization, training-only augmentation, validation-based model selection and calibration, and a reserved held-out partition. First verify the GPU, software versions, pretrained-weight availability and manifest access. Record the resolved configuration and seed. Keep source observations and manifest rows outside GitHub; commit aggregate results and experiment code.

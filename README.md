# CropCare AI

Rice disease recognition under uncertainty, with an emphasis on cross-domain generalisation and resource-constrained inference.

## Research objective

Determine whether sequential acquisition of plant observations improves diagnostic accuracy and selective prediction at a fixed observation budget.

The experimental protocol compares single-image classification, fixed multi-observation inference and adaptive observation selection. Evaluation covers macro-F1, per-class recall, calibration error, risk–coverage curves, acquisition cost and inference latency. Sequential evaluation uses linked observations of the same plant, subject to data availability.

## Implementation

The training subsystem is based on a shared MobileNetV2 encoder with disease classification, rice variety classification and plant-age regression.

| Module | Function |
| --- | --- |
| `model.py` | Feature extraction and multi-task prediction |
| `train.py` | Dataset splitting, optimisation, temperature scaling and held-out evaluation |
| `dataset_audit.py` | Metadata validation, image integrity and exact duplicate detection |
| `tests/test_dataset_audit.py` | Dataset preflight fixture |
| `tests/smoke_train.py` | Training, evaluation, prediction export and checkpoint reload |

See [architecture A01](docs/architecture.md) for the system design and research programme.

## Data

The initial benchmark is [Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification/data). Obtain the dataset separately under its applicable terms.

Expected directory structure:

```text
CropCare_AI_2/
  data/
    train.csv
    train_images/
      <label>/
        <image_id>
```

Dataset verification proceeds through metadata inspection, image integrity checks, duplicate analysis and split validation. The first CSV has been downloaded; audit results are pending.

## Reproduction

```sh
cd CropCare_AI_2
python -m pip install -r requirements.txt
python dataset_audit.py data --out dataset_audit.json
python -m pytest tests/test_dataset_audit.py
```

For the synthetic integration check, use `PYTHONPATH=. python tests/smoke_train.py` on POSIX systems, or set the equivalent environment variable on Windows.

Dependency ranges are provisional; record the resolved environment for each experiment.

## Verification

| Check | Result | Scope |
| --- | --- | --- |
| Backend test suite | 7 passed | Recovered local Checkpoint 05 |
| Training integration | Passed | 120 synthetic RGB images, ten classes, one epoch |
| Evaluation and checkpoint reload | Passed | Synthetic integration fixture |

The empirical research phase will report measurements on audited labelled data. The next engineering milestone is completion of the application source import and dataset preflight.

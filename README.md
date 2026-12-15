# CropCare AI

Rice disease recognition under uncertainty, with an emphasis on cross-domain generalisation and resource-constrained inference.

## Research

The primary objective is to determine whether sequential acquisition of plant observations improves diagnostic accuracy and selective prediction at a fixed observation budget.

The experimental protocol compares single-image classification against fixed and adaptive multi-observation inference. Evaluation will include macro-F1, per-class recall, calibration error, risk–coverage curves, acquisition cost and inference latency. Sequential experiments require linked observations of the same plant; their feasibility remains dependent on dataset availability.

## Implementation

The repository currently contains a partial import of the Checkpoint 05 implementation.

| Module | Description |
| --- | --- |
| `model.py` | MobileNetV2 encoder with disease, variety and age prediction heads |
| `dataset_audit.py` | Metadata validation, image integrity checks and exact duplicate detection |
| `tests/test_dataset_audit.py` | Synthetic dataset preflight test |

The application, training pipeline and experimental notebook have yet to be imported. See [architecture A01](docs/architecture.md) for system design and the development roadmap.

## Data

The initial benchmark is [Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification/data). Data are obtained separately under the applicable terms and are not distributed with this repository.

Expected directory layout:

```text
CropCare_AI_2/
  data/
    train.csv
    train_images/
      <label>/
        <image_id>
```

The metadata CSV has been downloaded but not audited. Image availability remains unverified. Exact duplicate detection does not establish independence between plants, farms or acquisition sites.

## Dataset preflight

```sh
cd CropCare_AI_2
python -m pip install -r requirements.txt
python dataset_audit.py data --out dataset_audit.json
python -m pytest tests/test_dataset_audit.py
```

Dependency ranges are provisional. Record the resolved environment before running training experiments.

## Validation status

Seven backend tests passed in the recovered local checkpoint, as recorded in the project history. The GitHub import has not undergone equivalent end-to-end verification or continuous integration. No new training results, model weights or independent field-validation results are available.

Development is currently at the source audit and baseline recovery stage.

# CropCareAI

Adaptive, uncertainty-aware rice disease diagnosis through computer vision and information-theoretic reasoning.

## Current status

Milestone 02/18 — engineering audit and baseline import (2026-12-15).

- Architecture A01 and [research roadmap](docs/architecture.md) committed.
- Recovered Checkpoint 05: model, dataset preflight, dependency list, ignore rules and dataset fixture test imported under `CropCare_AI_2/`. Full original application, training script, assets and remaining tests still await import.
- Local recovered full archive: seven backend tests passed. This is not a GitHub CI result or a model accuracy measurement.
- Paddy Doctor CSV reported downloaded; its contents and associated image files have not yet been audited. No real training run or trained weights available.

## Research focus

Compare visual classifiers, calibration, selective prediction, cross-dataset generalisation and computational efficiency. Investigate sequential evidence fusion and cost-aware observation selection where suitable linked same-plant data are available.

## Dataset and reproduction

The baseline preflight expects a local `data/train.csv` and `data/train_images/<label>/<image_id>` layout. Obtain data under the applicable terms. Do not commit dataset files, private records, credentials or model weights. Exact-byte duplicate checks alone cannot establish plant/farm-level independence.

From `CropCare_AI_2/`, install the dependencies in a suitable Python environment and run `python dataset_audit.py data --out dataset_audit.json` once the images are available. A successful preflight is necessary but not sufficient for leakage-resistant evaluation.

See the architecture roadmap for milestones and experimental acceptance criteria.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/rice-dark.svg">
  <img alt="CropCare AI. A botanical drawing of a rice plant beside two schematic views of a rice leaf." src="docs/figures/rice-light.svg" width="880">
</picture>

# CropCare AI

What should a rice disease classifier do when one photograph isn't enough?

CropCare investigates whether a second photograph can help resolve an uncertain diagnosis, and when it is better to stop and leave a case unresolved. The problem is not just classifying a leaf correctly; it is deciding how much evidence is enough.

[Research notes](docs/README.md) · [Methods](docs/mathematical_methodology_RD03.md) · [Experiments](docs/experimental_results_RD04.md) · [Application](docs/application_source_sync_AP04.md)

## Experiments

Four model configurations were trained and evaluated on the Paddy Doctor benchmark. The dataset contains 10,333 images. To reduce leakage, visually similar images were grouped before splitting them into training (7,207), validation (1,556) and test (1,570) sets.

| Model | Validation accuracy | Macro-F1 |
| --- | ---: | ---: |
| MobileNetV2 | 94.73% | 94.24% |
| MobileNetV2, multi-task | 95.18% | 94.71% |
| EfficientNetV2-S, multi-task | 96.27% | 96.32% |
| DINOv2, frozen features | 72.94% | 68.68% |

Results above are from selected seed-42 validation checkpoints. DINOv2 uses a different training protocol.

On the reserved test set, the two multi-task models correctly classified 1,496 and 1,513 of 1,570 images respectively. EfficientNetV2-S improved macro-F1 by 1.12 percentage points (95% group-bootstrap interval: 0.13–2.16), but its accepted predictions were less accurate at the fixed confidence threshold.

The external results were considerably worse. On an exploratory RiceLeafBD cohort, with provisional folder labels and all ten output classes retained, accuracy fell to 11.61% and 19.11%, below the 35.04% majority-label baseline. A model that performs well on its original dataset is not necessarily reliable on unfamiliar photographs.

[Dataset audit](docs/dataset_audit_DA04_3.md) · [Repeated seeds](docs/replication_V04_final_verification.md) · [Test results](docs/final_evaluation_V05E_verified.md) · [External results](docs/external_exploratory_results_EX03.md)

## A second observation

The proposed sequential method considers three choices: report a prediction, request another photograph, or defer. It uses the expected value of additional evidence against the cost of collecting it.

The mathematical framework and simulations are complete enough to study these decisions. Testing whether the method actually helps on real plants requires photographs with verified specimen identities. The current datasets do not establish those links. This is the main open research question, not a demonstrated result.

A second external dataset, BanglaRiceLeaf, has been screened for a separate evaluation; the repository records its pre-inference protocol, not results.

[Sequential method](docs/adaptive_sequential_decision_simulation.md) · [Linked-view protocol](docs/adaptive_empirical_protocol.md) · [BanglaRiceLeaf](docs/banglariceleaf_external_protocol_EX04.md)

## Files

| Directory | Contents |
| --- | --- |
| [CropCare_AI_2/](CropCare_AI_2/) | Original training code and data checks |
| [experiments/](experiments/) | Model experiments, replications and evaluation locks |
| [application/ap03/](application/ap03/) | Partial source of the research application |
| [docs/](docs/README.md) | Methods, results, protocols and manuscript notes |

The working manuscript is described in [RD09](docs/manuscript_reconstruction_RD09.md). Model weights, datasets and several recovery packages are kept separately; the application directory is not a complete runnable distribution.

## Reproduction

Obtain [Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification/data) under its applicable terms. Place `train.csv` and the `train_images/<label>/` directories in `CropCare_AI_2/data/`.

```sh
cd CropCare_AI_2
python -m pip install -r requirements.txt
python dataset_audit.py data --out dataset_audit.json
python -m pytest tests/test_dataset_audit.py
```

For the synthetic smoke test, use `PYTHONPATH=. python tests/smoke_train.py` (POSIX; set the equivalent environment variable on Windows). Later experiments require the frozen S01 manifest and their recorded environments. See the [documentation index](docs/README.md) for the audit trail.

CropCare is a research prototype, not a validated field diagnostic system.

<sub>Plate 01 · Oryza sativa · <a href="docs/figures/draw.cjs">Vector drawing source</a></sub>

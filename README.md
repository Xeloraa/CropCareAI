# CropCare AI

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/field-dark.png">
  <img alt="Pixel-art landscape of rice fields, an irrigation channel and distant mountains." src="docs/figures/field-light.png" width="912">
</picture>

CropCare AI is a study of rice disease classification and sequential observation. The original task was to identify a disease from a photograph of a rice leaf. The present work considers a further question: whether an additional photograph can improve a diagnosis when the evidence in the first is insufficient.

The proposed method uses calibrated class probabilities and the expected value of an additional observation to decide whether to classify, request another photograph or defer.

[Methods](docs/mathematical_methodology_RD03.md) · [Research log](docs/research_log.md) · [Experimental records](docs/README.md)

## Experiments

The experiments use 10,333 labelled images from the Paddy Doctor dataset, divided into training, validation and test sets of 7,207, 1,556 and 1,570 images. Visually similar images were grouped before partitioning to reduce leakage.

| Model | Validation accuracy | Macro-F1 |
| --- | ---: | ---: |
| E01 — MobileNetV2 | 94.73% | 94.24% |
| E02 — MobileNetV2, multi-task | 95.18% | 94.71% |
| E03 — EfficientNetV2-S, multi-task | 96.27% | 96.32% |
| E04 — DINOv2, frozen features | 72.94% | 68.68% |

These figures are from the selected seed-42 validation checkpoints. E04 follows a different training protocol. E02 and E03 were also evaluated across three training seeds.

On the reserved test partition, E02 and E03 correctly classified 1,496 and 1,513 of 1,570 images, respectively. The difference in macro-F1 was 1.12 percentage points (95% group-bootstrap interval: 0.13–2.16). E03 gave higher coverage at the fixed confidence threshold, although the accuracy of its accepted predictions and its calibrated negative log-likelihood were worse.

[Partition audit](docs/dataset_audit_DA04_3.md) · [Validation](docs/experimental_results_RD04.md) · [Replication](docs/replication_V04_final_verification.md) · [Test](docs/final_evaluation_V05E_verified.md)

## External evaluation

The two multi-task models were evaluated on an exploratory RiceLeafBD cohort with provisional folder labels. With all ten output classes retained, accuracy was 11.61% for E02 and 19.11% for E03. Both fell below the majority-label baseline of 35.04%.

The discrepancy between the internal and external results remains unresolved. A second external dataset, BanglaRiceLeaf, has been screened; its evaluation protocol is recorded separately.

[External results](docs/external_exploratory_results_EX03.md) · [BanglaRiceLeaf protocol](docs/banglariceleaf_external_protocol_EX04.md)

## Sequential observation

The decision to obtain another observation is formulated as a cost-sensitive problem. At each step, the proposed policy may accept a classification, acquire further evidence or abstain. The cost of acquisition is weighed against the expected reduction in diagnostic loss.

The framework has been studied mathematically and through simulation. Its empirical evaluation requires independently acquired photographs of the same physical specimen. The available datasets do not yet establish the necessary specimen links; consequently, the benefit of sequential acquisition on real plants remains unverified.

[Decision model](docs/adaptive_sequential_decision_simulation.md) · [Empirical protocol](docs/adaptive_empirical_protocol.md)

## Repository

| Directory | Contents |
| --- | --- |
| [CropCare_AI_2/](CropCare_AI_2/) | Original training implementation and data checks |
| [experiments/](experiments/) | Training, replication and evaluation |
| [application/ap03/](application/ap03/) | Research application source (partial) |
| [docs/](docs/README.md) | Derivations, experimental records and manuscript notes |

The manuscript is currently a working draft. See the [manuscript record](docs/manuscript_reconstruction_RD09.md).

## Reproduction

Obtain [Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification/data) separately under its applicable terms. The original implementation expects `train.csv` and `train_images/<label>/` under `CropCare_AI_2/data/`.

```sh
cd CropCare_AI_2
python -m pip install -r requirements.txt
python dataset_audit.py data --out dataset_audit.json
python -m pytest tests/test_dataset_audit.py
```

The original smoke test can be run with `PYTHONPATH=. python tests/smoke_train.py` on POSIX systems (set the equivalent environment variable on Windows). Later experiments require the frozen S01 manifest, retained evaluation artifacts and the recorded software environments. Datasets and weights are not included. The application source here is not yet a complete runnable distribution.

Research prototype; not validated for field diagnosis.

<sub>Rice-field illustration · <a href="docs/figures/draw_field.py">Drawing source</a></sub>

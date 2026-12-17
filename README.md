# CropCare AI

Rice disease recognition under uncertainty.

A research project investigating whether additional photographic evidence can improve a diagnosis when an initial rice-leaf image is uncertain. The proposed system can request another observation or defer a prediction rather than always return a disease label.

[Research documentation](docs/README.md) · [Architecture](docs/architecture.md) · [Results](docs/final_evaluation_V05E_verified.md) · [Research log](docs/research_log.md)

## Research question

Can sequential acquisition of plant observations improve diagnostic accuracy and selective prediction at a fixed observation budget?

The protocol compares single-image classification, fixed multi-observation inference and adaptive observation selection. Evaluation includes macro-F1, per-class recall, calibration, risk–coverage, acquisition cost and latency. Empirical sequential evaluation requires verified linked observations of the same physical specimen.

```mermaid
flowchart LR
    A[Initial image] --> B[Calibrated model]
    B --> C{Proposed decision policy}
    C -->|Sufficient evidence| D[Report prediction]
    C -->|More evidence useful| E[Request another observation]
    E --> B
    C -->|Insufficient evidence| F[Defer]
```

*Conceptual workflow, not a claim of field-validated multi-image diagnosis.*

## Evidence at a glance

The frozen Paddy Doctor partition contains 10,333 images in 8,461 similarity groups, with no group crossing the train, validation and test boundaries. Split: 7,207 / 1,556 / 1,570. [Partition audit](docs/dataset_audit_DA04_3.md).

| Experiment | Model | Validation accuracy | Validation macro-F1 |
| --- | --- | ---: | ---: |
| E01 | MobileNetV2, disease only | 94.73% | 94.24% |
| E02 | MobileNetV2, multi-task | 95.18% | 94.71% |
| E03 | EfficientNetV2-S, multi-task | 96.27% | 96.32% |
| E04 | Frozen DINOv2 features | 72.94% | 68.68% |

These are selected seed-42 validation results, not independent test scores. E04 uses a different training protocol. [Validation results and limitations](docs/experimental_results_RD04.md).

On the reserved same-source test set, E02 classified 1,496/1,570 images correctly and E03 classified 1,513/1,570 correctly. The paired macro-F1 difference was +1.12 percentage points (95% group-bootstrap interval +0.13 to +2.16 points). E03 had higher coverage but worse conditional accepted accuracy and calibrated NLL. [Held-out audit](docs/final_evaluation_V05E_verified.md) · [Repeated-seed audit](docs/replication_V04_final_verification.md).

**External generalisation remains a major limitation.** On an exploratory RiceLeafBD cohort with provisional folder labels, full-taxonomy accuracy was 11.61% (E02) and 19.11% (E03), below the 35.04% majority-label baseline. Calibration transfer was not established. [External results](docs/external_exploratory_results_EX03.md).

## Repository guide

| Location | Contents |
| --- | --- |
| [CropCare_AI_2/](CropCare_AI_2/) | Original training subsystem, dataset preflight and smoke tests |
| [experiments/e01/](experiments/e01/) | Disease-only baseline |
| [experiments/e02/](experiments/e02/) | Multi-task MobileNetV2 |
| [experiments/e03/](experiments/e03/) | Multi-task EfficientNetV2-S |
| [experiments/e04/](experiments/e04/) | Frozen-feature comparison |
| [experiments/replication/](experiments/replication/) | Repeated-seed scripts |
| [experiments/final_evaluation/](experiments/final_evaluation/) | Pre-test lock records |
| [application/ap03/](application/ap03/) | Partially synchronised application source |
| [docs/](docs/README.md) | Indexed audits, methods, results, protocols and manuscript history |

## Research status

| Workstream | State supported by repository records |
| --- | --- |
| Dataset integrity | Frozen group-aware S01 partition |
| Model development | Four configurations evaluated; E02/E03 repeated across three seeds |
| Held-out evaluation | Retained numerical evidence verified; fresh image inference not independently repeated |
| External evaluation | Negative exploratory RiceLeafBD findings; BanglaRiceLeaf screened with a pre-inference protocol |
| Adaptive diagnosis | Mathematical framework and simulations; empirical linked-view gate open |
| Application | Research prototype tested locally; remote source incomplete |
| Manuscript | Reconstructed working draft; review and empirical gates open |

See the [linked-view protocol](docs/adaptive_empirical_protocol.md), [BanglaRiceLeaf protocol](docs/banglariceleaf_external_protocol_EX04.md), [application source inventory](docs/application_source_sync_AP04.md) and [manuscript record](docs/manuscript_reconstruction_RD09.md).

## Reproduction

Obtain [Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification/data) separately under its applicable terms. The original subsystem expects:

```text
CropCare_AI_2/
  data/
    train.csv
    train_images/
      <label>/
        <image_id>
```

```sh
cd CropCare_AI_2
python -m pip install -r requirements.txt
python dataset_audit.py data --out dataset_audit.json
python -m pytest tests/test_dataset_audit.py
```

For the synthetic integration check, use `PYTHONPATH=. python tests/smoke_train.py` on POSIX or set the equivalent environment variable on Windows. The recovery record reports seven backend tests passing and a training/evaluation/checkpoint-reload smoke test on 120 synthetic RGB images. These are integration checks, not agricultural performance estimates.

The original preflight is not the complete research reproduction pipeline. Reproduction of the later experiments requires the authorised frozen S01 manifest, recorded environments and external recovery archives. Dependency ranges in the original subsystem are provisional. The application folder alone is not a complete runnable distribution.

## Limitations

Research use only; not a validated field diagnostic system. Same-source image groups do not establish physical specimen identity or unseen-farm generalisation. Sequential acquisition benefit remains unverified on real linked observations. Dataset permissions, authorship and literature review remain open before manuscript submission. Raw datasets and model weights are not distributed here.

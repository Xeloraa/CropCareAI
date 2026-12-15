# Architecture A01 — 2026-12-15

Status: proposed, not a deployed or trained system. Preserve Checkpoint 05 under CropCare_AI_2/ as the initial implementation.

## System boundaries

1. Perception: validate image type, dimensions and quality; preprocessing and optional lesion localisation.
2. Inference: disease-only MobileNetV2 baseline, then matched-protocol comparisons with multi-task MobileNetV2, EfficientNetV2 and DINOv2 or justified alternatives. Candidate models are not automatically ensembled.
3. Evidence: a case contains multiple explicitly linked observations of the same plant, optional context, and acquisition costs. Use calibrated single-image predictions as a baseline; learn or validate fusion without assuming repeated observations are independent.
4. Uncertainty: calibration fitted only on validation data; entropy, selective risk/coverage and unfamiliar-input detection. Entropy alone is not a detector of out-of-distribution inputs.
5. Decision policy: predict a supported label, request an observation, or abstain. Choose an observation by expected entropy reduction minus a cost penalty, subject to a budget and validated stopping criteria. If suitable paired evidence is unavailable, keep the adaptive policy experimental.
6. Presentation: Burmese/English mobile-first interface; explain uncertainty, reviewed guidance and local consent-based records. No unvalidated field diagnosis or outbreak claim.

## Interface contracts (proposed)

- Observation: case_id, observation_id, modality, acquisition_type, image reference, optional metadata, quality flags.
- Model result: class mapping, logits, probabilities, model version, calibration version, quality/novelty flags.
- Decision: predict | investigate | abstain, reason, evidence used, next requested observation if applicable.
- Experiment record: dataset provenance, split manifest/hash, code revision, environment, seed, hyperparameters, metrics and limitations.

## Evaluation

Use a locked test set, common class mapping, independent plant/farm grouping wherever available, exact and near-duplicate checks, and documented external data. Compare accuracy, macro-F1, per-class recall, calibration error, risk versus coverage, observation effort and latency. Compare single-image, fixed multi-image and adaptive acquisition under matched observation budgets; report uncertainty intervals and failures. No empirical results have been established yet.

## Milestones

- [x] 01 Recover baseline
- [ ] 02 Audit source, dependencies and tests
- [ ] 03 Acquire authorized datasets
- [ ] 04 Data audit and leakage-resistant splits
- [ ] 05 GPU environment and smoke tests
- [ ] 06 Train MobileNetV2 baseline
- [ ] 07 Baseline held-out evaluation
- [ ] 08 Single-task vs multi-task learning
- [ ] 09 Architecture comparison
- [ ] 10 Calibration, abstention and adaptive evidence acquisition
- [ ] 11 Distribution shift, robustness and external validation
- [ ] 12 Efficiency and compression
- [ ] 13 App integration
- [ ] 14 End-to-end and usability testing
- [ ] 15 Mathematical learning and independent reproduction
- [ ] 16 Research report
- [ ] 17 Portfolio and interview preparation
- [ ] 18 Final audit and cumulative release

## Dependencies

Keep the recovered FastAPI, SQLite, PyTorch and torchvision baseline. Introduce other dependencies only when an experiment requires them. Pin a reproducible environment before real training.

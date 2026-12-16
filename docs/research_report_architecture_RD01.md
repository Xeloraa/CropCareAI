# RD01 — Research report architecture (working outline)

Date: 2026-12-16. Status: evidence-based working outline, not a completed paper. Proposed title: **CropCare AI V2: calibrated rice disease screening and sequential evidence acquisition under uncertainty**.

## Research question and claims

How can a resource-conscious rice disease screening system represent uncertainty and decide when further observations are worthwhile? Separate three questions: (Q1) comparative classification and calibration performance; (Q2) whether additional metadata improves screening at comparable coverage and effort; (Q3) whether sequential acquisition reduces expected decision loss given reliable observation models. Q1 and Q2 have exploratory validation evidence; Q3 has mathematical/synthetic evidence and an empirical protocol, with field evaluation pending. Do not infer physical plant identity from image similarity groups. Use established methods with citations; describe the project's implementation and experiments as the contribution, not the invention of Bayesian inference, temperature scaling or dynamic programming.

## Section architecture

| Section | Intended contents | Primary records | Readiness |
|---|---|---|---|
| 1 Introduction | Agricultural context, uncertainty, resource constraints, precise questions | A01, AD03 | Context/literature citations still to verify |
| 2 Data and provenance | Paddy Doctor source, 10,407 records, 74 redundant copies, similarity graph, S01 partitions | DA01–DA04 | Dataset audit recorded; licence/provenance review open |
| 3 Perception | E01 disease baseline, E02 multi-task, E03 EfficientNetV2-S, E04 frozen DINOv2; losses and matched settings | E01–E04 training/configs | Exploratory comparisons ready; V04 pending |
| 4 Statistical evaluation | Macro-F1, calibration, coverage, group bootstrap, training variability | E01.3–E03.2, V03–V05 | Validation results ready; seed variability and test pending |
| 5 Sequential metadata acquisition | Smoothed likelihood, information gain, tempered fusion, cross-fitting | AD01, AD02 | Negative/limited result ready |
| 6 Sequential decision theory | Observation channels, posterior, loss, finite horizon recursion | AD04–AD05 | Mathematical and synthetic evidence ready |
| 7 Robustness and empirical protocol | Joint dependence/noise, admission requirements, locked comparative protocol | AD03, AD07, AD08 | Synthetic evidence ready; empirical linked views pending |
| 8 Engineering integration | Digest-bound model loading, abstention, latency and browser workflows | AP01–AP04 | Local tests/benchmark ready; repository/device checks pending |
| 9 Independent evaluation | Fixed checkpoint holdout and external dataset | V05, EX01/EX01B | Reserved results; no numerical placeholder |
| 10 Discussion/conclusion | Tradeoffs, negative results, limitations and evidence-specific conclusions | All above | Final conclusions after review |
| Appendices | Reproducibility registry, derivations, configs, data review, tests | Research log, V05 inventory, RD01 mathematics | Expand during writing |

## Claim-to-evidence ledger

- S01 contains 10,333 retained images in 8,461 similarity groups; splits 7,207/1,556/1,570, groups 5,923/1,269/1,269. Fresh manifest inspection reproduced counts and recorded SHA-256. Similarity isolation is not proof of independent biological samples or sites.
- Original seed-42 E02 and E03 validation scores 95.1799% and 96.2725% accuracy; macro-F1 94.7110% and 96.3215%. Fresh inspection of saved diagnostic reports confirms values. Fresh ID-aligned prediction comparison yields 1,469 both correct, 12 E02 only, 29 E03 only, 46 both wrong. Relative reduction in E02 errors 17/75 = 22.67%.
- V03 recorded 10,000-group bootstrap intervals (percentage points): accuracy [.255910,1.950585], macro-F1 [.475057,2.869740]. RD01 fresh rerun using explicitly sorted group identifiers, default_rng(42), 10,000 draws of 1,269 groups with replacement, paired weighted confusion matrices: accuracy [.258732,1.935966], macro-F1 [.515531,2.851518]. Similar conclusion; original endpoints not exactly reproduced. Group ordering is a possible explanation, not independently established. Preserve both, record exact algorithm/order for future report. These are conditional validation intervals, not independent test confirmation.
- E03 calibration: NLL .179001 to .150402; at .90 confidence accepts 1,450 with 1,428 correct (93.19% coverage, 98.48% accepted accuracy). Validation fit and evaluation reuse the same partition. Confidence is not a guarantee.
- E04 frozen feature probe reaches 72.94% accuracy, 68.68% macro-F1; protocol differs from full fine-tuning. Do not claim all transformers inferior.
- AD01: naive metadata fusion raises E03 coverage but increases accepted errors from 22 to 33. AD02: cross-fitted conservative weights improve overall correctness by two images but not matched-coverage accuracy. No consistent practical benefit established.
- AD05: synthetic base-cost loss .160000 image-only vs .139356 Bellman; same myopic loss in this example; separate synergy counterexample .2000 to .1575. AD07: nominal policy exceeds baseline in seven of nine synthetic scenarios. No real multi-view diagnosis efficacy demonstrated.
- AP02: E02/E03 single-thread CPU median forward 23.49/120.91 ms; parameters 2,250,773/20,204,389. Environment-specific synthetic benchmark, not mobile performance. AP03 tests local browser/API via bridge, not live deployment.
- V04 four new training runs, V05 locked held-out inference, external image overlap audit/scoring, real linked-view evaluation, physical-device testing and full repository sync remain open. Keep pending fields visibly pending.

## Writing rules and evidence quality

Use British English, restrained language, explicit experimental units and denominator. Cite original methods and dataset publications only after bibliography verification. Distinguish recorded operator output, independently checked saved predictions, new inference, synthetic experiment, and planned work. Use conditional statements where evidence is incomplete. No claim of field deployment or novelty without evidence. Record the user's own contribution and assistance transparently; student understanding and authorship review are needed before submission. Never invent final values, independent plant IDs or successful outcomes.

Next: draft methods and verified validation results as separate reviewable sections. Reserve final claims until the corresponding experiments and review are complete.

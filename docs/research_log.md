# Research and engineering log

This log indexes the development of CropCare AI V2. Each entry records the research objective, implementation, evidence, interpretation, and the next engineering decision. Detailed experiment records and commit references form the evidence base for the report and portfolio.

## 2026-12-15

| ID | Activity | Evidence / outcome | Status |
| --- | --- | --- | --- |
| R01 | Historical source recovery | Checkpoint 05 and Experiment 01 notebook retrieved; Checkpoints 01–04 located in the project library. | Recovered baseline |
| A01 | Architecture and research design | Perception, multi-task inference, evidence fusion, calibration, adaptive observation acquisition and agricultural decision support; [architecture](architecture.md), commit 436d9ae. | Proposed architecture |
| G01 | Repository initialization and source import | Private CropCareAI repository; model, audit, training pipeline, dependency specification and initial tests committed. Training commit 179e86c; README update a84d912. | Partial import |
| V01 | Software verification | Local checkpoint history records seven passing backend tests and a synthetic integration test of 120 images, ten classes and one epoch, including evaluation/export/checkpoint reload. Test code commit 11edacf. | Recorded verification; repository equivalence/CI pending |
| DA01 | Metadata audit | 10,407 labelled records, ten categories, ten varieties; class ratio 5.23; ADT45 accounts for 67.2%; see [DA01](dataset_audit_DA01.md), commit ece3d1f. | Recorded |
| K01 | Kaggle input setup | Operator notebook located the official competition training metadata and images, both counting 10,407. | Dataset access confirmed |
| DA02 | Decode and exact duplicate audit | Operator-reported Kaggle output: 10,407 successful decodes, 10,333 distinct SHA-256 hashes, 72 duplicate groups, 74 redundant copies, zero conflicting disease-label groups. See [DA02](dataset_audit_DA02.md), commit 5f325fe. | Recorded |
| DA03 | Perceptual candidate search | 10,333 representatives; 2,829 candidate pairs, 100 cross-label pairs, zero exact-duplicate metadata conflicts. DCT pHash, Hamming threshold 4; see [DA03](dataset_audit_DA03.md), commit 3c788fd. | Recorded |
| DA04.1 | Similarity graph analysis | 10,333 vertices, 2,829 edges, 8,461 components; 931 multi-image components containing 2,803 images; largest 26; 23 mixed-label components. Histogram arithmetic verified. See [DA04.1](dataset_audit_DA04_1.md), commit bfe538d. | Recorded |
| DA04.2 | Group-aware partitioning | Seed 42, 200 allocations; 7,207 training, 1,556 validation, 1,570 test images; all ten classes represented, zero cross-partition candidate edges. Manifest checksum and class totals in [DA04.2](dataset_audit_DA04_2.md), commit fbd8b28. | Provisional split recorded |
| DA04.3 | Candidate review and manifest freeze | Ten-pair visual review; uploaded manifest independently verified: checksum, 10,333 unique IDs, 8,461 components, zero group overlap, matching class totals. S01 frozen. See [DA04.3](dataset_audit_DA04_3.md), commit ddca1b1. | Complete |
| E01.0 | GPU environment configuration | Operator output: Python 3.13.16, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, CUDA available, two Tesla T4 GPUs (14.56 GiB reported per device). | Recorded |
| E01.1 | Training integration preflight | Operator-reported S01 checksum verification, ImageNet V2 initialization, input [32,3,224,224], output [32,10], loss 2.281918525695801; forward/backward and optimizer step passed. | Complete |
| E01.2 | Disease-only baseline | Operator-reported 15 epochs; selected epoch 15, validation accuracy 94.7301%, macro-F1 94.2368%, training loss 0.0411947, validation loss 0.2127929. [Training results](experiment_E01_training.md), commit 2c91a6b. | Training complete |
| E01.3 | Validation diagnostics | Operator-reported checkpoint metrics reproduced; T=1.4619717; NLL 0.212793 to 0.185037; ECE 0.030074 to 0.010707 (validation fit). Scoped load fix 4d5f559. [Calibration results](experiment_E01_calibration.md), commit 89ab7cb. | Aggregate results recorded |
| E01.4 | Class-level and selective prediction review | Uploaded JSON inspected: 1,474/1,556 correct; 82 errors; downy mildew F1 84.04%; calibrated 0.90 threshold accepts 1,345 with 1,329 correct and defers 66/82 errors. [Diagnostics](experiment_E01_diagnostics.md), commit e7fe48e. | Complete |
| E02 | Multi-task comparison | 15 epochs complete; selected epoch 14: accuracy 95.1799%, macro-F1 94.7110%, variety accuracy 97.1722%, age MAE 2.249412 days. [Training results](experiment_E02_training.md), commit ae6a779. | Training complete |
| E02.1 | Validation diagnostics | Operator-reported checkpoint reload: 95.1799% accuracy, 94.7110% macro-F1; T=1.318226; ECE 0.025148 to 0.008234; variety 97.1722% vs majority 68.6375%, age MAE 2.2494 vs median 7.2217 days. [Results](experiment_E02_calibration.md), commit 1f9d0a2. | Aggregate results recorded |
| E02.2 | Class and selective prediction review | Uploaded diagnostics verified: 1481/1556 correct, downy mildew F1 89.89%, blast F1 92.54%; at .90 threshold accepts 1370 with 1349 correct. [Review](experiment_E02_diagnostics.md), commit 01cb641. | Complete |
| E03 | Architecture comparison | 15 epochs complete; epoch 12 selected: 96.2725% accuracy, 96.3215% macro-F1, 99.1645% variety accuracy, age MAE 1.6000 days; 20,204,389 parameters. [Results](experiment_E03_training.md), commit 581427f. | Training complete |
| E03.1 | Validation diagnostics | Reload epoch 12; accuracy and macro-F1 reproduced; T=1.460393; NLL .179001 to .150402; ECE .027619 to .014080; variety macro-F1 .984678. [Results](experiment_E03_calibration.md), commit 5707464. | Aggregate results recorded |
| E03.2 | Class and selective prediction review | Uploaded 75,400-byte diagnostics ZIP passed CRC; logits align with S01 IDs/labels and reproduce reported metrics; .90 threshold accepts 1450 with 1428 correct, defers 36/58 errors. [Review](experiment_E03_diagnostics.md), commit 7d9c82a. | Complete |
| E04 | Frozen DINOv2 representation pilot | 15 epochs complete; epoch 12 selected: accuracy 72.9434%, macro-F1 68.6787%, T=.924219, calibrated ECE .028708, variety accuracy 87.0180%, age MAE 5.2436 days. Frozen linear-head protocol underperforms fine-tuned CNNs. [Results](experiment_E04_results.md), commit 5067eb9. | Pilot and aggregate diagnostics complete |
| R05 | E04 backup and diagnostics | Uploaded archive CRC passed; seven files, 15 history rows; both checkpoint hashes match; saved logits independently reproduce accuracy, F1, NLL and Brier. [Verification](experiment_E04_archive_verification.md), commit a81fa37. Notebook retention unverified. | Backup verified |

| R02 | Checkpoint recovery | Following Kaggle working-directory loss, uploaded local best.pt independently hashed: 9,162,251 bytes; SHA-256 5d3ded00ff838a50befbc5dcf7e37bcf84a9135dd4246559380a2f54e2918f16 exactly matches E01 epoch 15. E02/E03 recovery pending. | E01 recovered |

| R03 | E02 checkpoint regeneration | Seed-42 recovery run completed all 15 epochs. Uploaded CropCare_E02_Backup.zip independently inspected: 8,515,501 bytes, all ZIP CRC checks pass, four required files, 15 history rows, S01 manifest checksum matches. best.pt (9,219,895 bytes) SHA-256 6710d28ce7f7b5481d0c8d039eb4a5cd53d4d1bbe05decbcb706927f1fb609bb exactly matches original E02 diagnostic checkpoint digest. Epoch 14 accuracy 0.9517994858611826 and macro-F1 0.9471096807399363 reproduce original results. Local archive verified; saved notebook output retention unverified. | Backup verified |

| R04 | E03 checkpoint regeneration | Operator-reported recovery run completed 15 epochs; all displayed learning metrics match the original seed-42 run. Epoch 12 selected; accuracy 0.9627249357326478, macro-F1 0.9632149400593937, variety accuracy 0.9916452442159382, age MAE 1.600034080623422 days and disease loss 0.17900071996515546 exactly reproduce original reported values. Runtime and peak memory vary slightly. Regenerated checkpoint SHA-256 reported: 3aa0801e6150328c669865da93953bbf18f13331150842557af95d8742976ef1. Uploaded archive CropCare_E03_Backup.zip (75,766,133 bytes) independently verified: ZIP CRC checks pass; four required files, 15 history rows; best.pt (81,631,507 bytes) SHA-256 exactly matches regenerated digest; epoch 12 metrics match. Local download verified; saved notebook output retention unverified. | Backup verified |

| V02 | Cross-artifact and validation identity audit | Fresh local inspection: E01–E04 checkpoint hashes match records; E02–E04 ZIP CRC passes; E04 logits IDs and labels exactly align with S01 validation manifest; independently recomputed metrics match. E03 full diagnostics archive pending. [Audit](validation_identity_audit.md), commit 019851d. | Complete |

| V03 | Paired E02/E03 statistical comparison | Verified saved logits and S01 identity; paired group bootstrap (1269 groups, 10,000 draws, seed 42). E03 accuracy gain +1.093 pp (95% interval +0.256 to +1.951), macro-F1 +1.611 pp (+0.475 to +2.870). Validation-only, selected checkpoints. [Results](paired_validation_comparison.md), commit ff952ec. | Complete |

| V04 | Repeated-seed protocol | Predeclared E02/E03 seeds 42, 43, 44; four additional runs, preserve original training settings and validation selection; report all seeds and descriptive variability. Separate outputs and integrated backup/diagnostics scripts prepared. [Protocol](repeated_seed_protocol.md), commit 6a4ebdf. | Design complete; execution pending |

| AD01 | Offline adaptive metadata pilot | Executed on aligned E02/E03 validation logits and train-only joint age/variety likelihoods. E03 adaptive coverage 95.31% vs 93.19%, accepted accuracy 97.77% vs 98.48%, NLL worsens. Reject naive fusion for deployment; linked-photo data remains unresolved. [Results](adaptive_metadata_pilot.md), commit d542f4d. | Exploratory pilot complete |

| AD02 | Cross-fitted tempered metadata fusion | Five group folds, fit temperature and likelihood weight outside evaluation fold. Both models gain two correct classifications, but matched-coverage accuracy unchanged and NLL/AURC worsen versus image-only. No consistent utility gain. [Results](adaptive_tempered_fusion.md), commit b13dc8e. | Exploratory experiment complete |

| AD03 | Linked-observation dataset audit | BanglaRiceLeaf repeat capture documented but identity mapping/access unresolved; Paddy Doctor RGB/IR pairing unverified; RiceLeafBD v1 CC BY 4.0 external candidate. Fresh S01 schema audit confirms no specimen ID. Admission requirements defined. [Audit](adaptive_linked_observation_audit.md), commit 6be9b6e. | Audit complete; acquisition gate open |

| AD04–AD05 | Sequential decision model and synthetic policy verification | Exact finite-horizon enumeration; six policies, four cost scales, 112 assertion checks passed. Bellman loss .139356 vs image-only .160000 at base costs; separate two-observation example proves myopic stopping can miss joint value. Synthetic only; AD06 empirical gate open. [Report](adaptive_sequential_decision_simulation.md), commit 1615950. | Formulation and synthetic verification complete |

| AD07 | Synthetic robustness | Nine scenarios, exact enumeration with shared-latent mixture and marginal noise. Nominal policy exceeds image-only loss in seven scenarios; conservative policy stops throughout. 509 counted assertions passed. Real linked-view evaluation remains gated. [Report](adaptive_robustness.md), commit 779bad3. | Synthetic robustness complete |

| AD08 | Linked-view admission validator and empirical protocol | Local implementation, 18/18 synthetic unit tests pass; S01 correctly fails linked-view schema. Structural checks do not certify identity or licensing. Proposed locked-policy evaluation and paired specimen-level analysis. [Protocol](adaptive_empirical_protocol.md), commit d827b8c. | Validator and protocol complete; empirical data pending |

| AP01 | Calibrated model application integration | Existing FastAPI/UI recovered; digest-bound E02/E03 ZIP loading, strict checkpoint reconstruction, temperature scaling and abstention. Local CPU tests 15/15, including both trained checkpoints via API. Source ZIP delivered in conversation, repository merge and browser tests pending. [Record](application_integration_AP01.md), commit 5ca7941. | Local integration tested |

| AP02 | CPU efficiency benchmark | Actual E02/E03 checkpoints, four CPU/thread configurations with 30 timed pairs each. Single-thread forward median 23.49 vs 120.91 ms; parameters 2.251M vs 20.204M. Local synthetic inputs, not mobile benchmark. [Results](application_cpu_benchmark_AP02.md), commit 354bbe2. | Local benchmark complete |

| AP03 | Browser verification | Chromium via actual FastAPI TestClient bridge; E02/E03 workflows and missing-model check pass; 15 regression tests pass. Stale response and invalid upload fixes; source archive retained. Direct HTTP and device tests pending. [Report](application_browser_verification_AP03.md), commit 99ee280. | Local browser verification complete |

| AP04 | Source preservation and repository synchronisation | 50-file source snapshot, SHA-256/Git blob manifest; seven exact application files committed and read back; 43 remaining preserved locally. Dry-run/copy/conflict tests passed. [Report](application_source_sync_AP04.md), commit 9395ae3. | Partial repository sync; complete local snapshot |

| EX01 | External validation preparation | RiceLeafBD v1 licence and taxonomy confirmed; DNS blocks acquisition. Local evaluator, overlap screening and review gate implemented; 9/9 unit tests pass. Actual external scoring pending. [Report](external_evaluation_EX01.md), commit f1d3217. | Protocol and software ready; source files pending |

| V05 | Final evaluation protocol and evidence inventory | 21 retained artifacts inventoried; four original checkpoint hashes match; E02/E03/E04 saved validation predictions rechecked. Fixed seed-42 final comparison, paired group bootstrap and unapproved pre-test lock. Ten local tests passed; no reserved-image inference. [Protocol](final_evaluation_protocol_V05.md), commit 175213a. | Prepared; replications and approval pending |

| RD01 | Report architecture and mathematical derivation inventory | Ten report sections, evidence-specific claim ledger, 24 study modules. Fresh manifest/diagnostics check and paired sorted-group bootstrap rerun confirm positive intervals with slightly different endpoints. [Report outline](research_report_architecture_RD01.md), commit cb2bf84; [Mathematics inventory](mathematical_derivation_inventory_RD01.md), commit c0cc81a. | Outline and study plan complete; final evidence pending |

| RD02 | Literature and bibliography verification | 15 scholarly works indexed, source-specific claim boundaries recorded; Kaggle competition data licence subject to rules, release permissions unresolved. Cost-sensitive feature acquisition established prior work. [Register](literature_register_RD02.md), commit b815efa. | Targeted bibliography complete; full-text and licence review pending |

| RD03 | Mathematical methodology | Working chapter derived from DA04 and actual E01–E04 training scripts, diagnostic procedures, V03/RD01 and AD01–AD08 records; equations, protocol distinctions and evidence boundaries documented. [Methods](mathematical_methodology_RD03.md), commit a4c3253. | Draft complete; methods and student review pending |

| RD04 | Results chapter and scientific figures | Fresh ID-aligned E02–E04 metric checks; seven figures from retained artifacts in PNG/SVG, reproducible script and numerical table. No test inference. [Results](experimental_results_RD04.md), commit afe9309. | Working results draft complete; independent evaluation pending |

| RD05 | Scientific discussion and limitations | Source-grounded working discussion; algebraic metadata cost sensitivity from recorded accepted/error/query counts, not new inference; threats to validity and prioritised empirical gates documented. [Discussion](scientific_discussion_RD05.md), commit 02b49c5. | Draft complete; independent results and student review pending |

| RD06 | Interim manuscript assembly | 11-page compiled and rendered LaTeX manuscript with seven figures, 15 references and evidence appendix; PDF/source package hashes recorded. No new inference or completed independent evaluation. [Assembly](interim_manuscript_RD06.md), commit 7f8701a. | Draft assembly complete; empirical and student review gates open |

| V04A | Replication execution readiness | Original seed-42 archives verified; four new runs missing. Kaggle preflight and archive audit utility prepared, eight local tests pass. GPU/data access required; no test approval. [Readiness](replication_readiness_V04A.md), commit 24aafa8. | Operator GPU preflight pending |

| V04 E02/43 | Replication archive verification | Uploaded six-entry archive CRC and checkpoint digest match; V04A verifies all three available runs with zero errors, aligned validation logits reproduce metrics. E02/43 F1 .953057, accepted accuracy 1352/1370. [Verification](replication_E02_seed43_verification.md), commit 262925a. | Verified; three runs pending |

| V04 final | Six-run archive audit | All six archives verified by retained V04A collector; zero errors/missing; E03 mean F1 .964154 vs E02 .950295. [Final audit](replication_V04_final_verification.md), commit 8e74830. | Complete; V05 locked |

| V05A–B | Pre-test readiness and candidate decision | Six archive hashes and CRCs rechecked, ten evaluator tests passed, saved-validation rehearsal and 10,000 group bootstrap draws completed. E03 proposed primary, E02 efficient alternative; unapproved draft lock rejects execution. [Review](final_evaluation_readiness_V05AB.md), commit da4e562. | Review/attestation required; no test inference |

| V05C | Approval and execution handoff | Operator authorised proceeding; record review found no prior reserved test evaluation. Approved lock committed; four archive digests, original checkpoints, exact evaluator sources and ten tests rechecked. Single-cell launcher prepared. [Handoff](final_evaluation_execution_V05C.md), commit 7d7675c. | Approved; GPU inference pending |

| V05D–E | Held-out evaluation and recovery audit | Successful console and recovery JSON exactly agree; saved logits match S01; all disease and auxiliary metrics plus 10,000 paired group bootstrap draws reproduced. E03 minus E02 macro-F1 +1.124 pp (95% interval +0.130 to +2.164). [Audit](final_evaluation_V05E_verified.md), commit f45f694. | Complete; external and linked-view gates open |

| RD07 | Verified results integration | V04/V05 numerical inputs checked; three new reproducible figures and held-out summary. | Complete |
| RD08 | Manuscript revision | 13-page LaTeX working draft, 10 figures, 15 existing references, rendered and reviewed. [Record](manuscript_update_RD07_RD08.md), commit f24a711. | Draft complete; empirical and student review gates open |

| RD09 | Manuscript reconstruction | Four-paper editorial comparison, conventional academic structure, six new vector figures, verified evidence retained; RD08 immutable. [Record](manuscript_reconstruction_RD09.md), commit a83cb5b. | Working manuscript reconstructed; empirical and student review gates open |

| EX01C–EX02A | External decoder compatibility and descriptive case-mix reference | Source dimensions checked, 11 tests passed; existing held-out logits standardised to four-class target prevalence without tuning. [Record](external_preparation_EX01C_EX02A_AD09.md), commit 232b4c7. | External images required |
| AD09 | Linked-view acquisition review | Repeat-view source documented, physical linkage and acquisition labels unverified; no empirical scores. | Metadata required |

| EX01D–E | External image admission audit | Re-upload CRC passed; conflicting exact labels and catalogue mismatch documented; 1,451 unique images fully decoded, 21 near-match pairs, 1,387 provisional singleton candidates. [Audit](external_full_decode_EX01E.md), commit 95fcef9. | Annotation and S01 overlap gate open |

| EX01F | Cross-source overlap | 14,993,183 fingerprint comparisons, zero exact/near matches; annotation gate still open. | Complete screening |
| EX03 | Exploratory external evaluation | Approved frozen folder-labelled cohort, 1,387 images, both original checkpoints evaluated. Accuracy .1161/.1911, substantial failure to transfer; results and logits audited. [Results](external_exploratory_results_EX03.md), commit 207379e. | Exploratory complete; strict annotation and linked-view gates open |

## Evidence retention

Retain experiment configuration, code revision, dataset provenance, split manifests, environment details, raw aggregate output, metrics, plots and interpretation. Record decisions and revisions chronologically. Keep source datasets and sensitive observations in the authorised computing environment. Preserve the distinction between operator-reported results, historical verification, fresh repository verification and planned experiments.

## Report and portfolio cross-reference

- Research motivation and architecture: A01.
- Data provenance, distributions and quality: DA01–DA04.
- Implementation and reproducibility: R01, G01, V01, K01.
- Subsequent experiments: model comparisons, calibration, robustness, adaptive observation acquisition, efficiency and application integration.

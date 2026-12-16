# AD01 — Offline sequential metadata acquisition pilot

Executed locally 2026-12-16 using S01 manifest (SHA-256 404fc56edd73486ebbc66860e0ba9bae1c533f40c56903ad4ce6ed99ed2c4bf4), E02 and E03 diagnostic ZIPs. CRC passed; 1556 unique validation IDs and labels aligned to manifest for both. No GPU, new inference, test evaluation or user action. Exploratory analysis; not a preregistered confirmatory experiment.

Method: fit a joint table P(variety, age bin | disease) on 7207 training examples, add one count per cell; age boundaries 51,61,71 days. Start with temperature-scaled disease probabilities; for confidence <.90, simulate asking an oracle for recorded variety or age bin. Compare fixed variety-first, age-first, random-first (default_rng(42+i)), and adaptive maximum expected Shannon entropy reduction. Update with marginal likelihood of first answer and conditional likelihood of second given first; stop at .90 or after two questions. Equal unit question costs. Assumption: metadata independent of image conditional on class; this is doubtful since CNNs also predict these attributes. Query answers are recorded ground truth, not predicted auxiliary values. Metadata is not a second photo.

| Model/policy | Accuracy % | Macro-F1 % | Coverage % | Accepted accuracy % | Mean queries | NLL |
|---|---:|---:|---:|---:|---:|---:|
| E02 image |95.1799|94.7110|88.0463|98.4672|0|.171522|
| E02 variety |94.2802|93.3200|90.8740|97.8784|.223650|.200640|
| E02 age |94.2802|93.3200|90.6812|98.0865|.225578|.194573|
| E02 random |94.2802|93.3200|90.9383|97.8799|.221722|.199271|
| E02 adaptive |94.2802|93.3200|90.8740|97.8076|.222365|.200577|
| E03 image |96.2725|96.3215|93.1877|98.4828|0|.150402|
| E03 variety |96.0154|96.0320|95.2442|97.7733|.121465|.165946|
| E03 age |96.0154|96.0320|94.9229|98.1043|.124036|.155656|
| E03 random |96.0154|96.0320|95.1799|97.9068|.122108|.162757|
| E03 adaptive |96.0154|96.0320|95.3085|97.7748|.119537|.165919|

E03 adaptive queries 106 images, chooses variety first 77 times and age first 29 times, asks a second question 80 times (186 questions total). 1483 accepted, 1450 correct, versus image-only 1450 accepted, 1428 correct. Net +33 accepted, +22 correct accepted, +11 incorrect accepted. E02 adaptive 1414 accepted/1383 correct vs 1370/1349. Adaptive policy does not demonstrate improvement in overall accuracy, NLL, conditional accuracy or clear superiority over fixed/random policies. Increased coverage is accompanied by increased accepted error; do not deploy this naive fusion rule. Next: model conditional incremental evidence with training-only/out-of-fold predictions and separate calibration; evaluate matched coverage/risk and query cost, require real linked observations for photo experiment. Data provenance: original Paddy Doctor page https://paddydoc.github.io/dataset/ describes simultaneous RGB and infrared capture and age/variety collection; pair identifiers/access/license not verified. BanglaRiceLeaf paper DOI landing https://www.sciencedirect.com/science/article/pii/S2352340926005986 describes 4152 images and repeated same-leaf photography in indexed full text; actual physical-leaf IDs not established. Neither is admitted as a linked-view benchmark yet. Current manifest has no physical plant ID. Similarity groups cannot substitute.

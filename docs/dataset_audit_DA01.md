# DA01 — Paddy Doctor metadata audit

Date: 2026-12-15

## Inputs and procedure

Read the supplied `train.csv` and `sample_submission.csv` with pandas. Inspect the ZIP member names using Python's zipfile module and verify CRCs with `ZipFile.testzip()`. Compute class and variety frequencies, age summaries, missing values, duplicate rows and duplicate identifiers. Compare the unique test archive filenames with the submission identifiers and the labelled training identifiers.

## Metadata integrity

| Statistic | Value |
|---|---:|
| Labelled records | 10,407 |
| Classification categories | 10 |
| Rice varieties | 10 |
| Missing values across four columns | 0 |
| Duplicate complete records | 0 |
| Duplicate training image identifiers | 0 |
| Test archive entries | 3,469 |
| Unique submission identifiers | 3,469 |
| Symmetric difference, archive vs submission IDs | 0 |
| Training/test identifier intersection | 0 |
| Blank submission labels | 3,469 |
| ZIP CRC failures | 0 |

Columns: image_id, label, variety, age.

## Class frequencies

| Class | Count |
|---|---:|
| normal | 1764 |
| blast | 1738 |
| hispa | 1594 |
| dead_heart | 1442 |
| tungro | 1088 |
| brown_spot | 965 |
| downy_mildew | 620 |
| bacterial_leaf_blight | 479 |
| bacterial_leaf_streak | 380 |
| bacterial_panicle_blight | 337 |

Maximum/minimum class frequency ratio: 5.2344.

## Variety frequencies

| Variety | Count |
|---|---:|
| ADT45 | 6992 |
| KarnatakaPonni | 988 |
| Ponni | 657 |
| AtchayaPonni | 461 |
| Zonal | 399 |
| AndraPonni | 377 |
| Onthanel | 351 |
| IR20 | 114 |
| RR | 36 |
| Surya | 32 |

ADT45 accounts for 67.19% of the labelled records. The 10 × 10 variety–class contingency table contains 41 empty cells. Descriptive Cramer's V, computed as sqrt(chi-square / (N × min(r-1,c-1))), is 0.2749. This motivates subgroup evaluation and comparison of visual-only and multi-task models.

## Age

Mean 64.04; sample standard deviation 8.96; minimum 45; first quartile 60; median 67; third quartile 70; maximum 82. Age units follow dataset documentation (days); the supplied CSV contains no unit field.

## Experimental implications

Use macro-F1 and per-class recall alongside accuracy. Compare unweighted loss with class-weighted loss or balanced sampling using validation data. Assess performance by variety where sample size permits; record subgroup support. Preserve the competition test images for prediction and submission-format verification. Internal held-out evaluation requires labelled training images.

## Next verification

Acquire `train_images.zip` under applicable dataset terms and match image paths to metadata. Check decoding, exact hashes and near-duplicate groups before finalising partitions. Plant/farm grouping requires suitable identifiers or documented proxies. DA01 covers metadata and archive CRC integrity; pixel-level integrity, split independence and model accuracy are subsequent stages.

Aggregate statistics only are retained in this repository.

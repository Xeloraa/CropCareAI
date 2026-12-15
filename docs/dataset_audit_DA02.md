# DA02 — Training image integrity

Date: 2026-12-15  
Environment: Kaggle, official Paddy Doctor competition input  
Evidence: notebook output supplied by project operator.

## Results

| Metric | Value |
|---|---:|
| Metadata records | 10407 |
| Successfully decoded | 10407 |
| Unique SHA-256 digests | 10333 |
| Duplicate groups | 72 |
| Redundant copies | 74 |
| Duplicate groups with conflicting disease labels | 0 |
| Decode errors | 0 |
| 480 x 640 images | 10403 |
| 640 x 480 images | 4 |

Redundant copies account for 0.7111% of records. DA02 computes SHA-256 on original file bytes and fully decodes each image with Pillow. The reported disease-label agreement supports subsequent duplicate consolidation, contingent on checking variety and age agreement. These results are transcribed from the operator's notebook output; independent rerun is pending.

## Next experiment

DA03 evaluates perceptual near-duplicate candidates using 64-bit DCT hashes and Hamming distance. Candidate review and group-aware partitioning precede model training. Preserve source data and use aggregate reports for repository documentation.

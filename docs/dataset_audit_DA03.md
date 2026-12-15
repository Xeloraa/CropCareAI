# DA03 — Perceptual image similarity

Date: 2026-12-15
Environment: Kaggle, official Paddy Doctor competition input
Evidence: operator-supplied notebook output.

## Method

Select one representative per SHA-256 group (DA02), apply EXIF orientation, convert to grayscale and resample to 32 x 32. Compute the orthonormal two-dimensional DCT, retain the low-frequency 8 x 8 block, threshold coefficients against the median excluding DC and set the DC bit to zero. Use five disjoint bands of widths 13, 13, 13, 13 and 12 for retrieval and exact Hamming distance verification at threshold 4. By the pigeonhole principle, any two 64-bit hashes differing in at most four positions share at least one of the five bands. Check variety and age agreement within exact-byte duplicate groups.

## Results

| Metric | Value |
| --- | ---: |
| Representatives analysed | 10333 |
| Candidate pairs | 2829 |
| Cross-label candidate pairs | 100 |
| Exact-duplicate metadata conflicts | 0 |
| Hamming distance 0 | 141 |
| Hamming distance 2 | 824 |
| Hamming distance 4 | 1864 |

Cross-label candidates account for 3.53% of candidate pairs. Candidate pairs describe hash similarity, with image-level duplicate confirmation requiring visual review. Multiple edges may share a vertex. Zero exact-duplicate metadata conflicts supports representative selection for the original SHA-256 groups.

## DA04 preparation

Construct a graph over exact-byte representatives with edges for DA03 candidates. Compute connected components and inspect component sizes, mixed-label groups and visually similar examples. Use conservative candidate grouping for partition constraints, retaining disease labels and documenting the effect on class balance. Grouping is a leakage-control proxy; plant/site-level independence requires corresponding acquisition metadata. The final training pipeline must consume the resulting frozen split rather than recreate random image-level partitions.

Aggregate statistics only are retained in the repository.

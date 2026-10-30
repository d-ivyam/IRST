# Appendix tables (from saved results; nothing recomputed)

## Test split (128 images, 160 targets) and grouped 5-fold CV

| method | Pd | Fa (x1e-6) | IoU | nIoU |
|---|---|---|---|---|
| baseline, test (local contrast 15x15, thr 25, val-chosen) | 0.9125 | 4884.3 | 0.086 | 0.425 |
| final pipeline, test (cutoff 0.8) | 0.8313 [0.749, 0.905] | 72.5 [26.3, 129.5] | 0.517 | 0.598 |
| final pipeline, grouped 5-fold CV on train+val, mean ± std over folds (**upper bound, hyperparameters chosen on val**) | 0.941 ± 0.010 | 149 ± 130 | n/a (not saved) | 0.633 ± 0.026 |

Brackets: 95% bootstrap interval over test images (10,000 resamples, `outputs/metrics/bootstrap_ci.csv`). Intervals were saved only for the final pipeline's Pd and Fa; no bootstrap was saved for the baseline or for IoU/nIoU, so those cells have none. CV IoU was not saved (`outputs/metrics/cv_results.csv`).

## Matched-Pd comparison on test (Fa x1e-6, interpolated at Pd)

| Pd | baseline Fa | final Fa | baseline/final | CV pooled baseline / final (upper bound) |
|---|---|---|---|---|
| 0.95 | 7393 [3255, 14488] | 520 [57, 1007] | 14.2 [6.7, 100.5]x; P(ratio >= 10x) 0.82 counting unreached Pd 0.95 as failure | 4452 / 166 |
| 0.90 | 4256 [2087, 7929] | 109 [27, 493] | 39.1 [10.2, 146.5]x | 2702 / 22 |

Matched Pd is selected using test labels: a curve comparison, not a deployable setting.

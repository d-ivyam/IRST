# Verification re-run after deleting Misc_111 (2026-11-24)

Frozen pipeline (`outputs/final_config.json`, `src/models/`, cutoff 0.8). Nothing tuned, retrained
or edited. Everything was recomputed from the images and written only to `outputs/rerun_2026-11-24/`.
Logs are in `logs/` and scripts in `scripts/`.

| metric | previously reported | new value | changed? |
|---|---|---|---|
| usable image/mask pairs | 426 | 426 (no size mismatches) | no |
| split train / val / test (seed 42) | 213 / 85 / 128 | 213 / 85 / 128, identical membership | no |
| targets val / test | 110 / 160 | 110 / 160 | no |
| tests | 104 passed | 104 passed (4.49 s) | no |
| test baseline (thr 25) Pd | 0.9125 (146/160) | 0.9125 (146/160) | no |
| test baseline Fa (x1e-6) | 4,884.3 | 4,884.3 | no |
| test baseline IoU / nIoU | 0.086 / 0.425 | 0.086 / 0.425 | no |
| test final (cutoff 0.8) Pd | 0.8313 (133/160) [0.749, 0.905] | 0.8313 (133/160) [0.7485, 0.9054] | no |
| test final Fa (x1e-6) | 72.5 [26.3, 129.5] | 72.5 [26.31, 129.5] | no |
| test final IoU / nIoU | 0.517 / 0.598 | 0.517 / 0.598 | no |
| matched Pd 0.90: baseline Fa vs final Fa | 4,256 vs 109 | 4,256.3 vs 108.7 | no |
| matched Pd 0.90: ratio | 39.1x [10.2, 146.5] | 39.15x [10.25, 146.5] | no |
| matched Pd 0.95: baseline Fa vs final Fa | 7,393 vs 520 | 7,393.1 vs 519.6 | no |
| matched Pd 0.95: ratio | 14.2x [6.7, 100.5] | 14.23x [6.70, 100.5] | no |
| matched Pd 0.95: P(ratio >= 10x) | 0.82 | 0.8188 | no |
| val Pd (cutoff 0.8) | 0.964 [0.925, 0.991] | 0.9636 (106/110) [0.9245, 0.9914] | no |
| val Fa (cutoff 0.8) | 27.3 (interval 7.4-52.5 in bootstrap_ci.csv) | 27.3 [7.35, 52.49] | no |
| CV Pd / Fa / nIoU | 0.941 ± 0.010 / 149 ± 130 / 0.633 ± 0.026 | **not run**: `cross_validate_grouped.py` retrains the GBM and CNN in every fold | not checked |
| similarity median, val / test | 0.77 / 0.73 | 0.7728 / 0.7302 | no |
| timing, full pipeline (val mean, single process) | ~218 ms/image | 164.7 ms/image (p95 719.8) | **yes (-53 ms, -24%)** |
| timing, trees alone (candidates + features + GBM) | ~46 ms/image | 41.8 ms/image | **yes (-4 ms, -9%)** |

Timing breakdown now: candidates 5.3 ms, features + GBM 36.5 ms, patches + CNN 122.9 ms. Earlier:
9.5 / 54.7 / 153.8 ms for ~218, and 7.4 / 38.7 / 136.2 ms in the run that gave the ~46 ms figure.

Value-level check:
- Per-image counts (val 85, test 128), the 401-cutoff val and test sweeps and the 15-threshold
  test baseline sweep are identical to the stored files: 0 differing values.
- Every bootstrap interval bound is identical. The only differences are in the `point` column,
  where the earlier script hard-coded reference values rounded to 4 decimals, and in note
  wording.

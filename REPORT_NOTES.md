# Report notes: single-frame IRST small-target detection on SIRST (CPU only)

## Headline result (held-out test split, run once)

At the val-chosen cutoff 0.8, test Pd = 0.831 (133/160) and Fa = 72.5e-6, versus val Pd 0.964
and Fa 27.3e-6. At matched Pd the pipeline still beats the baseline (Fa at Pd 0.95: 520 vs
7393, 14.2x; at Pd 0.90: 109 vs 4256). The val-selected cutoff did not transfer.

- **Relative criterion met:** at matched Pd the pipeline is 14.2x better (Pd 0.95).
- **Absolute goal narrowly missed:** Fa <= ~480 at Pd >= 0.95 was the target; test gives 520.
- **Operating point did not hold:** at the fixed val cutoff, test Pd is 0.831, not >= 0.95.
- **Expected performance:** grouped 5-fold CV on train+val puts held-out Pd at cutoff 0.8 at
  0.941 +/- 0.010 (see "Robustness analysis").

Below, numbers are on the SIRST **validation** split (85 images, 110 targets) unless marked.
Thresholds, cutoffs, filters and model settings were all chosen on val, so val numbers are
optimistic. Every step and decision is logged in `RESULTS.md`.

## Setup

- Dataset: SIRST, 426 image/mask pairs (Misc_111 excluded: image/mask size mismatch; masks
  never resized). Fixed split by image (seed 42): train 213 / val 85 / test 128.
- Metrics: **Pd** = fraction of GT targets with a predicted component centroid within 3 px of
  the target centroid (one-to-one greedy matching). **Fa** = false-alarm pixels / all pixels
  (x1e-6), where false-alarm pixels are the pixels of unmatched predicted components. IoU is
  pooled over pixels; nIoU = mean per-image IoU. Pd_overlap (any overlap) is a lenient diagnostic.
- Headline: Fa linearly interpolated at Pd = 0.95 / 0.90 / 0.85 along each method's
  Pd-vs-Fa sweep (>= 12 operating points; lowest-Fa crossing), plus best nIoU.
- Goal: at Pd >= 0.95, Fa <= ~480e-6 (10x below the baseline at threshold 25: Pd 0.964,
  Fa 4789 on val).

## Summary table (val)

| method | Fa@Pd0.95 | Fa@Pd0.90 | Fa@Pd0.85 | best nIoU |
|---|---|---|---|---|
| baseline: local contrast (pixel - 15x15 mean) | 4446.6 | 2383.1 | 1500.1 | 0.508 |
| normalized contrast (15x15 std) | 4241.8 | 930.5 | 640.1 | 0.317 |
| ring contrast 15/5, normalized | 3844.9 | 398.8 | 175.3 | 0.418 |
| ring difference 15/5, gray levels | 4907.2 | 2972.5 | 1531.4 | 0.507 |
| multi-scale ring (9/3, 15/5, 21/7) | 2500.6 | 196.2 | 66.1 | 0.510 |
| white top-hat 5 | not reached | 4175.9 | 2395.7 | 0.471 |
| white top-hat 9 | 17041.6 | 3483.0 | 1700.2 | 0.543 |
| white top-hat 15 | 12433.7 | 8397.6 | 4308.6 | 0.482 |
| multi-scale + area filter (min 8, max 50) | 1398.4 | 135.9 | 65.5 | 0.553 |
| multi-scale + area filter (max 50 only) | 2324.1 | 191.6 | 66.1 | 0.510 |
| multi-scale candidates + gradient boosting (GBM) | 160.2 | 9.5 | 3.4 | 0.631 |
| multi-scale candidates + tiny CNN (patch only) | 484.9 | 131.2 | 4.2 | 0.605 |
| multi-scale candidates + mean(GBM, CNN) | 88.6 | 8.8 | 8.3 | 0.634 |
| multi-scale candidates + CNN with handcrafted features | 17.9 | 10.2 | 9.3 | 0.656 |
| multi-scale candidates + mean(GBM, CNN with features) (**final**) | 22.6 | **5.8** | **5.5** | **0.665** |

"not reached": the sweep never reaches Pd 0.95.

Published deep models (ACM, ALCNet, DNANet) are cited from their papers as reported on their
own SIRST splits. They were not re-run here (no GPU), and their numbers are not directly
comparable to this split.

## Ablation (val)

Candidate stages are cumulative. The area filter and the learned rejectors are alternative
second stages on the same multi-scale candidates (the learned rejectors use sigma 2.0
candidates without the area filter).

| stage | Fa@Pd0.95 | Fa@Pd0.90 | best nIoU |
|---|---|---|---|
| baseline (local contrast, 15x15) | 4446.6 | 2383.1 | 0.508 |
| + ring contrast (15/5, sigma) | 3844.9 | 398.8 | 0.418 |
| + multi-scale (9/3, 15/5, 21/7) | 2500.6 | 196.2 | 0.510 |
| + area filter (min 8, max 50)* | 1398.4 | 135.9 | 0.553 |
| + gradient boosting (instead of area filter) | 160.2 | 9.5 | 0.631 |
| + tiny CNN (instead of GBM) | 484.9 | 131.2 | 0.605 |
| + GBM and CNN averaged | 88.6 | 8.8 | 0.634 |
| + CNN with handcrafted features | 17.9 | 10.2 | 0.656 |
| + GBM and CNN-with-features averaged (final) | 22.6 | 5.8 | 0.665 |

\* chosen on val; on train it never reaches Pd 0.95 (it deletes tiny targets), see below.

## Final configuration

`outputs/final_config.json` (written by `finalize.py`):
- **Candidates**: multi-scale normalized ring contrast. At each scale (outer, inner) =
  (9,3), (15,5), (21,7), contrast = (pixel - ring mean) / max(ring std, 2.0), where the ring is
  the outer window minus the inner block. Take the pixelwise max over scales, threshold at
  sigma 2.0, then 8-connected components.
- **Rejector**: mean of two probabilities per component:
  - GBM: numpy histogram gradient boosting on 23 handcrafted features
    (`src/models/gbm_multiscale_ring.json`, 144 trees, depth 3);
  - CNN: tiny numpy CNN on the 32x32 normalized patch, with the same 23 features joined at the
    dense layer (`src/models/tiny_cnn_features.npz`, 6,801 parameters).
- **Cutoff 0.80**, chosen on val as the lowest Fa with Pd >= 0.96 (one target of margin above
  0.95), middle of the tied range 0.79-0.805.
- **Val operating point**: Pd 0.964 (106/110), Pd_overlap 0.991, **Fa 27.3e-6**, IoU 0.587,
  nIoU 0.659. This is the same Pd as the baseline at threshold 25, with **175x lower Fa**
  (4789 -> 27.3). On the interpolated headline, Fa@0.95 is 22.6 vs 4447 (~197x).
- **CPU time per image** (single process, val mean): candidates 9.5 ms + features/GBM 54.7 ms +
  patches/CNN 153.8 ms = **~218 ms**. The GBM-only variant (Fa@0.95 160) needs ~46 ms/image.

Test: run `python final_test.py` once. It prints the operating point at the val cutoff, the
Pd-vs-Fa sweep and the baseline on the same split.

## Robustness analysis

Why did the val-chosen cutoff not transfer, and how stable is the pipeline? Details in `RESULTS.md`
("Post-test analysis, full instructions"). Nothing below changed the final configuration, models or
pipeline; no test labels were used for tuning.

### Similarity to train (near-duplicate check)

Nearest-train normalized cross-correlation of 64x64 grayscale thumbnails
(`outputs/diagnostics/similarity_val_test.csv`, `outputs/figures/similarity_hist.png`):

| split | mean | median | p10 | p90 | > 0.95 | > 0.90 |
|---|---|---|---|---|---|---|
| train (vs other train) | 0.714 | 0.738 | 0.483 | 0.920 | 3.3% | 16.9% |
| val | 0.746 | 0.773 | 0.521 | 0.922 | 3.5% | 17.6% |
| test | 0.708 | 0.730 | 0.439 | 0.934 | 4.7% | 17.2% |

Frozen pipeline at cutoff 0.8, images split at the combined val+test median similarity (0.752):

| split | half | targets | Pd | Fa |
|---|---|---|---|---|
| val | high similarity | 67 | 0.955 | 22.2 |
| val | low similarity | 43 | 0.977 | 34.2 |
| test | high similarity | 82 | 0.756 | 78.0 |
| test | low similarity | 78 | 0.910 | 67.8 |

Val and test are equally similar to train, and in both splits the high-similarity half does
worse, not better. **Similarity to train does not explain the gap.** Six of the 27 test misses
come from one image (Misc_284, 7 targets).

### Grouped 5-fold cross-validation on train+val (298 images, 372 targets)

Near-duplicate groups (NCC >= 0.90) are kept within one fold. In each fold, the GBM and the
CNN-with-features are retrained with the final procedure (no epoch reduction) on the fold's
training images, with an inner group split for early stopping and cutoff selection. Fa is x1e-6.

| held-out metric | mean +/- std over 5 folds | pooled over held-out folds | val | test |
|---|---|---|---|---|
| Pd at fixed cutoff 0.8 | **0.941 +/- 0.010** | 0.941 (350/372) | 0.964 | 0.831 |
| Fa at fixed cutoff 0.8 | 149 +/- 130 | 150 | 27.3 | 72.5 |
| cutoff chosen on fold training images (Pd >= 0.96 rule) | 0.779 +/- 0.174 (0.545-0.960) | | 0.80 | |
| Pd at the fold-chosen cutoff | 0.960 +/- 0.027 | 0.960 | | |
| Fa at the fold-chosen cutoff | 332 +/- 406 | 345 | | |
| Fa at Pd 0.95 (pipeline / baseline) | 277 +/- 184 / 4704 +/- 1777 | 166 / 4452 (27x) | 22.6 / 4447 | 520 / 7393 (14.2x) |
| Fa at Pd 0.90 (pipeline / baseline) | 49 +/- 48 / 2662 +/- 954 | 22 / 2702 (121x) | 5.8 / 2383 | 109 / 4256 (39x) |
| Fa at Pd 0.85 (pipeline / baseline) | 6.9 +/- 6.4 / 1690 +/- 591 | 5.9 / 1816 (308x) | 5.5 / 1500 | |

### Cutoff stability

From the held-out fold sweeps (`outputs/figures/cv_cutoff_robustness.png`):
- **Mean held-out Pd >= 0.95** holds for cutoffs 0-0.77; mean Fa over that range is 775, and 166
  at its upper end.
- **Mean held-out Pd >= 0.90** holds for cutoffs 0-0.96; mean Fa over that range is 641, and 22
  at its upper end.
- The final cutoff 0.8 sits just past the 0.95 range: held-out mean Pd there is 0.941.
- Cutoffs chosen on ~70-image inner splits range from 0.545 to 0.96, so a single small split is
  not enough to place the cutoff.

### What explains the val-to-test gap

1. **Not leakage or near-duplicates.** Val and test are equally similar to train, and
   similarity does not predict performance.
2. **Part of it is val selection.** The cutoff, CNN epoch, tree count and ensemble choice were
   all picked on val. Cross-validation puts the expected held-out Pd at cutoff 0.8 at 0.941, about
   2 points below the val 0.964.
3. **Most of it is the test split itself.** Test Pd 0.831 is about 11 points below the CV
   expectation and below every fold (0.932-0.958). Binomial noise for 160 targets is about
   +/-0.02, so this is not chance alone. The candidate stage transfers (test candidates reach
   Pd 0.975), but true test targets score lower in the rejector. The misses cluster in a few
   multi-target scenes (Misc_284 alone: 6 of 27). The baseline also finds test harder (thr 25:
   Pd 0.913 vs 0.964 on val; Fa@0.95 7393 vs 4447).
4. **The fixed cutoff is the fragile part. The ranking is not.** At matched Pd the pipeline beats
   the baseline in every fold and on test (14.2x at Pd 0.95; 27x pooled in CV). The cutoff, though,
   sits where Pd starts to fall, so the operating point moves a lot between splits.

Recommendation (not applied, because test is spent): choose the cutoff on pooled out-of-fold
scores over train+val (about 0.75 here, mean Pd 0.95), report Pd/Fa as CV mean +/- std, and
quote the test figures as a single draw from that distribution.

## What worked

1. **Ring background.** Leaving the central 5x5 block out of the background mean/std means a
   target can no longer inflate its own std. That was the failure of plain normalized contrast;
   fixing it raised nIoU from 0.317 to 0.418 and gave 6x lower Fa than the baseline at Pd 0.90.
2. **Multi-scale max over three ring sizes.** Another 2x at Pd 0.90, and nIoU back to 0.510,
   because each target size gets a ring that fits it.
3. **Learned false-alarm rejection on low-threshold candidates.** This is the main gain. The
   GBM alone cuts Fa@0.95 16x relative to the multi-scale candidates. Its most-used features:
   - number of candidates in the image
   - contrast / local std
   - peak minus ring mean
   - distance to border
   - peak intensity
   - rank of the candidate's peak score within its image
4. **CNN + features, averaged with the GBM.** The patch-only CNN is weaker than the GBM (it has
   no image context). Giving it the handcrafted features makes it the strongest single model.
   Averaging it with the GBM gives the smoothest, most stable Pd-vs-Fa curve.

## What did not work

- **Normalized contrast with a full window** (window 15, std floor 2). Better than the baseline
  at Pd 0.80-0.92, but no better at Pd >= 0.95, and much lower nIoU, because the target sits
  inside its own std window.
- **Gray-level ring difference** (no std normalization): same as the baseline.
- **White top-hat** (5/9/15): worse than the baseline at every Pd. Top-hat 9 does give the best
  mask shape of the hand-crafted methods (nIoU 0.543).
- **Hand area filter.** The val-optimal min area (8 px) does not transfer: on train it removes
  small real targets and Pd never reaches 0.95. Only a max-area cap helps a little on both
  splits (-8% val, -13% train). The classifier handles area better.
- **Choosing the cutoff exactly at Pd >= 0.95** puts the operating point on a cliff edge.
  One lost target there drops Pd below 0.95, and run 15's curve shows a single component
  moving Fa by 4x. The final cutoff therefore keeps a one-target margin.

## Blob merging (centroid Pd < overlap Pd)

At low thresholds a target's component merges with nearby clutter. The merged component's
centroid then lies more than 3 px from the target centroid, so the centroid rule counts the
target as missed although it is covered. For the baseline at thresholds 8-14, Pd_overlap is 1.0
while centroid Pd is only 0.95-0.97.

The same effect limits the learned pipeline:
- The sigma-2.0 candidates reach centroid Pd 0.973 (107/110) on val while Pd_overlap is 1.0,
  so 3 targets are lost before the classifier sees them.
- At the final operating point, 3 of the 4 misses are large bright targets (121-210 px). For
  these, fragmentation or merging moves the component centroid.

Blob refinement (splitting components around local maxima, or using the peak instead of the
centroid) is the clear next step. It was in the original plan but not done in this run.

## Breakdown at the final operating point (val)

`breakdown.py` -> `outputs/metrics/breakdown_val.csv`.
- Contrast = target peak minus the mean of a ring 3-6 px around the target; tercile edges are
  65.7 and 105.1 gray levels.
- Groups are small: one target in the <10 px group is 10 percentage points.

| group | targets | Pd (final) | Pd (baseline thr 25) |
|---|---|---|---|
| size <10 px | 10 | 1.000 | 1.000 |
| size 10-30 px | 65 | 0.985 | 0.985 |
| size >30 px | 35 | 0.914 | 0.914 |
| contrast low | 37 | 1.000 | 0.919 |
| contrast mid | 36 | 0.944 | 1.000 |
| contrast high | 37 | 0.946 | 0.973 |
| all | 110 | 0.964 | 0.964 |

The final pipeline detects every low-contrast and every tiny val target. Its misses are large
extended targets, which is the blob-merging/centroid issue above, not a sensitivity issue.

## Limitations

- **Single frame only.** No temporal information (tracking, multi-frame accumulation), which
  real IRST systems use to suppress clutter further.
- **Small dataset.** Val has 110 targets, so 1 target = 0.9 Pd points, and the Pd 0.95/0.96
  operating points depend on one or two targets. Many settings were selected on val, so val
  numbers are optimistic; only the test run is unbiased.
- **No GPU.** No deep segmentation model was trained or retrained. Published ACM/ALCNet/DNANet
  numbers are cited as reported, not re-run, and use different splits.
- **Small library-free implementations.** sklearn, LightGBM and PyTorch were not available, so
  the GBM and CNN are small numpy implementations. They are tested (including a numerical
  gradient check) but simpler than library versions.
- **CNN training not converged.** The CNN-with-features trained the full 60 epochs; its val
  loss was still improving (best at epoch 56), so early stopping never triggered.
- **No generalization test.** NUDT-SIRST and IRSTD-1k were not evaluated, because `data_extra/`
  does not exist.
- **Fa counts whole components.** One large false component near a target counts as many
  false-alarm pixels, so Fa is sensitive to component size.

## Figures and files

- Figures:
  - `outputs/figures/similarity_hist.png`: nearest-train similarity of train/val/test.
  - `outputs/figures/cv_cutoff_robustness.png`: held-out Pd and Fa vs cutoff, per CV fold and mean.
  - `outputs/figures/qualitative/`: post-hoc correct detections, misses by cause, test false
    alarms and Misc_284 (test misses: 23 rejected by classifier, 3 centroid off, 1 matching
    conflict, 0 never a candidate; see RESULTS.md).
  - `outputs/figures/pd_fa_val.png`: Pd vs Fa (log axis), all runs.
  - `outputs/figures/pd_fa_val_key.png`: Pd vs Fa, ablation methods and the final pipeline.
- Robustness tables: `outputs/metrics/cv_results.csv` (per fold), `cv_pooled.csv`,
  `cv_fold_sweeps.csv`, `cv_cutoff_ranges.csv`, `similarity_outcomes.csv`,
  `similarity_distribution.csv`, `outputs/diagnostics/similarity_val_test.csv`.
- Tables: `outputs/metrics/summary_val.csv`, `ablation_val.csv`, `breakdown_val.csv`, and
  `results_NN_<name>_<split>.csv` (one per run).
- Models: `src/models/gbm_multiscale_ring.json`, `src/models/tiny_cnn_features.npz`, plus
  `tiny_cnn.npz` (patch-only CNN, used in the ablation).
- Scripts:
  - `run_sweep.py`: threshold sweeps
  - `tune_area_filter.py`: area filter search
  - `train_gbm.py`: GBM training
  - `train_cnn.py`: CNN training
  - `finalize.py`: final config and cutoff
  - `breakdown.py`: Pd by size and contrast
  - `summarize.py`: running table and figures
  - `ablation.py`: ablation table
  - `final_test.py`: test evaluation (run once)

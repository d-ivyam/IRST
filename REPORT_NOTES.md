# Report notes: single-frame IRST small-target detection on SIRST (CPU only)

Single-frame detection on SIRST, with simulated tracking and stress tests; no real video or
second dataset.

## Headline result (held-out test split, run once)

At the val-chosen cutoff 0.8, test Pd = 0.831 (133/160) and Fa = 72.5e-6, versus val Pd 0.964
and Fa 27.3e-6. At matched Pd the pipeline still beats the baseline (Fa at Pd 0.95: 520 vs
7393, 14.2x; at Pd 0.90: 109 vs 4256). The val-selected cutoff did not transfer.

- **Relative criterion likely met:** at matched Pd (selected using test labels, so a
  curve comparison, not a deployable setting) the pipeline has 14.2x lower Fa at
  Pd 0.95 (95% image-bootstrap interval 6.7x-100x; >=10x in 82% of resamples) and
  39x at Pd 0.90 (10.2x-147x).
- **Absolute goal inconclusive:** Fa 520 at Pd 0.95 (interval 57-1007) is compatible
  with the ~480 goal and with values about twice as high.
- **Operating point did not hold:** at the fixed val cutoff, test Pd is 0.831
  (95% interval 0.749-0.905), not >= 0.95.
- **Cross-validation is an upper bound, not an expectation:** held-out Pd at cutoff
  0.8 is 0.941 +/- 0.010, but the cutoff, epochs, trees and ensemble were chosen on
  val, which lies inside the train+val data. Test is the only unbiased estimate.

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

Test was run once (`final_test.py`); results are in the headline and Robustness sections.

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

### Bootstrap intervals over images (read-only)

10,000 resamples of images with replacement (fixed seeds), frozen pipeline at cutoff 0.8, 95%
percentile intervals (`bootstrap_ci.py`, `outputs/metrics/bootstrap_ci.csv`). Resampling images,
not targets, keeps multi-target scenes such as Misc_284 together. The per-image counts were
recomputed with the frozen pipeline and reproduce the recorded totals exactly; test labels were
used only for these counts.

| split | metric | point | 95% interval |
|---|---|---|---|
| val (85 images) | Pd | 0.964 | 0.925-0.991 |
| val | Fa (x1e-6) | 27.3 | 7.4-52.5 |
| test (128 images) | Pd | 0.831 | 0.749-0.905 |
| test | Fa (x1e-6) | 72.5 | 26.3-129.5 |
| test | pipeline Fa at Pd 0.95 | 520 | 57-1007 (pipeline misses Pd 0.95 in 3.1% of resamples) |
| test | baseline Fa at Pd 0.95 | 7393 | 3255-14488 |
| test | baseline/pipeline Fa ratio at Pd 0.95 | 14.2x | 6.7x-100x (resamples where both reach 0.95) |
| test | same, unreached = failure | 14.2x | P(ratio >= 10x) = 0.82, P(ratio >= 1x) = 0.97 |
| test | baseline/pipeline Fa ratio at Pd 0.90 | 39x | 10.2x-147x |

- **Val and test operating points differ beyond resampling noise.** The intervals do not overlap,
  and the CV upper bound (0.941) lies above the test interval. Resampling images widens the test Pd
  interval to about +/-0.08, wider than a per-target binomial, because misses cluster in a few
  images. This is consistent with test being harder, but that cannot be separated from the
  classifier fitting train/val-like data.
- **"Narrowly missed" is not a meaningful distinction.** Test Fa at Pd 0.95 (520, interval
  57-1007) is statistically compatible with the ~480 goal and with values twice as high.
- **The ratio at Pd 0.95 is uncertain.** The 10x relative criterion holds in 82% of resamples, so
  it is likely but not established at 95%. At Pd 0.90 the 10x gain holds across the interval
  (lower end 10.2x), and the pipeline beats the baseline in every resample.

### What explains the val-to-test gap

1. **Not leakage or near-duplicates.** Val and test are equally similar to train, and
   similarity does not predict performance.
2. **Part of it is val selection.** The cutoff, CNN epoch, tree count and ensemble choice were
   all picked on val. Cross-validation puts the upper-bound held-out Pd at cutoff 0.8 at 0.941, about
   2 points below the val 0.964.
3. **Test is consistent with being a harder split.** Test Pd 0.831 is about 11 points below
   the CV upper bound and below every fold (0.932-0.958). Binomial noise for 160 targets is
   about +/-0.02; the image bootstrap above gives a wider test interval (0.749-0.905), which
   excludes 0.941. The candidate stage transfers (test candidates reach Pd 0.975), but true test
   targets score lower in the rejector.
   - The baseline also degrades on test (thr 25: Pd 0.913 vs 0.964 on val; Fa@0.95 7393 vs 4447).
   - The misses cluster in a few multi-target scenes (Misc_284 alone: 6 of 27).

   This cannot be separated from the classifier fitting train/val-like data better than
   test-like data.
4. **The fixed cutoff is the fragile part. The ranking is not.** At matched Pd the pipeline beats
   the baseline in every fold and on test (14.2x at Pd 0.95; 27x pooled in CV). The cutoff, though,
   sits where Pd starts to fall, so the operating point moves a lot between splits.

Recommendation (not applied, because test is spent): choose the cutoff on pooled out-of-fold
scores over train+val (about 0.75 here, mean Pd 0.95), report Pd/Fa as CV mean +/- std, and
quote the test figures as a single draw from that distribution.

## Simulated tracking

**Everything in this section is SIMULATED: SIRST has no video.** Sequences of 60 frames were
built from inpainted val backgrounds and val targets (`src/synthetic.py`). Each target moves at
constant velocity (0.5/1/2/4 px/frame) with small velocity noise, at contrast alpha 1.0/0.5/0.35;
25% of sequences have a second target. Every frame gets ±1.5 px platform jitter and temporal noise
(sigma 2). There are 8 sequences per cell, 96 in total.

The frozen detector ran on every frame. Its output was tracked with:
- a constant-velocity Kalman filter;
- gating by chi-square 99% plus an 8 px maximum jump;
- Hungarian association;
- 3-of-5 confirmation and deletion after 5 misses.

The cutoffs 0.8, 0.5 and 0.25 were declared in advance (`simulate_tracking.py`).

| cutoff | detector Pd | false det/frame | confirmed-track Pd | false track-frames/frame | false confirmed tracks/seq | sequences tracked |
|---|---|---|---|---|---|---|
| 0.8 | 0.534 | 0.016 | 0.531 | 0.019 | 0.06 | 60% |
| 0.5 | 0.638 | 0.176 | 0.633 | 0.189 | 0.51 | 70% |
| 0.25 | 0.740 | 0.866 | 0.734 | 0.993 | 2.18 | 82% |

**Findings:**
- **When a target is detected, it is tracked well:**
  - confirmed after 3-6 frames;
  - position RMSE about 0.9 px;
  - 0.15-0.23 ID switches per sequence.
- **Temporal confirmation did not reduce false alarms in this simulation.** The remaining false
  detections are persistent clutter, such as cloud edges and bright structures: about 65% recur
  within 5 px in the next frame. A 3-of-5 rule confirms them like targets.
- **The tracker did not raise Pd above the detector's.** Detection is nearly all-or-nothing per
  target-and-background pair, so there are few short gaps for coasting to fill.
- (Without the gate.) **A lower cutoff plus the tracker is not a win.** It covers more target-frames (0.734 vs 0.534),
  but with 0.993 false track-frames per frame: 53x the tracker's own rate at cutoff 0.8 (0.019),
  and 62x the frozen per-frame detector's false detections at 0.8 (0.016).
- **Contrast matters more than speed.** At cutoff 0.5, alpha-1.0 targets are tracked in 75-100% of
  sequences and alpha-0.35 targets in 38-62%.
- **Demo results:**
  - Main demo (speed 2, alpha 0.5): both targets tracked, no ID switch, 4 false confirmed tracks
    on clutter.
  - Fast, dim demo (speed 4, alpha 0.35): only partly tracked. Track Pd 0.69 and 2 ID switches.
- **Clutter rejection needs motion information:** added post hoc as the motion gate below.

Figures:
- `outputs/figures/tracking_summary.png`
- demos `tracking_demo.{mp4,gif}`, `tracking_montage.png`, `tracking_demo_fast_dim.*`,
  `tracking_montage_fast_dim.png`, and the undetected sequence fixed in advance,
  `tracking_demo_k0_undetected.*`.

**Motion gate (post-hoc design change, SIMULATED).** Motivated by the result above, I added an
optional gate: a confirmed track is reported only if it moved more than 2 px over the last 10
frames (minimum declared in advance, not tuned). It was evaluated on new sequence seeds (96
sequences, same speeds/alphas/cutoffs). Results:
- **False track-frames per frame drop about 3x** at every cutoff (0.8: 0.027 -> 0.008; 0.5:
  0.085 -> 0.027; 0.25: 0.63 -> 0.19).
- **Track Pd drops 1-2 points**, mostly at 0.5 px/frame (-4 to -6 points); faster targets lose
  nothing.
- Tracker + gate at cutoff 0.5 gives higher Pd than the per-frame detector at 0.8 at a
  similar false-alarm rate (track Pd 0.586 at 0.027 false track-frames per frame vs 0.477 at
  0.023: about 11 points). At cutoff 0.25 gated false track-frames are still 0.19 per frame,
  so it is not a win there; only three cutoffs were run, so the matching is approximate.

Limitation: this design change was made after seeing the first tracking results, on simulated
sequences with static backgrounds. The 2 px threshold interacts with the simulated jitter
(±1.5 px), and slow targets (< ~0.3 px/frame) would be suppressed. Details:
`RESULTS.md` ("Motion gate"), `outputs/metrics/motion_gate_by_speed.csv`.

*Limitations.*
- **Simulated sequences.** The targets and the motion are simulated, by pasting real val targets
  into inpainted val backgrounds. There are no real sequences, so real target dynamics, sensor
  noise and changing backgrounds are not represented.
- **Easy conditions.** It is mostly a single target, and motion is constant velocity, the model
  the tracker assumes. The backgrounds are static up to jitter, which is the worst case for
  clutter persistence.
- **Fixed settings.** The tracker parameters were fixed a priori with a single 2-seed sanity
  check, and the three cutoffs were declared in advance. Nothing was tuned on the outcomes or on
  test.
- **Demo choice.** The main demo was re-chosen by a stated rule after the sequence fixed in
  advance turned out to be undetected; that sequence is kept and reported.

## Stress tests (simulated)

**Everything in this section is SIMULATED.** The 108 val targets of 150 px or less were inserted
3 times each into inpainted val backgrounds, giving 324 images per setting. One factor was changed
at a time, using the frozen pipeline (`stress_tests.py`, `outputs/metrics/stress_results.csv`).

| SIMULATED setting | Pd @0.8 | Fa @0.8 | Pd @0.5 | candidate Pd | baseline thr 25 Pd / Fa |
|---|---|---|---|---|---|
| original (alpha 1, clean) | 0.846 | 11.4 | 0.883 | 0.954 | 0.889 / 3985 |
| alpha 0.5 / 0.25 | 0.710 / 0.401 | 9.8 / 9.5 | 0.753 / 0.500 | 0.935 / 0.895 | 0.698 / 0.219 |
| noise sigma 4 / 8 | 0.645 / 0.386 | 5.2 / 0.0 | 0.756 / 0.552 | 0.954 / 0.954 | 0.914 / 0.935 |
| blur sigma 1.4 | 0.713 | 10.9 | 0.753 | 0.929 | 0.707 |
| downscale 0.75 / 0.5 | 0.799 / 0.738 | 36.8 / 129.4 | 0.861 / 0.818 | 0.954 / 0.929 | 0.861 / 0.849 |

**Findings:**
- **Contrast:** the pipeline degrades smoothly and more slowly than the baseline (0.401 vs 0.219 at
  alpha 0.25).
- **Noise is the main weakness.**
  - The candidate stage keeps 95% recall at every noise level.
  - The learned rejector, trained on clean SIRST, scores noisy targets low: Pd falls to 0.39 at
    sigma 8.
  - The baseline keeps Pd 0.91-0.94 under noise, at 300-6500x the Fa.
- **Blur and downscaling:** moderate losses. Downscaling raises Fa 3-11x as clutter becomes
  target-sized, but Fa stays far below the baseline's.

Figures: `outputs/figures/stress_alpha.png`, `stress_noise.png`, `stress_blur.png`,
`stress_scale.png`.

*Limitations.*
- **Simulated stress.** The targets are real val targets, but their placement, contrast scaling,
  noise, blur and downscaling are simulated.
- **One target, one factor.** There is one target per image, and the degradations are applied one
  at a time with no combinations.
- **Cutoffs and recall.** Cutoffs 0.8 and 0.5 were declared in advance; nothing was tuned or
  retrained. Pd is relative to the 0.954 recall of the candidate stage on these insertions.

## Failure analysis

This is a post-hoc look at the real val and test results of the frozen pipeline at cutoff 0.8.
Labels were used for diagnosis only; the figures are marked "test, post-hoc diagnostic, not used
for tuning" (`outputs/figures/qualitative/`, `qualitative.py`).

| split | targets | detected | never a candidate | rejected by classifier | centroid off > 3 px (large) | matching conflict | FA components |
|---|---|---|---|---|---|---|---|
| val | 110 | 106 | 0 | 1 | 2 | 1 | 7 |
| test | 160 | 133 | 0 | 23 | 3 | 1 | 23 |

**Findings:**
- **No target is lost at the candidate stage.**
- **Most test misses are classifier rejections**, 14 of them scoring 0.6-0.8. Most are small
  (median 12 px), including six faint 4-10 px targets in Misc_284.
- **Large fragmented targets fail twice.** Three large targets (130-275 px) break into fragments,
  so they are missed, and their fragments make up 34% of the test false-alarm pixels.
- **The remaining false alarms** are compact bright spots on structures such as towers and edges.
- **The stress tests show the same pattern:** the rejector, not the candidate stage, limits Pd for
  faint and noisy targets.

*Limitations.*
- **Post-hoc only.** The analysis was done after the single test run and used test labels for
  diagnosis only. Nothing was tuned on test.
- **Small numbers.** The counts are small (27 test misses) and from a single split.
- **Rule-based causes.** The causes come from fixed rules (centroid within 3 px, overlap). A
  "matching conflict" category was added so that every miss has exactly one cause.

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

# Report notes: single-frame IRST small-target detection on SIRST (CPU only)

All numbers are on the SIRST **validation** split (85 images, 110 targets) unless marked.
Thresholds, cutoffs, filters and model settings were all chosen on val, so val numbers are
optimistic; the held-out test split (128 images) is evaluated once by `final_test.py`.
Day-by-day details and every decision are in `RESULTS.md`.

## Setup

- Dataset: SIRST, 426 image/mask pairs (Misc_111 excluded: image/mask size mismatch; masks
  never resized). Fixed split (seed 42) by image: train 213 / val 85 / test 128.
- Metrics: Pd = fraction of GT targets whose centroid has a predicted component centroid
  within 3 px (one-to-one greedy matching); Fa = false-alarm pixels / all pixels (x1e-6), where
  false-alarm pixels are the pixels of unmatched predicted components; IoU pooled over pixels;
  nIoU = mean per-image IoU. Pd_overlap (any overlap) is a lenient diagnostic.
- Headline: Fa linearly interpolated at Pd = 0.95 / 0.90 / 0.85 along each method's
  Pd-vs-Fa sweep (>= 12 operating points; lowest-Fa crossing), plus best nIoU.
- Goal: at Pd >= 0.95, Fa <= ~480e-6 (10x below the baseline at threshold 25, Fa 4789 on val).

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
| multi-scale candidates + gradient boosting | 160.2 | 9.5 | 3.4 | 0.631 |
| multi-scale candidates + tiny CNN | 484.9 | 131.2 | 4.2 | 0.605 |
| multi-scale candidates + GBM/CNN mean (**final**) | **88.6** | **8.8** | 8.3 | **0.634** |

Published deep models (ACM, ALCNet, DNANet) are cited from their papers as reported on their
own SIRST splits and were not re-run here (no GPU); they are not directly comparable to this
split.

## Ablation (val)

Stages are cumulative; the area filter and the learned rejectors are alternative second stages
on the same multi-scale candidates.

| stage | Fa@Pd0.95 | Fa@Pd0.90 | best nIoU |
|---|---|---|---|
| baseline (local contrast, 15x15) | 4446.6 | 2383.1 | 0.508 |
| + ring contrast (15/5, sigma) | 3844.9 | 398.8 | 0.418 |
| + multi-scale (9/3, 15/5, 21/7) | 2500.6 | 196.2 | 0.510 |
| + area filter (min 8, max 50)* | 1398.4 | 135.9 | 0.553 |
| + gradient boosting (instead of area filter) | 160.2 | 9.5 | 0.631 |
| + tiny CNN (instead of GBM) | 484.9 | 131.2 | 0.605 |
| + GBM and CNN averaged | 88.6 | 8.8 | 0.634 |

\* chosen on val; on train it never reaches Pd 0.95 (deletes tiny targets), see below.

## Final configuration

`outputs/final_config.json`:
- Candidates: multi-scale normalized ring contrast, (outer, inner) = (9,3), (15,5), (21,7),
  min_std 2.0, pixelwise max; threshold sigma 2.0; 8-connected components.
- Rejector: mean of (a) numpy histogram gradient boosting on 23 handcrafted component features
  (`src/models/gbm_multiscale_ring.json`, 144 trees, depth 3) and (b) a tiny numpy CNN on 32x32
  normalized patches (`src/models/tiny_cnn.npz`, 6,577 parameters).
- Keep components with mean probability >= 0.69 (chosen on val as the lowest-Fa cutoff with
  Pd >= 0.95).
- Val operating point: Pd 0.955 (105/110), Pd_overlap 0.982, Fa 92.4e-6, IoU 0.552,
  nIoU 0.619. That is 52x below the baseline's Fa at threshold 25 (4789) and 48x below the
  baseline's interpolated Fa@0.95 (4447).
- CPU time per image (single process, val mean): candidates 7.4 ms + features/GBM 38.7 ms +
  patches/CNN 136.2 ms = ~182 ms. A GBM-only variant (Fa@0.95 160) costs ~46 ms/image.

Test: run `python final_test.py` once (prints the operating point at the val cutoff, the
Pd-vs-Fa sweep, and the baseline on the same split).

## What worked

1. **Ring background.** Excluding the central 5x5 block from the background mean/std stops a
   target from inflating its own std, which was the failure of plain normalized contrast
   (nIoU 0.317 -> 0.418) and gave 6x lower Fa at Pd 0.90 than the baseline.
2. **Multi-scale max** over three ring sizes: another 2x at Pd 0.90 and recovered nIoU (0.510),
   because each target size gets a ring that fits it.
3. **Learned false-alarm rejection** on low-threshold candidates: the main gain. The GBM cuts
   Fa@0.95 16x relative to the multi-scale candidates alone. Most-used features: number of
   candidates in the image, contrast / local std, peak - ring mean, distance to border, peak
   intensity, rank of the candidate's peak score within the image.
4. **Averaging GBM and CNN**: the patch-only CNN is weaker alone (no image context) but makes
   different errors; the average halves Fa@0.95 relative to the GBM.

## What did not work

- **Normalized contrast with a full window** (window 15, std floor 2): better than baseline at
  Pd 0.80-0.92 but no better at Pd >= 0.95, and much lower nIoU, because the target is inside
  its own std window.
- **Gray-level ring difference** (no std normalization): same as the baseline.
- **White top-hat** (5/9/15): worse than the baseline at every Pd, though top-hat 9 gives the
  best mask shape among hand-crafted methods (nIoU 0.543).
- **Hand area filter**: the val-optimal min area (8 px) does not transfer: on train it removes
  small real targets and Pd never reaches 0.95. Only a max-area cap helps a little on both
  splits (-8% val, -13% train). The classifier handles area better.

## Blob merging (centroid Pd < overlap Pd)

At low thresholds the target's component merges with adjacent clutter, so the merged
component's centroid is > 3 px from the target centroid: the target counts as missed by the
centroid rule although it is covered (Pd_overlap 1.0 while centroid Pd is 0.95-0.97 for the
baseline at thresholds 8-14). The same effect caps the learned pipeline: the sigma-2.0
candidates reach centroid Pd 0.973 (107/110) on val while Pd_overlap is 1.0, so 3 targets are
lost before the classifier. Two of the 5 targets missed at the final operating point are large
(194 and 210 px), where fragmentation or merging moves the centroid. Blob refinement (splitting
components around local maxima) was in the original plan but not done in this run.

## Breakdown at the final operating point (val)

`breakdown.py` -> `outputs/metrics/breakdown_val.csv`. Contrast = target peak minus mean of a
3-6 px ring; tercile edges 65.7 and 105.1 gray levels. Small groups: one target in the <10 px
group is 10 percentage points.

| group | targets | Pd (final) | Pd (baseline thr 25) |
|---|---|---|---|
| size <10 px | 10 | 0.900 | 1.000 |
| size 10-30 px | 65 | 0.969 | 0.985 |
| size >30 px | 35 | 0.943 | 0.914 |
| contrast low | 37 | 0.946 | 0.919 |
| contrast mid | 36 | 0.972 | 1.000 |
| contrast high | 37 | 0.946 | 0.973 |
| all | 110 | 0.955 | 0.964 |

The final pipeline gives up ~1 point of Pd against the baseline at threshold 25 in exchange for
52x fewer false-alarm pixels; its misses are spread over sizes and contrasts rather than
concentrated in faint targets.

## Limitations

- Single-frame only: no temporal information (tracking, multi-frame accumulation), which real
  IRST systems use to suppress clutter further.
- Small dataset: 110 val targets, so 1 target = 0.9 Pd points; the Pd 0.95 operating point is
  decided by one or two targets, and selecting several settings on val makes val optimistic.
- No GPU: no deep segmentation model was trained or retrained; published ACM/ALCNet/DNANet
  numbers are cited as reported, not re-run, and use different splits.
- sklearn/LightGBM/PyTorch were not available, so the GBM and CNN are small numpy
  implementations (tested, but simpler than the library versions).
- Generalization to NUDT-SIRST / IRSTD-1k was not evaluated: `data_extra/` does not exist.
- Fa counts whole components; a large false component near a target is a single false alarm of
  many pixels, so Fa is sensitive to component size.

## Figures and files

- `outputs/figures/pd_fa_val.png`: Pd vs Fa (log axis), all runs.
- `outputs/figures/pd_fa_val_key.png`: Pd vs Fa, ablation methods only.
- `outputs/metrics/summary_val.csv`, `ablation_val.csv`, `breakdown_val.csv`,
  `results_NN_<name>_<split>.csv` (one per run).
- Models: `src/models/gbm_multiscale_ring.json`, `src/models/tiny_cnn.npz`.

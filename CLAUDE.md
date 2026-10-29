# IRST-Detection

Project topic: "Advancing Infrared Imaging Search & Track (IRST) Systems for Next-Gen Threat".
Dataset: SIRST (427 pairs, images in data/images, masks in data/masks as <name>_pixels0.png).
Misc_111.png is excluded (image/mask size mismatch; do not resize).
Constraints: no GPU (CPU only), about 1 month total (from late Oct 2026).

## Code layout
- src/detector.py: calculate_local_contrast (image - 15x15 local mean, clipped at 0),
  calculate_normalized_contrast ((image - local mean) / max(local std, min_std), clipped at 0),
  suppress_border, detect_targets
- src/evaluation.py: evaluate_prediction (pixel P/R/F1), iou_counts, pd_fa_counts
  (centroid rule, 3 px, one-to-one matching), pd_overlap_counts (diagnostic)
- evaluate_methods.py: evaluates a method over a parameter sweep, supports --split train|val|test|all
  and --method baseline|norm_contrast (default baseline); each method has its own threshold list
  and results file prefix in the METHODS dict
- make_splits.py: fixed-seed (42) 50/20/30 split written to outputs/splits/{train,val,test}.txt
- tests/: 13 tests (test_metrics.py: 11, test_detector.py: 2), run with `python -m pytest tests -q`
- Older exploration scripts (analyze_components*, diagnose_*, compare/evaluate_component_filters, etc.)
  use pixel-level metrics only.

## Metrics (headline = target-level)
IoU (pooled), nIoU (per-image mean), Pd (centroid within 3 px), Fa (false-alarm pixels / total pixels, x1e-6).
Pixel F1 is misleading for this task (rises with threshold while Pd collapses); do not optimize it.

## Baseline results (all 426 images, before the split)
thr 15: nIoU 0.439, Pd 0.968, Pd_overlap 0.994, Fa 12481e-6
thr 20: nIoU 0.475, Pd 0.966, Pd_overlap 0.981, Fa 7207e-6
thr 40: nIoU 0.358, Pd 0.795, Pd_overlap 0.812, Fa 1383e-6
Findings: candidate stage reaches 100% overlap recall at thr 10; the problem is false alarms.
Centroid Pd < overlap Pd at low thresholds because target blobs merge with clutter.

## Fa target
Goal on val (and finally test): Fa <= ~480e-6 at Pd >= 0.95.
Reference = baseline thr 25 on val: Pd 0.964, Fa ~4,790e-6 (lowest baseline Fa with Pd >= 0.95); 10x cut -> ~480e-6.

## Run log (split by make_splits.py: train 213, val 85, test 128 images; CSVs in outputs/metrics)

### Run 00: baseline (results_00_baseline_{train,val}.csv)
Val:
| thr | IoU    | nIoU   | Pd     | Pd_ovl | Fa(e-6) |
|----:|-------:|-------:|-------:|-------:|--------:|
| 10  | 0.0238 | 0.3219 | 0.9455 | 1.0000 | 22933.4 |
| 15  | 0.0397 | 0.4530 | 0.9636 | 1.0000 | 12737.6 |
| 20  | 0.0581 | 0.5075 | 0.9909 | 1.0000 |  7667.0 |
| 25  | 0.0811 | 0.4875 | 0.9636 | 0.9727 |  4789.2 |
| 30  | 0.1052 | 0.4414 | 0.9182 | 0.9273 |  3073.8 |
| 35  | 0.1345 | 0.4074 | 0.8818 | 0.8909 |  1954.2 |
| 40  | 0.1582 | 0.3571 | 0.8364 | 0.8455 |  1305.5 |
Train: thr 20 nIoU 0.487, Pd 0.962, Fa 6467e-6; thr 25 Pd 0.943, Fa 4078e-6.

### Run 01: norm_contrast (results_01_norm_contrast_{train,val}.csv)
calculate_normalized_contrast, window 15, min_std 2.0; thresholds in sigma units.
Val:
| thr | IoU    | nIoU   | Pd     | Pd_ovl | Fa(e-6) |
|----:|-------:|-------:|-------:|-------:|--------:|
| 1.5 | 0.0313 | 0.1489 | 0.9455 | 0.9909 | 10302.8 |
| 2   | 0.0670 | 0.2601 | 0.9455 | 0.9818 |  2978.7 |
| 2.5 | 0.1020 | 0.3170 | 0.9182 | 0.9455 |  1035.7 |
| 3   | 0.1006 | 0.2768 | 0.8182 | 0.8364 |   449.5 |
| 4   | 0.0586 | 0.1425 | 0.5364 | 0.5364 |    87.2 |
| 5   | 0.0275 | 0.0680 | 0.3545 | 0.3545 |    18.0 |
| 6   | 0.0095 | 0.0304 | 0.1909 | 0.1909 |     3.2 |
| 8   | 0.0000 | 0.0000 | 0.0000 | 0.0000 |     0.2 |
Train: thr 1.5 Pd 0.962, Fa 13043e-6; thr 2 Pd 0.916, Fa 3876e-6; thr 2.5 Pd 0.874, Fa 1244e-6.
Verdict: mixed. On val, thr 2 has ~0.6x baseline-thr-25 Fa but Pd 0.946 (just under 0.95);
on train it is no better than baseline (thr 2: Pd 0.916 vs baseline thr 25: Pd 0.943 at similar Fa).
nIoU much lower (best 0.317 vs 0.508). Does not reach the Fa target.
Likely cause: the target inflates its own window std. Next: ring background excluding the center.

## Rules
- Tune only on train/val. Run --split test once, at the very end.
- One change per run, each saved as its own results_NN_*.csv and compared on val.
- Split by image, never by candidate blob.

## Plan
1. [done] Run make_splits.py, then baseline on train and val.
2. Candidate stage: normalized contrast [done, Run 01], ring background, Top-Hat/median background,
   multi-scale, proper padding instead of border suppression, area-based filter.
3. Blob refinement to reduce target-clutter merging.
4. Hybrid: low-threshold candidates, then a CPU-trained classifier
   (gradient boosting on features first, tiny CNN if time allows).
5. Benchmark against Top-Hat, LCM/MPCM, hand-filtered baseline; cite published
   ACM/ALCNet/DNANet numbers as reported, not re-run.
6. Generalization on NUDT-SIRST and IRSTD-1k without retraining; Pd-Fa ROC; CPU inference time.
Success criterion: Fa <= ~480e-6 at Pd >= 0.95 (10x below baseline thr 25), confirmed once
on the held-out test split (see "Fa target").
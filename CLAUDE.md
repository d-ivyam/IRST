# IRST-Detection

Project topic: "Advancing Infrared Imaging Search & Track (IRST) Systems for Next-Gen Threat".
Dataset: SIRST (427 pairs, images in data/images, masks in data/masks as <name>_pixels0.png).
Misc_111.png is excluded (image/mask size mismatch; do not resize).
Constraints: no GPU (CPU only), about 1 month total (from late Oct 2026).

## Code layout
- src/detector.py: calculate_local_contrast (image - 15x15 local mean, clipped at 0),
  calculate_normalized_contrast ((image - local mean) / max(local std, min_std), clipped at 0),
  calculate_ring_contrast / calculate_ring_difference (ring = outer window minus inner block),
  calculate_multiscale_ring_contrast (max over (9,3),(15,5),(21,7)), calculate_tophat,
  suppress_border, detect_targets
- src/components.py: component-level metrics (equal to src/evaluation; filters/classifiers only
  choose which components to keep); src/curves.py: fa_at_pd (headline), curve_summary
- src/data.py: split loading; the test split is refused unless allow_test=True (final_test.py only)
- src/methods.py: candidate score maps + threshold grids; src/features.py: 23 component features;
  src/gbm.py: numpy histogram gradient boosting; src/tiny_cnn.py: numpy CNN;
  src/rejector.py: candidates + cutoff sweeps; src/pipeline.py: runs outputs/final_config.json
- src/models/: gbm_multiscale_ring.json, tiny_cnn.npz, tiny_cnn_features.npz
- run_sweep.py (threshold sweeps, train/val only), tune_area_filter.py, train_gbm.py,
  train_cnn.py [--features], finalize.py (writes outputs/final_config.json), breakdown.py,
  summarize.py (summary_val.csv + outputs/figures/pd_fa_val*.png), ablation.py,
  final_test.py (TEST, run once manually; `--split val` is a safe dry run)
- src/evaluation.py: evaluate_prediction (pixel P/R/F1), iou_counts, pd_fa_counts
  (centroid rule, 3 px, one-to-one matching), pd_overlap_counts (diagnostic)
- evaluate_methods.py: evaluates a method over a parameter sweep, supports --split train|val|test|all
  and --method baseline|norm_contrast (default baseline); each method has its own threshold list
  and results file prefix in the METHODS dict
- make_splits.py: fixed-seed (42) 50/20/30 split written to outputs/splits/{train,val,test}.txt
- tests/: 104 tests, run with `python -m pytest tests -q`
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

## Final configuration (2026-10-30 autonomous run; details in RESULTS.md, REPORT_NOTES.md)
- Candidates: multi-scale ring contrast (min_std 2.0) > sigma 2.0, 8-connected components.
- Rejector: mean(GBM prob, CNN-with-features prob) >= 0.80 (cutoff = lowest val Fa with
  Pd >= 0.96, a one-target margin; middle of tied range 0.79-0.805).
- Val: Pd 0.964 (106/110), Fa 27.3e-6, IoU 0.587, nIoU 0.659 (baseline thr 25: Pd 0.964, Fa 4789);
  Fa@Pd0.95 interpolated 22.6 vs baseline 4447. ~218 ms/image CPU.
- Headline val table (Fa@0.95 / @0.90 / best nIoU): baseline 4447/2383/0.508; ring 3845/399/0.418;
  multi-scale 2501/196/0.510; + area filter 1398/136/0.553 (does not transfer to train);
  + GBM 160/9.5/0.631; + CNN 485/131/0.605; + CNN-features 17.9/10.2/0.656; final 22.6/5.8/0.665.
- TEST DONE (spent; never rerun or tune on it): at cutoff 0.8 test Pd 0.831 (133/160), Fa 72.5e-6;
  matched Pd vs baseline: Fa@0.95 520 vs 7393 (14.2x), Fa@0.90 109 vs 4256.
- Robustness analysis (RESULTS.md "full instructions"; REPORT_NOTES.md "Robustness analysis"):
  - similarity_diagnostic.py: val/test equally similar to train (median NCC 0.773/0.730); high-similarity
    halves do WORSE (test 0.756 vs 0.910 at cutoff 0.8) -> similarity/leakage does not explain the gap.
  - cross_validate_grouped.py: grouped (NCC >= 0.90) 5-fold CV on train+val, full GBM + CNN-with-features
    retrained per fold. Held-out Pd at cutoff 0.8 = 0.941 +/- 0.010 (closer to val 0.964 than test 0.831);
    fold-chosen cutoffs 0.545-0.960; pooled Fa@Pd0.95 166 vs baseline 4452 (27x), Fa@Pd0.90 22 vs 2702.
  - cutoff_robustness.py: mean held-out Pd >= 0.95 for cutoffs <= 0.77 (Fa 166 there); 0.8 is just past it.
  - Explanation: ~2 pts val selection optimism + a harder test split (misses in a few multi-target scenes,
    Misc_284 = 6 of 27); the ranking transfers, the fixed cutoff is the fragile part.
  - cross_validate.py (GBM-only, ungrouped) is an earlier exploratory version; cite the grouped one.
  - data_extra/ absent: generalization (Task D) not done.
  - bootstrap_ci.py (read-only, 10k image resamples): Pd@0.8 val 0.964 [0.925, 0.991], test 0.831
    [0.749, 0.905]; test Fa@0.95 520 [57, 1007]; ratio@0.95 14.2x [6.7, 100], P(>=10x) 0.82;
    ratio@0.90 39x [10.2, 147]. Per-image counts: outputs/metrics/per_image_final_{val,test}.csv.
- Known weakness: large (>100 px) targets missed by the centroid rule (fragmentation/merging);
  blob refinement (plan step 3) not done. data_extra/ (NUDT-SIRST, IRSTD-1k) not present.
- Environment: sklearn/scipy/torch/LightGBM not installed; do not pip install without asking.

## Simulation stage (2026-10-31; all SIMULATED, frozen pipeline, val images only)
- src/synthetic.py (inpainted val backgrounds, target insertion, noise/blur/downscale);
  src/tracking.py (Kalman CV + Hungarian + 3-of-5, TRACKER config); simulate_tracking.py (resumable,
  cache outputs/cache/tracking/); stress_tests.py (cache outputs/cache/stress/); qualitative.py.
- score_candidates(..., workers=0) = same inference without multiprocessing (identical scores).
- Tracking (96 seqs): track Pd = detector Pd (0.53/0.64/0.74 at cutoffs 0.8/0.5/0.25); false confirmed
  tracks = false detections (persistent clutter gets confirmed). Demos in outputs/figures/tracking_*.
- Stress: Pd@0.8 0.846 clean; alpha 0.25 -> 0.40; noise sigma 8 -> 0.39 (candidates keep 0.95 recall,
  rejector fails on noise); blur 1.4 -> 0.71; downscale 0.5 -> 0.74 (Fa x11).
- Motion gate (post-hoc, TRACKER["motion_gate_px"]=2.0 over 10 frames, default off; motion_gate_eval.py,
  new seed 20261102): false track-frames/frame drop ~3x (0.5 cutoff: 0.085 -> 0.027) for 1-2 pts track Pd
  (worst at 0.5 px/frame); cutoff 0.5 + tracker + gate: track Pd 0.586 vs per-frame detector at 0.8 Pd 0.477, similar FA.
- Failure analysis (real): test misses 23 rejected by classifier, 3 centroid off, 1 conflict, 0 never candidate.

## Rules
- Tune only on train/val. Run --split test once, at the very end.
- One change per run, each saved as its own results_NN_*.csv and compared on val.
- Split by image, never by candidate blob.

## Plan
1. [done] Run make_splits.py, then baseline on train and val.
2. [done] Candidate stage: normalized contrast, ring background, Top-Hat, multi-scale,
   area-based filter. (Not done: median background, padding instead of border suppression.)
3. [not done] Blob refinement to reduce target-clutter merging.
4. [done] Hybrid: low-threshold candidates, then GBM and tiny CNN (numpy).
5. [partly] Benchmark against Top-Hat and hand-filtered baseline (LCM/MPCM not run); cite published
   ACM/ALCNet/DNANet numbers as reported, not re-run.
6. [not done: no data] Generalization on NUDT-SIRST and IRSTD-1k without retraining; Pd-Fa ROC; CPU inference time.
Success criterion: Fa <= ~480e-6 at Pd >= 0.95 (10x below baseline thr 25), confirmed once
on the held-out test split (see "Fa target").
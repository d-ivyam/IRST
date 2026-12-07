"""Verification re-run (2026-11-24) after Misc_111 was deleted from data/images.

Frozen pipeline (outputs/final_config.json, src/models, cutoff 0.8); nothing is
tuned or retrained; no source file is edited. Uses the existing functions with the
same settings as final_test.py / bootstrap_ci.py / similarity_diagnostic.py, but
recomputes everything from the images (no caches) and writes only to
outputs/rerun_2026-11-24/. Test results are for reporting only.

Run from the repository root:
    python outputs/rerun_2026-11-24/scripts/step4_5_eval.py
"""

from pathlib import Path
import csv
import json
import sys
import time

sys.path.insert(0, ".")

import numpy as np

from run_sweep import _image_job
from src.bootstrap import bootstrap_weights, fa_at_pd_per_resample, percentile_interval, pooled_rate
from src.components import image_counts, summarize_counts
from src.curves import curve_summary
from src.data import load_images, load_split
from src.features import candidates, component_features
from src.gbm import HistGBM
from src.methods import GRAY_GRID
from src.pipeline import load_config, score_candidates, signed_log
from src.rejector import MATCH_DISTANCE, cutoff_grid
from src.similarity import ncc_matrix, nearest, thumbnail_vector
from src.tiny_cnn import TinyCNN, extract_patches


OUT = Path("outputs/rerun_2026-11-24")
CONFIG = "outputs/final_config.json"
BASELINE_THRESHOLD = 25
RESAMPLES = 10_000
SEEDS = {"val": 20261030, "test": 20261031}   # as bootstrap_ci.py
KEYS = ("detected", "targets", "fa_pixels", "pixels")
WARMUP = 5


def log(message):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def matrix(per_image, key):
    return np.array([[c[key] for c in counts] for counts in per_image])


def evaluate(split, config, results):
    samples = load_split(split, allow_test=split == "test")
    log(f"{split}: {len(samples)} images; scoring with the frozen pipeline (single process)")
    candidate_sets, scores = score_candidates(samples, config, workers=0)
    cutoffs = np.unique(np.concatenate([cutoff_grid(np.concatenate(scores)), [config["cutoff"]]]))
    log(f"{split}: per-image pipeline sweep over {len(cutoffs)} cutoffs (final_test.py grid)")
    pipe = [[image_counts(c["components"], s >= t, MATCH_DISTANCE) for t in cutoffs]
            for c, s in zip(candidate_sets, scores)]
    log(f"{split}: per-image baseline sweep over {len(GRAY_GRID)} thresholds")
    base = [_image_job(("baseline", image, mask, GRAY_GRID, 1, None)) for _, image, mask in samples]

    ci = list(cutoffs).index(config["cutoff"])
    bi = GRAY_GRID.index(BASELINE_THRESHOLD)
    pipe_rows = [{"method": "final", "threshold": float(t),
                  **summarize_counts([p[i] for p in pipe])} for i, t in enumerate(cutoffs)]
    base_rows = [{"method": "baseline", "threshold": t,
                  **summarize_counts([b[i] for b in base])} for i, t in enumerate(GRAY_GRID)]
    write_csv(pipe_rows, OUT / f"{split}_final_sweep.csv")
    write_csv(base_rows, OUT / f"{split}_baseline_sweep.csv")
    with (OUT / f"per_image_final_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "targets", "detected", "fa_pixels", "pixels"])
        for (name, _, _), p in zip(samples, pipe):
            w.writerow([name] + [p[ci][k] for k in ("targets", "detected", "fa_pixels", "pixels")])

    final_pt, base_pt = pipe_rows[ci], base_rows[bi]
    for label, row in ((f"final @ cutoff {config['cutoff']}", final_pt),
                       (f"baseline @ thr {BASELINE_THRESHOLD}", base_pt)):
        log(f"{split}: {label}: Pd {row['Pd']:.4f} ({row['detected']}/{row['targets']}), "
            f"Fa {row['Fa_x1e6']:.1f}, IoU {row['IoU']:.3f}, nIoU {row['nIoU']:.3f}")
        results[f"{split} {label}"] = {k: row[k] for k in ("Pd", "detected", "targets", "Fa_x1e6", "IoU", "nIoU")}
    fs, bs = curve_summary(pipe_rows), curve_summary(base_rows)
    for pd in ("0.95", "0.90"):
        results[f"{split} matched Pd {pd}"] = {"baseline_Fa": bs[f"Fa@{pd}"], "final_Fa": fs[f"Fa@{pd}"],
                                               "ratio": bs[f"Fa@{pd}"] / fs[f"Fa@{pd}"]}
        log(f"{split}: matched Pd {pd}: baseline Fa {bs[f'Fa@{pd}']:.1f}, final Fa "
            f"{fs[f'Fa@{pd}']:.1f}, ratio {bs[f'Fa@{pd}'] / fs[f'Fa@{pd}']:.2f}x")

    # Bootstrap over images, same procedure and seeds as bootstrap_ci.py.
    w = bootstrap_weights(len(samples), RESAMPLES, SEEDS[split])
    det, tgt = matrix(pipe, "detected"), matrix(pipe, "targets")
    fap, pix = matrix(pipe, "fa_pixels"), matrix(pipe, "pixels")
    rows = []

    def add(metric, point, values, note=""):
        low, high = percentile_interval(values)
        rows.append({"split": split, "metric": metric, "point": point, "ci_low": low, "ci_high": high,
                     "resamples_defined": int(np.isfinite(values).sum()), "resamples": RESAMPLES,
                     "note": note})
        log(f"{split}: {metric}: {point:.4g} 95% CI [{low:.4g}, {high:.4g}] "
            f"({int(np.isfinite(values).sum())}/{RESAMPLES} defined) {note}")

    add("Pd at cutoff 0.8", final_pt["Pd"], pooled_rate(w, det[:, ci], tgt[:, ci]))
    add("Fa (x1e-6) at cutoff 0.8", final_pt["Fa_x1e6"], pooled_rate(w, fap[:, ci], pix[:, ci], 1e6))
    if split == "test":
        bdet, btgt = matrix(base, "detected"), matrix(base, "targets")
        bfap, bpix = matrix(base, "fa_pixels"), matrix(base, "pixels")
        for target in (0.95, 0.90):
            pipe_fa = fa_at_pd_per_resample(pooled_rate(w, det, tgt), pooled_rate(w, fap, pix, 1e6), target)
            base_fa = fa_at_pd_per_resample(pooled_rate(w, bdet, btgt), pooled_rate(w, bfap, bpix, 1e6), target)
            key = f"{target:.2f}"
            point = results[f"test matched Pd {key}"]
            add(f"pipeline Fa@{key}", point["final_Fa"], pipe_fa)
            add(f"baseline Fa@{key}", point["baseline_Fa"], base_fa)
            ratio = base_fa / pipe_fa
            add(f"baseline/pipeline Fa@{key}", point["ratio"], ratio,
                "resamples where both curves reach the Pd")
            conservative = np.where(np.isnan(pipe_fa), 0.0, np.where(np.isnan(base_fa), np.inf, ratio))
            note = (f"P(ratio>=10) {np.mean(conservative >= 10):.4f}; P(ratio>=1) "
                    f"{np.mean(conservative >= 1):.4f}; P(pipeline unreached) {np.mean(np.isnan(pipe_fa)):.4f}")
            low, high = np.percentile(conservative, [2.5, 97.5])
            rows.append({"split": split, "metric": f"baseline/pipeline Fa@{key} (conservative)",
                         "point": point["ratio"], "ci_low": low, "ci_high": high,
                         "resamples_defined": RESAMPLES, "resamples": RESAMPLES, "note": note})
            log(f"{split}: Fa@{key} ratio, unreached counted as failure: {note}")
    return rows


def similarity(results):
    log("similarity: nearest-train NCC of 64x64 thumbnails (as similarity_diagnostic.py)")
    train = load_images("train")
    tv = np.stack([thumbnail_vector(im) for _, im in train])
    for split in ("val", "test"):
        images = load_images(split, allow_test=split == "test")
        v = np.stack([thumbnail_vector(im) for _, im in images])
        _, value = nearest(ncc_matrix(v, tv))
        results[f"similarity median {split}"] = float(np.median(value))
        log(f"similarity: {split} median {np.median(value):.4f} (n {len(value)})")


def timing(config, results):
    """Val, single process, default threading (as the earlier ~218 ms measurement)."""
    gbm, cnn = HistGBM.load(config["gbm_model"]), TinyCNN.load(config["cnn_model"])
    samples = load_split("val")

    def run(image):
        t0 = time.perf_counter()
        scores, comps = candidates(image, None, config["candidate_method"], config["candidate_threshold"])
        t1 = time.perf_counter()
        X = component_features(image, scores, comps)
        p = gbm.predict_proba(X) if len(X) else np.empty(0)
        t2 = time.perf_counter()
        if len(X):
            cnn.predict_proba(extract_patches(image, comps["centroids"]),
                              signed_log(X) if cnn.n_features else None)
        t3 = time.perf_counter()
        return t1 - t0, t2 - t1, t3 - t2

    log(f"timing: warm-up {WARMUP} images, then {len(samples)} val images")
    for _, image, _ in samples[:WARMUP]:
        run(image)
    t = np.array([run(image) for _, image, _ in samples]) * 1000
    out = {"candidates_ms": t[:, 0].mean(), "features_gbm_ms": t[:, 1].mean(),
           "patches_cnn_ms": t[:, 2].mean(), "full_pipeline_ms": t.sum(axis=1).mean(),
           "trees_alone_gbm_only_pipeline_ms": t[:, :2].sum(axis=1).mean(),
           "full_pipeline_p95_ms": float(np.percentile(t.sum(axis=1), 95))}
    results["timing val"] = {k: float(v) for k, v in out.items()}
    log("timing: " + ", ".join(f"{k} {v:.1f}" for k, v in out.items()))


def main():
    config = load_config(CONFIG)
    log(f"config: {config['candidate_method']} > {config['candidate_threshold']}, "
        f"rejector {config['rejector']}, cutoff {config['cutoff']}")
    results, ci_rows = {}, []
    for split in ("val", "test"):
        ci_rows += evaluate(split, config, results)
    write_csv(ci_rows, OUT / "bootstrap_ci.csv")
    similarity(results)
    timing(config, results)
    (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    log(f"saved {OUT}/results.json, bootstrap_ci.csv, *_sweep.csv, per_image_final_*.csv")


if __name__ == "__main__":
    main()

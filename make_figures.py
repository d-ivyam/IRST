"""Read-only reporting for the FROZEN final pipeline (no tuning, nothing changed).

  python make_figures.py figure    qualitative test figure (6 rows x 4 columns)
  python make_figures.py runtime   single-thread CPU timing on the 128 test images
  python make_figures.py appendix  appendix table from saved results only
  python make_figures.py all

Outputs: outputs/qualitative_test.png, outputs/qual_row_<n>.png,
outputs/runtime.json, outputs/appendix_tables.md.
"""

import os

# Single-thread BLAS before numpy is imported (runtime task).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

from pathlib import Path
import argparse
import csv
import json
import platform
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from src.components import extract_components, match_pairs
from src.data import load_split
from src.diagnostics import classify_targets, false_alarm_ids
from src.features import candidates, component_features
from src.gbm import HistGBM
from src.methods import score_map
from src.pipeline import load_config, score_candidates, signed_log
from src.tiny_cnn import TinyCNN, extract_patches


CONFIG = "outputs/final_config.json"
BASELINE_THRESHOLD = 25      # val-chosen baseline setting (CLAUDE.md "Fa target")
SEED = 42
N_RANDOM = 4
WARMUP = 5
FIG_WIDTH_IN, DPI = 10.0, 300  # 3000 px wide
NOTE = "test, post-hoc qualitative figure, not used for tuning"
GREEN, RED, YELLOW = "#22dd22", "#ff3030", "#ffd700"


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# ---------------------------------------------------------------- Task 1

def stretch(image):
    low, high = np.percentile(image, [1, 99.5])
    return np.clip((image.astype(float) - low) / max(high - low, 1e-6), 0, 1)


def target_score(target, scores):
    """Best candidate score near (within 3 px) or, failing that, overlapping a target."""
    if np.isfinite(target["near_score"]):
        return target["near_score"]
    ids = target["overlap_ids"]
    return float(np.max(scores[ids])) if ids else -np.inf


def analyse(samples, config):
    candidate_sets, scores = score_candidates(samples, config, workers=0)
    cutoff = config["cutoff"]
    out = {}
    for (name, image, mask), c, s in zip(samples, candidate_sets, scores):
        _, components = candidates(image, mask, config["candidate_method"],
                                   config["candidate_threshold"])
        assert np.array_equal(components["areas"], c["components"]["areas"])
        targets, kept = classify_targets(components, s, cutoff)
        base = extract_components(score_map("baseline", image) > BASELINE_THRESHOLD, mask)
        out[name] = {"image": image, "mask": mask, "final": components, "scores": s,
                     "kept": kept, "targets": targets,
                     "false_alarms": false_alarm_ids(components, s, cutoff),
                     "baseline": base}
    return out


def choose(results):
    names = sorted(results)
    misses = [(target_score(t, results[n]["scores"]), n, t["target"])
              for n in names for t in results[n]["targets"] if not t["detected"]]
    miss_score, miss_image, _ = min(misses)
    fa_image = max(names, key=lambda n: (len(results[n]["false_alarms"]),
                                         int(results[n]["final"]["areas"][results[n]["false_alarms"]].sum()),
                                         [-ord(ch) for ch in n]))
    # Random picks: permutation of the sorted test names with seed 42; the first four
    # that are not the miss / false-alarm images (skipping only avoids duplicate rows).
    perm = np.random.default_rng(SEED).permutation(names)
    skipped = [n for n in perm[:N_RANDOM] if n in (miss_image, fa_image)]
    random_picks = [n for n in perm if n not in (miss_image, fa_image)][:N_RANDOM]
    rows = [(n, "random (seed 42)") for n in random_picks]
    rows.append((miss_image, f"miss (lowest-scoring missed target, score {miss_score:.3f})"))
    rows.append((fa_image, f"false alarms ({len(results[fa_image]['false_alarms'])} FA components, most in test)"))
    return rows, skipped


def draw_detections(ax, components, keep_index, radius):
    """Green = kept component matched to a target, red = false alarm, yellow = missed GT."""
    centroids = components["centroids"][keep_index]
    matched, detected = match_pairs(centroids, components["gt_centroids"], 3.0)
    for (x, y), ok in zip(centroids, matched):
        ax.add_patch(Circle((x, y), radius, fill=False, lw=0.6, color=GREEN if ok else RED))
    for (x, y), ok in zip(components["gt_centroids"], detected):
        if not ok:
            ax.add_patch(Circle((x, y), radius * 1.4, fill=False, lw=0.8, color=YELLOW))
    return int(matched.sum()), int((~matched).sum()), int((~detected).sum())


def draw_row(axes, name, reason, r, cutoff):
    image, mask = r["image"], r["mask"]
    radius = max(image.shape) / 60
    stem = name.replace(".png", "")
    axes[0].imshow(stretch(image), cmap="gray")
    axes[0].set_title(f"{stem}: {reason}", fontsize=5)

    base = r["baseline"]
    all_base = np.arange(len(base["areas"]))
    axes[1].imshow(base["labels"] > 0, cmap="gray")
    hit, fa, miss = draw_detections(axes[1], base, all_base, radius)
    axes[1].set_title(f"baseline thr {BASELINE_THRESHOLD}: {hit} hit, {fa} FA, {miss} missed",
                      fontsize=5)

    final = r["final"]
    axes[2].imshow(np.isin(final["labels"], r["kept"] + 1), cmap="gray")
    hit, fa, miss = draw_detections(axes[2], final, r["kept"], radius)
    axes[2].set_title(f"final (cutoff {cutoff}): {hit} hit, {fa} FA, {miss} missed", fontsize=5)

    axes[3].imshow(mask, cmap="gray")
    axes[3].set_title(f"ground truth: {final['gt_count']} target(s)", fontsize=5)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.axis("off")


def figure():
    config = load_config(CONFIG)
    samples = load_split("test", allow_test=True)
    log(f"Scoring {len(samples)} test images with the frozen pipeline (single process)")
    results = analyse(samples, config)
    rows, skipped = choose(results)
    if skipped:
        log(f"Random draw skipped {skipped} (already a miss / false-alarm row)")

    legend = ("green = matched target, red = false alarm, yellow = missed GT; " + NOTE)
    row_h = FIG_WIDTH_IN / 4 * 1.0
    fig, axes = plt.subplots(len(rows), 4, figsize=(FIG_WIDTH_IN, row_h * len(rows) + 0.3))
    for i, (name, reason) in enumerate(rows):
        draw_row(axes[i], name, reason, results[name], config["cutoff"])
    fig.text(0.5, 0.004, legend, ha="center", va="bottom", fontsize=6)
    fig.tight_layout(rect=(0, 0.012, 1, 1), h_pad=0.6, w_pad=0.3)
    path = Path("outputs/qualitative_test.png")
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    log(f"Saved {path}")

    for i, (name, reason) in enumerate(rows, 1):
        fig, axes = plt.subplots(1, 4, figsize=(FIG_WIDTH_IN, row_h + 0.25))
        draw_row(axes, name, reason, results[name], config["cutoff"])
        fig.text(0.5, 0.01, legend, ha="center", va="bottom", fontsize=5)
        fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.3)
        row_path = Path(f"outputs/qual_row_{i}.png")
        fig.savefig(row_path, dpi=DPI)
        plt.close(fig)
    log(f"Saved outputs/qual_row_1..{len(rows)}.png")

    print("\nChosen test images:")
    for i, (name, reason) in enumerate(rows, 1):
        print(f"  row {i}: {name:14s} {reason}")


# ---------------------------------------------------------------- Task 2

def cpu_model():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                             r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def run_one(image, config, gbm, cnn):
    """Inference only (no labels): returns (probabilities, stage times in s)."""
    t0 = time.perf_counter()
    scores, components = candidates(image, None, config["candidate_method"],
                                    config["candidate_threshold"])
    t1 = time.perf_counter()
    X = component_features(image, scores, components)
    t2 = time.perf_counter()
    if len(X) == 0:
        return np.empty(0), (t1 - t0, t2 - t1, 0.0, 0.0)
    p_gbm = gbm.predict_proba(X)
    t3 = time.perf_counter()
    patches = extract_patches(image, components["centroids"])
    p_cnn = cnn.predict_proba(patches, signed_log(X) if cnn.n_features else None)
    probs = (p_gbm + p_cnn) / 2
    t4 = time.perf_counter()
    return probs, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)


def runtime():
    cv2.setNumThreads(1)
    config = load_config(CONFIG)
    assert config["rejector"] == "gbm_cnn_mean"
    gbm, cnn = HistGBM.load(config["gbm_model"]), TinyCNN.load(config["cnn_model"])
    samples = load_split("test", allow_test=True)

    log(f"Warm-up on {WARMUP} images")
    for _, image, _ in samples[:WARMUP]:
        run_one(image, config, gbm, cnn)

    log(f"Timing {len(samples)} test images, single thread")
    times, probs = [], []
    for _, image, _ in samples:
        p, t = run_one(image, config, gbm, cnn)
        probs.append(p)
        times.append(t)
    times = np.array(times) * 1000  # ms: candidates, features, GBM, patches+CNN

    log("Checking timed probabilities against score_candidates (same pipeline)")
    _, reference = score_candidates(samples, config, workers=0)
    max_diff = max((float(np.max(np.abs(a - b))) if len(a) else 0.0)
                   for a, b in zip(probs, reference))
    assert all(len(a) == len(b) for a, b in zip(probs, reference)) and max_diff < 1e-9

    def stats(values):
        return {"mean_ms": float(np.mean(values)), "p95_ms": float(np.percentile(values, 95))}

    shapes = np.array([image.shape for _, image, _ in samples])
    result = {
        "images": len(samples),
        "warmup_images": WARMUP,
        "threads": "1 (OMP/OPENBLAS/MKL_NUM_THREADS=1, cv2.setNumThreads(1)); single process",
        "full_pipeline": stats(times.sum(axis=1)),
        "candidate_stage": stats(times[:, 0]),
        "rejector": stats(times[:, 1:].sum(axis=1)),
        "rejector_breakdown_mean_ms": {"features": float(times[:, 1].mean()),
                                       "gbm": float(times[:, 2].mean()),
                                       "patches_cnn": float(times[:, 3].mean())},
        "mean_image_size": {"height": float(shapes[:, 0].mean()),
                            "width": float(shapes[:, 1].mean()),
                            "pixels": float((shapes[:, 0] * shapes[:, 1]).mean())},
        "mean_candidates_per_image": float(np.mean([len(p) for p in probs])),
        "max_abs_prob_diff_vs_score_candidates": max_diff,
        "cpu": cpu_model(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "timer": "time.perf_counter, per image, excludes image loading",
    }
    path = Path("outputs/runtime.json")
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    f, c, r = result["full_pipeline"], result["candidate_stage"], result["rejector"]
    print(f"Runtime (test, {len(samples)} images, 1 thread, {result['cpu']}): full "
          f"{f['mean_ms']:.1f} ms mean / {f['p95_ms']:.1f} ms p95; candidates "
          f"{c['mean_ms']:.1f} / {c['p95_ms']:.1f}; rejector {r['mean_ms']:.1f} / "
          f"{r['p95_ms']:.1f}; mean image {result['mean_image_size']['height']:.0f}x"
          f"{result['mean_image_size']['width']:.0f}; Python {result['python']}, "
          f"numpy {result['numpy']}")
    log(f"Saved {path}")


# ---------------------------------------------------------------- Task 3

def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def appendix():
    final = read_csv("outputs/metrics/final_test_operating_point.csv")[0]
    base = next(r for r in read_csv("outputs/metrics/final_test_baseline_sweep.csv")
                if float(r["threshold"]) == BASELINE_THRESHOLD)
    boot = {(r["split"], r["metric"]): r for r in read_csv("outputs/metrics/bootstrap_ci.csv")}
    cv = read_csv("outputs/metrics/cv_results.csv")

    def interval(metric, fmt):
        r = boot.get(("test", metric))
        return f" [{fmt.format(float(r['ci_low']))}, {fmt.format(float(r['ci_high']))}]" if r else ""

    def cv_stat(key, fmt):
        v = np.array([float(r[key]) for r in cv])
        return f"{fmt.format(v.mean())} ± {fmt.format(v.std(ddof=1))}"

    na = "n/a (not saved)"
    lines = [
        "# Appendix tables (from saved results; nothing recomputed)",
        "",
        "## Test split (128 images, 160 targets) and grouped 5-fold CV",
        "",
        "| method | Pd | Fa (x1e-6) | IoU | nIoU |",
        "|---|---|---|---|---|",
        f"| baseline, test (local contrast 15x15, thr {BASELINE_THRESHOLD}, val-chosen) | "
        f"{float(base['Pd']):.4f} | {float(base['Fa_x1e6']):.1f} | {float(base['IoU']):.3f} | "
        f"{float(base['nIoU']):.3f} |",
        f"| final pipeline, test (cutoff 0.8) | {float(final['Pd']):.4f}"
        f"{interval('Pd at cutoff 0.8', '{:.3f}')} | {float(final['Fa_x1e6']):.1f}"
        f"{interval('Fa (x1e-6) at cutoff 0.8', '{:.1f}')} | {float(final['IoU']):.3f} | "
        f"{float(final['nIoU']):.3f} |",
        f"| final pipeline, grouped 5-fold CV on train+val, mean ± std over folds "
        f"(**upper bound, hyperparameters chosen on val**) | {cv_stat('Pd@0.8', '{:.3f}')} | "
        f"{cv_stat('Fa@0.8', '{:.0f}')} | {na} | {cv_stat('nIoU@0.8', '{:.3f}')} |",
        "",
        "Brackets: 95% bootstrap interval over test images (10,000 resamples, "
        "`outputs/metrics/bootstrap_ci.csv`). Intervals were saved only for the final "
        "pipeline's Pd and Fa; no bootstrap was saved for the baseline or for IoU/nIoU, so "
        "those cells have none. CV IoU was not saved (`outputs/metrics/cv_results.csv`).",
        "",
        "## Matched-Pd comparison on test (Fa x1e-6, interpolated at Pd)",
        "",
        "| Pd | baseline Fa | final Fa | baseline/final | CV pooled baseline / final (upper bound) |",
        "|---|---|---|---|---|",
    ]
    pooled = read_csv("outputs/metrics/cv_pooled.csv")[0]
    for pd in ("0.95", "0.90"):
        b, f, ratio = (boot[("test", m)] for m in (f"baseline Fa@{pd}", f"pipeline Fa@{pd}",
                                                    f"baseline/pipeline Fa@{pd}"))
        cell = lambda r, fmt: (f"{fmt.format(float(r['point']))} [{fmt.format(float(r['ci_low']))}, "
                               f"{fmt.format(float(r['ci_high']))}]")
        extra = ""
        if pd == "0.95":
            extra = "; P(ratio >= 10x) 0.82 counting unreached Pd 0.95 as failure"
        lines.append(f"| {pd} | {cell(b, '{:.0f}')} | {cell(f, '{:.0f}')} | "
                     f"{cell(ratio, '{:.1f}')}x{extra} | "
                     f"{float(pooled[f'base_Fa@Pd{pd}']):.0f} / {float(pooled[f'Fa@Pd{pd}']):.0f} |")
    lines += ["", "Matched Pd is selected using test labels: a curve comparison, not a "
              "deployable setting.", ""]
    text = "\n".join(lines)
    path = Path("outputs/appendix_tables.md")
    path.write_text(text, encoding="utf-8")
    print(text)
    log(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["figure", "runtime", "appendix", "all"])
    task = parser.parse_args().task
    if task in ("figure", "all"):
        figure()
    if task in ("runtime", "all"):
        runtime()
    if task in ("appendix", "all"):
        appendix()


if __name__ == "__main__":
    main()

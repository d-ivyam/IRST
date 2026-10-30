"""Read-only bootstrap over IMAGES for the frozen pipeline at cutoff 0.8.

Nothing is tuned or changed: config, models, splits and pipeline are used as
they are. Per-image counts were not stored by earlier runs, so they are
recomputed here with the frozen pipeline (single process, same scores as
final_test.py) and must reproduce the recorded pooled numbers exactly before
any bootstrap is run. Test labels are used only for these counts.

Outputs:
  outputs/metrics/per_image_final_{val,test}.csv  per-image counts at cutoff 0.8
  outputs/metrics/bootstrap_ci.csv                95% percentile intervals
Cache (resumable): outputs/cache/bootstrap/per_image_{split}.npz
"""

from pathlib import Path
import csv
import time

import numpy as np

from run_sweep import _image_job
from src.bootstrap import (
    bootstrap_weights, fa_at_pd_per_resample, percentile_interval, pooled_rate,
)
from src.components import image_counts
from src.curves import fa_at_pd
from src.data import load_split
from src.methods import GRAY_GRID
from src.pipeline import load_config, score_candidates
from src.rejector import MATCH_DISTANCE, cutoff_grid


RESAMPLES = 10_000
SEED = 20261030
CACHE = Path("outputs/cache/bootstrap")
CI_PATH = Path("outputs/metrics/bootstrap_ci.csv")
KEYS = ("detected", "targets", "fa_pixels", "pixels")

# Pooled numbers recorded earlier (final_test.py on test, final_test.py --split val);
# the recomputed per-image counts must reproduce them.
REFERENCE = {
    "val": {"detected": 106, "targets": 110, "Fa_x1e6": 27.3},
    "test": {"detected": 133, "targets": 160, "Fa_x1e6": 72.5,
             "Fa@0.95": 519.6229, "baseline Fa@0.95": 7393.0786,
             "Fa@0.90": 108.7200, "baseline Fa@0.90": 4256.3004},
}


def log(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def as_matrix(counts_per_image):
    """{key: (n_images, n_points)} from per-image lists of count dicts."""
    return {k: np.array([[c[k] for c in counts] for counts in counts_per_image])
            for k in KEYS}


def per_image(split, config):
    """Per-image counts at the cutoff, plus (test) the pipeline and baseline sweeps."""
    path = CACHE / f"per_image_{split}.npz"
    if path.exists():
        log(f"{split}: loading cached per-image counts {path}")
        data = np.load(path)
        return {k: data[k] for k in data.files}

    samples = load_split(split, allow_test=split == "test")
    log(f"{split}: scoring {len(samples)} images with the frozen pipeline (single process)")
    candidate_sets, scores = score_candidates(samples, config, workers=0)
    out = {"names": np.array([c["name"] for c in candidate_sets])}
    at_cutoff = as_matrix([[image_counts(c["components"], s >= config["cutoff"], MATCH_DISTANCE)]
                           for c, s in zip(candidate_sets, scores)])
    out.update({f"cut_{k}": v[:, 0] for k, v in at_cutoff.items()})

    if split == "test":
        # same cutoff grid as final_test.py
        cutoffs = np.unique(np.concatenate([cutoff_grid(np.concatenate(scores)),
                                            [config["cutoff"]]]))
        log(f"test: per-image pipeline sweep over {len(cutoffs)} cutoffs")
        sweep = as_matrix([[image_counts(c["components"], s >= t, MATCH_DISTANCE)
                            for t in cutoffs] for c, s in zip(candidate_sets, scores)])
        out.update({f"sweep_{k}": v for k, v in sweep.items()})
        out["cutoffs"] = cutoffs
        log(f"test: per-image baseline sweep over {len(GRAY_GRID)} thresholds")
        base = as_matrix([_image_job(("baseline", image, mask, GRAY_GRID, 1, None))
                          for _, image, mask in samples])
        out.update({f"base_{k}": v for k, v in base.items()})

    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    log(f"{split}: cached {path}")
    return out


def check_reference(split, d):
    ref = REFERENCE[split]
    detected, targets = int(d["cut_detected"].sum()), int(d["cut_targets"].sum())
    fa = d["cut_fa_pixels"].sum() / d["cut_pixels"].sum() * 1e6
    assert (detected, targets) == (ref["detected"], ref["targets"]), (split, detected, targets)
    assert round(fa, 1) == ref["Fa_x1e6"], (split, fa)
    if split == "test":
        for prefix, label in (("sweep", ""), ("base", "baseline ")):
            pd = d[f"{prefix}_detected"].sum(0) / d[f"{prefix}_targets"].sum(0)
            far = d[f"{prefix}_fa_pixels"].sum(0) / d[f"{prefix}_pixels"].sum(0) * 1e6
            for target in (0.95, 0.90):
                value = fa_at_pd(pd, far, target)
                assert abs(value - ref[f"{label}Fa@{target:.2f}"]) < 1e-3, (label, target, value)
    log(f"{split}: per-image counts reproduce the recorded pooled numbers")


def write_per_image(split, d):
    path = Path(f"outputs/metrics/per_image_final_{split}.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "targets", "detected", "fa_pixels", "pixels"])
        for i, name in enumerate(d["names"]):
            writer.writerow([name] + [int(d[f"cut_{k}"][i]) for k in
                                      ("targets", "detected", "fa_pixels", "pixels")])


def sweep_fa(d, prefix, w, target):
    pd = pooled_rate(w, d[f"{prefix}_detected"], d[f"{prefix}_targets"])
    fa = pooled_rate(w, d[f"{prefix}_fa_pixels"], d[f"{prefix}_pixels"], 1e6)
    return fa_at_pd_per_resample(pd, fa, target)


def main():
    config = load_config("outputs/final_config.json")
    data = {}
    for split in ("val", "test"):
        data[split] = per_image(split, config)
        check_reference(split, data[split])
        write_per_image(split, data[split])

    rows = []

    def add(split, metric, point, values, note=""):
        low, high = percentile_interval(values)
        finite = np.isfinite(values)
        rows.append({"split": split, "metric": metric, "point": point, "ci_low": low,
                     "ci_high": high, "resamples_defined": int(finite.sum()),
                     "resamples": len(values), "note": note})
        log(f"{split:4s} {metric:34s} {point:10.4g}  95% CI [{low:.4g}, {high:.4g}]"
            f"  ({finite.sum()}/{len(values)} defined) {note}")

    for split, seed in (("val", SEED), ("test", SEED + 1)):
        d = data[split]
        w = bootstrap_weights(len(d["names"]), RESAMPLES, seed)
        log(f"{split}: {RESAMPLES} resamples of {len(d['names'])} images (seed {seed})")
        pd = pooled_rate(w, d["cut_detected"], d["cut_targets"])
        fa = pooled_rate(w, d["cut_fa_pixels"], d["cut_pixels"], 1e6)
        add(split, "Pd at cutoff 0.8", d["cut_detected"].sum() / d["cut_targets"].sum(), pd)
        add(split, "Fa (x1e-6) at cutoff 0.8",
            d["cut_fa_pixels"].sum() / d["cut_pixels"].sum() * 1e6, fa)

        if split == "test":
            start = time.time()
            for target in (0.95, 0.90):
                pipe = sweep_fa(d, "sweep", w, target)
                base = sweep_fa(d, "base", w, target)
                ref = REFERENCE["test"]
                key = f"Fa@{target:.2f}"
                ratio = base / pipe
                note = ("undefined when either curve does not reach the Pd"
                        if not np.isfinite(ratio).all() else "")
                add(split, f"pipeline {key}", ref[key], pipe)
                add(split, f"baseline {key}", ref[f"baseline {key}"], base)
                add(split, f"baseline/pipeline {key}", ref[f"baseline {key}"] / ref[key],
                    ratio, note)
                # Conservative: a resample where the pipeline never reaches the Pd counts as
                # ratio 0 (pipeline fails), one where only the baseline fails as ratio inf.
                conservative = np.where(np.isnan(pipe), 0.0,
                                        np.where(np.isnan(base), np.inf, ratio))
                low, high = np.percentile(conservative, [2.5, 97.5])
                rows.append({"split": split, "metric": f"baseline/pipeline {key} (conservative)",
                             "point": ref[f"baseline {key}"] / ref[key], "ci_low": low,
                             "ci_high": high, "resamples_defined": RESAMPLES,
                             "resamples": RESAMPLES,
                             "note": f"P(ratio>=10) {np.mean(conservative >= 10):.4f}; "
                                     f"P(ratio>=1) {np.mean(conservative >= 1):.4f}; "
                                     f"P(pipeline unreached) {np.mean(np.isnan(pipe)):.4f}"})
                log(f"  {key} conservative: 95% CI [{low:.4g}, {high:.4g}], "
                    f"{rows[-1]['note']}")
                log(f"  {key}: pipeline unreached in {np.isnan(pipe).sum()}, baseline "
                    f"unreached in {np.isnan(base).sum()} resamples ({time.time() - start:.0f}s)")

    CI_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CI_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    log(f"Saved {CI_PATH}")


if __name__ == "__main__":
    main()

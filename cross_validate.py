"""Task B: k-fold stability of the learned-rejector pipeline on train+val only.

The 298 train+val images are split into 5 folds by image (3 repeats with
different seeds). In each fold the original protocol is replayed inside the
training part: GBM fit on an inner-train split (70%), early stopping and
cutoff (lowest Fa with Pd >= 0.96, middle of ties) chosen on the inner-val
split (30%); then the held-out fold is evaluated at that cutoff and over the
full cutoff sweep. The baseline sweep runs on the same held-out fold.

GBM-only (no CNN), to fit the time box: the CNN-with-features takes ~18 min
per training run. The final pipeline, config and models are not changed.
Test images are never read.
"""

from pathlib import Path
import csv
import time

import numpy as np

from finalize import choose_cutoff
from run_sweep import sweep
from src.curves import curve_summary
from src.cv import inner_split, make_folds
from src.data import load_split
from src.gbm import HistGBM
from src.methods import GRAY_GRID
from src.rejector import balanced_weights, cutoff_grid, cutoff_sweep, stack
from train_gbm import cached_candidates


K = 5
SEEDS = (0, 1, 2)
INNER_VAL_FRACTION = 0.3
OUTPUT = Path("outputs/metrics/cv_folds.csv")
SUMMARY = Path("outputs/metrics/cv_summary.csv")


def fit_gbm(train_sets, val_sets):
    X, y = stack(train_sets)
    X_val, y_val = stack(val_sets)
    model = HistGBM(n_estimators=600, learning_rate=0.05, max_depth=3,
                    min_samples_leaf=20, l2=1.0)
    model.fit(X, y, sample_weight=balanced_weights(y), X_val=X_val, y_val=y_val,
              w_val=balanced_weights(y_val), patience=60)
    return model


def sweep_rows(model, sets):
    scores = [model.predict_proba(c["features"]) if len(c["labels"]) else np.empty(0)
              for c in sets]
    flat = np.concatenate(scores)
    return cutoff_sweep(sets, scores, cutoff_grid(flat), "gbm")


def select_cutoff(rows):
    """finalize.choose_cutoff (Pd >= 0.96); if inner-val never reaches 0.96,
    fall back to the highest Pd it does reach. Returns (cutoff, fallback)."""
    try:
        return choose_cutoff(rows)[0], False
    except ValueError:
        return choose_cutoff(rows, max(r["Pd"] for r in rows))[0], True


def at_cutoff(rows, cutoff):
    return min(rows, key=lambda r: abs(r["threshold"] - cutoff) if r["threshold"] >= cutoff
               else np.inf)


def main():
    sets = cached_candidates("train") + cached_candidates("val")
    samples = load_split("train") + load_split("val")
    assert [c["name"] for c in sets] == [s[0] for s in samples]
    print(f"train+val images: {len(sets)}")

    records = []
    for seed in SEEDS:
        folds = make_folds(len(sets), K, seed)
        for fold in range(K):
            start = time.time()
            held = np.flatnonzero(folds == fold)
            rest = np.flatnonzero(folds != fold)
            inner_train, inner_val = inner_split(rest, INNER_VAL_FRACTION, seed * 100 + fold)

            model = fit_gbm([sets[i] for i in inner_train], [sets[i] for i in inner_val])
            inner_rows = sweep_rows(model, [sets[i] for i in inner_val])
            cutoff, fallback = select_cutoff(inner_rows)
            inner_point = next(r for r in inner_rows if r["threshold"] == cutoff)

            held_rows = sweep_rows(model, [sets[i] for i in held])
            held_point = at_cutoff(held_rows, cutoff)
            held_curve = curve_summary(held_rows)
            base_curve = curve_summary(sweep("baseline", [samples[i] for i in held], GRAY_GRID))

            record = {
                "seed": seed, "fold": fold, "held_images": len(held),
                "held_targets": held_point["targets"], "trees": len(model.trees),
                "cutoff": cutoff, "fallback": fallback,
                "inner_Pd": inner_point["Pd"], "inner_Fa": inner_point["Fa_x1e6"],
                "held_Pd": held_point["Pd"], "held_Fa": held_point["Fa_x1e6"],
                "held_Fa@0.95": held_curve["Fa@0.95"], "held_Fa@0.90": held_curve["Fa@0.90"],
                "held_max_Pd": held_curve["max_Pd"], "held_best_nIoU": held_curve["best_nIoU"],
                "base_Fa@0.95": base_curve["Fa@0.95"], "base_Fa@0.90": base_curve["Fa@0.90"],
            }
            records.append(record)
            print(f"seed {seed} fold {fold}: trees {record['trees']:3d} cutoff {cutoff:.3f} | "
                  f"inner Pd {record['inner_Pd']:.3f} Fa {record['inner_Fa']:6.1f} | "
                  f"held Pd {record['held_Pd']:.3f} Fa {record['held_Fa']:6.1f} | "
                  f"held Fa@.95 {record['held_Fa@0.95']:7.1f} @.90 {record['held_Fa@0.90']:6.1f} | "
                  f"base @.95 {record['base_Fa@0.95']:7.1f} ({time.time() - start:.0f}s)")

    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    def stats(key, values=None):
        v = np.array([r[key] for r in records] if values is None else values, dtype=float)
        v = v[np.isfinite(v)]
        return {"metric": key, "n": len(v), "mean": v.mean(), "std": v.std(ddof=1),
                "min": v.min(), "median": np.median(v), "max": v.max()}

    drop = [r["inner_Pd"] - r["held_Pd"] for r in records]
    ratio95 = [r["base_Fa@0.95"] / r["held_Fa@0.95"] for r in records]
    ratio90 = [r["base_Fa@0.90"] / r["held_Fa@0.90"] for r in records]
    rows = [stats(k) for k in ("cutoff", "trees", "inner_Pd", "held_Pd", "held_Fa",
                               "held_Fa@0.95", "held_Fa@0.90", "held_max_Pd",
                               "base_Fa@0.95", "base_Fa@0.90")]
    rows += [stats("Pd_drop_inner_to_held", drop), stats("base/gbm_Fa@0.95", ratio95),
             stats("base/gbm_Fa@0.90", ratio90)]
    rows.append({"metric": "share_held_Pd>=0.95", "n": len(records),
                 "mean": float(np.mean([r["held_Pd"] >= 0.95 for r in records])),
                 "std": "", "min": "", "median": "", "max": ""})
    with SUMMARY.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'metric':24s} {'n':>3} {'mean':>8} {'std':>8} {'min':>8} {'median':>8} {'max':>8}")
    for r in rows:
        if r["std"] == "":
            print(f"{r['metric']:24s} {r['n']:>3} {r['mean']:>8.3f}")
            continue
        print(f"{r['metric']:24s} {r['n']:>3} {r['mean']:>8.3f} {r['std']:>8.3f} "
              f"{r['min']:>8.3f} {r['median']:>8.3f} {r['max']:>8.3f}")


if __name__ == "__main__":
    main()

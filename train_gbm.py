"""Step 6: gradient-boosting false-alarm rejection on multi-scale ring candidates.

Fits on train candidates only; val is used for early stopping and to trace
the cutoff sweep. Writes outputs/metrics/results_12_gbm_val.csv and
src/models/gbm_multiscale_ring.json.
"""

from pathlib import Path
import pickle
import time

import numpy as np

from run_sweep import print_rows, write_rows
from src.curves import curve_summary
from src.data import load_split
from src.features import FEATURE_NAMES
from src.gbm import HistGBM
from src.rejector import (
    CANDIDATE_METHOD, CANDIDATE_THRESHOLD, balanced_weights, build_candidates,
    cutoff_grid, cutoff_sweep, operating_point, split_scores, stack,
)


CACHE_DIR = Path("outputs/cache")
MODEL_PATH = Path("src/models/gbm_multiscale_ring.json")
RESULTS_PATH = Path("outputs/metrics/results_12_gbm_val.csv")


def cached_candidates(split):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"candidates_{CANDIDATE_METHOD}_{CANDIDATE_THRESHOLD}_{split}.pkl"
    if path.exists():
        with path.open("rb") as f:
            return pickle.load(f)
    sets = build_candidates(load_split(split))
    with path.open("wb") as f:
        pickle.dump(sets, f)
    return sets


def main():
    start = time.time()
    train_sets = cached_candidates("train")
    val_sets = cached_candidates("val")
    X_train, y_train = stack(train_sets)
    X_val, y_val = stack(val_sets)
    print(f"Candidates ({time.time() - start:.0f}s): train {len(y_train)} "
          f"({int(y_train.sum())} pos), val {len(y_val)} ({int(y_val.sum())} pos)")

    model = HistGBM(n_estimators=600, learning_rate=0.05, max_depth=3,
                    min_samples_leaf=20, l2=1.0)
    model.fit(X_train, y_train, sample_weight=balanced_weights(y_train),
              X_val=X_val, y_val=y_val, w_val=balanced_weights(y_val), patience=60)
    print(f"Trees kept (val early stopping): {len(model.trees)}")

    split_counts = np.zeros(len(FEATURE_NAMES), dtype=int)
    for tree in model.trees:
        for feature in tree[:, 0].astype(int):
            if feature >= 0:
                split_counts[feature] += 1
    ranked = sorted(zip(split_counts, FEATURE_NAMES), reverse=True)
    print("Splits per feature:", ", ".join(f"{n} {c}" for c, n in ranked if c))

    val_scores = model.predict_proba(X_val)
    rows = cutoff_sweep(val_sets, split_scores(val_sets, val_scores),
                        cutoff_grid(val_scores), "gbm")
    print_rows(rows[::20] + [rows[-1]], summary=False)
    print("Full sweep:", {k: round(v, 4) for k, v in curve_summary(rows).items()})
    write_rows(rows, RESULTS_PATH)

    chosen = operating_point(rows, 0.95)
    print("Operating point (val, Pd >= 0.95):",
          {k: chosen[k] for k in ("threshold", "Pd", "Pd_overlap", "Fa_x1e6", "nIoU", "IoU")}
          if chosen else None)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH, extra={
        "candidate_method": CANDIDATE_METHOD,
        "candidate_threshold": CANDIDATE_THRESHOLD,
        "features": FEATURE_NAMES,
        "val_cutoff_pd95": chosen["threshold"] if chosen else None,
    })
    print(f"Saved: {RESULTS_PATH}, {MODEL_PATH}  ({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()

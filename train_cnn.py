"""Step 7: tiny CNN false-alarm rejector on the same candidates as the GBM.

Trains on train-split candidates only (early stopping on the class-weighted
val loss), traces the val cutoff sweep, and reports parameter count and CPU
inference time. Also writes the GBM+CNN probability average.

    python train_cnn.py            # patch-only CNN -> results_13_cnn_val.csv
"""

from pathlib import Path
import argparse
import time

import numpy as np

from run_sweep import print_rows, write_rows
from src.curves import curve_summary
from src.data import load_split
from src.features import FEATURE_NAMES, candidates, component_features
from src.gbm import HistGBM
from src.rejector import (
    CANDIDATE_METHOD, CANDIDATE_THRESHOLD, balanced_weights, cutoff_grid,
    cutoff_sweep, operating_point, split_scores, stack,
)
from src.tiny_cnn import Adam, TinyCNN, dihedral, extract_patches, weighted_bce
from train_gbm import MODEL_PATH as GBM_PATH, cached_candidates


SEED = 0
BATCH = 64
NEGATIVES_PER_EPOCH = 3000
MAX_EPOCHS = 60
PATIENCE = 8
LEARNING_RATE = 2e-3


def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def patches_for(split, candidate_sets):
    images = {name: image for name, image, _ in load_split(split)}
    return np.concatenate([
        extract_patches(images[c["name"]], c["components"]["centroids"])
        for c in candidate_sets
    ])


def train(model, P, F, y, P_val, F_val, y_val, rng):
    w_val = balanced_weights(y_val)
    optimizer = Adam(model.params, lr=LEARNING_RATE)
    positives = np.flatnonzero(y > 0)
    negatives = np.flatnonzero(y == 0)
    best = (np.inf, None, 0)

    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()
        index = np.concatenate([
            positives, rng.choice(negatives, NEGATIVES_PER_EPOCH, replace=False)])
        rng.shuffle(index)
        weights = balanced_weights(y[index])
        train_loss = 0.0
        for s in range(0, len(index), BATCH):
            batch = index[s:s + BATCH]
            patches = dihedral(P[batch], int(rng.integers(4)), bool(rng.integers(2)))
            features = None if F is None else F[batch]
            logits, cache = model.forward(np.ascontiguousarray(patches), features)
            loss, dlogits = weighted_bce(logits, y[batch], weights[s:s + BATCH])
            optimizer.step(model.params, model.backward(dlogits, cache))
            train_loss += loss * len(batch)

        val_logits = np.concatenate([
            model.forward(P_val[s:s + 1024], None if F_val is None else F_val[s:s + 1024])[0]
            for s in range(0, len(P_val), 1024)])
        val_loss, _ = weighted_bce(val_logits, y_val, w_val)
        print(f"epoch {epoch:2d}  train {train_loss / len(index):.4f}  "
              f"val {val_loss:.4f}  ({time.time() - start:.1f}s)")

        if val_loss < best[0] - 1e-4:
            best = (val_loss, {k: v.copy() for k, v in model.params.items()}, epoch)
        elif epoch - best[2] >= PATIENCE:
            break

    model.params = best[1]
    return best[2], best[0]


def time_per_image(samples, model, use_features, gbm):
    """Single-process CPU time per image: candidate stage, then each rejector."""
    totals = {"candidates": 0.0, "features+gbm": 0.0, "patches+cnn": 0.0}
    for _, image, _ in samples:
        t0 = time.perf_counter()
        scores, components = candidates(image, None, CANDIDATE_METHOD, CANDIDATE_THRESHOLD)
        t1 = time.perf_counter()
        X = component_features(image, scores, components)
        gbm.predict_proba(X)
        t2 = time.perf_counter()
        patches = extract_patches(image, components["centroids"])
        model.predict_proba(patches, signed_log(X) if use_features else None)
        t3 = time.perf_counter()
        totals["candidates"] += t1 - t0
        totals["features+gbm"] += t2 - t1
        totals["patches+cnn"] += t3 - t2
    return {k: 1000 * v / len(samples) for k, v in totals.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", action="store_true",
                        help="concatenate handcrafted features at the dense layer")
    args = parser.parse_args()
    name = "cnn_features" if args.features else "cnn"
    run = "15" if args.features else "13"

    rng = np.random.default_rng(SEED)
    train_sets, val_sets = cached_candidates("train"), cached_candidates("val")
    X_train, y_train = stack(train_sets)
    X_val, y_val = stack(val_sets)
    P_train, P_val = patches_for("train", train_sets), patches_for("val", val_sets)

    model = TinyCNN(n_features=len(FEATURE_NAMES) if args.features else 0, seed=SEED)
    F_train = F_val = None
    if args.features:
        F_train, F_val = signed_log(X_train), signed_log(X_val)
        model.feature_mean = F_train.mean(axis=0).astype(np.float32)
        model.feature_std = np.maximum(F_train.std(axis=0), 1e-6).astype(np.float32)
    print(f"{name}: {model.n_params} parameters; train patches {len(P_train)}, "
          f"val patches {len(P_val)}")

    start = time.time()
    best_epoch, best_loss = train(model, P_train, F_train, y_train,
                                  P_val, F_val, y_val, rng)
    print(f"Best epoch {best_epoch}, val loss {best_loss:.4f}, "
          f"training {time.time() - start:.0f}s")

    cnn_scores = model.predict_proba(P_val, F_val)
    rows = cutoff_sweep(val_sets, split_scores(val_sets, cnn_scores),
                        cutoff_grid(cnn_scores), name)
    print_rows(rows[::25] + [rows[-1]], summary=False)
    print("Full sweep:", {k: round(v, 4) for k, v in curve_summary(rows).items()})
    write_rows(rows, Path(f"outputs/metrics/results_{run}_{name}_val.csv"))
    chosen = operating_point(rows, 0.95)
    keys = ("threshold", "Pd", "Pd_overlap", "Fa_x1e6", "nIoU", "IoU")
    print("Operating point:", {k: chosen[k] for k in keys} if chosen else None)

    model_path = Path(f"src/models/tiny_{name}.npz")
    model.save(model_path, extra={
        "candidate_method": CANDIDATE_METHOD, "candidate_threshold": CANDIDATE_THRESHOLD,
        "features": args.features, "best_epoch": best_epoch,
        "val_cutoff_pd95": chosen["threshold"] if chosen else None})

    gbm = HistGBM.load(GBM_PATH)
    if not args.features:
        average = (gbm.predict_proba(X_val) + cnn_scores) / 2
        rows = cutoff_sweep(val_sets, split_scores(val_sets, average),
                            cutoff_grid(average), "gbm_cnn")
        print("GBM+CNN average:", {k: round(v, 4) for k, v in curve_summary(rows).items()})
        write_rows(rows, Path("outputs/metrics/results_14_gbm_cnn_val.csv"))
        chosen = operating_point(rows, 0.95)
        print("Operating point:", {k: chosen[k] for k in keys} if chosen else None)

    timing = time_per_image(load_split("val"), model, args.features, gbm)
    print("CPU ms/image (single process, val):",
          {k: round(v, 1) for k, v in timing.items()})


if __name__ == "__main__":
    main()

"""Task B: grouped 5-fold cross-validation of the final pipeline on train+val.

- Groups: connected components of the graph linking train+val images with
  64x64 NCC >= 0.90 (same measure as the similarity diagnostic); folds never
  split a group (src.cv.group_kfold, seed 42).
- Candidate stage fixed as in outputs/final_config.json (not retuned).
- In each fold, on the fold's training images only: an inner group split
  (~30%, like the original 213/85 train/val) for early stopping; GBM and
  CNN-with-features trained with exactly the final procedure
  (train_gbm / train_cnn settings, CNN max 60 epochs, patience 8); the averaged
  rejector; cutoff chosen on the inner split with "lowest Fa with Pd >= 0.96".
- Held-out fold: (a) Pd/Fa at fixed cutoff 0.8, (b) at the fold-chosen cutoff,
  (c) Fa at Pd 0.95/0.90/0.85 and the baseline's equivalents.

Folds run in parallel processes (4 BLAS threads each). Test images are never read.
Writes outputs/metrics/cv_results.csv, cv_pooled.csv, cv_fold_sweeps.csv.
"""

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

from multiprocessing import get_context
from pathlib import Path
import csv
import json
import time

import numpy as np

from cross_validate import select_cutoff
from run_sweep import sweep
from src.components import image_counts, summarize_counts
from src.curves import PD_TARGETS, curve_summary
from src.cv import group_kfold, inner_group_split
from src.data import load_split
from src.features import FEATURE_NAMES
from src.gbm import HistGBM
from src.methods import GRAY_GRID
from src.rejector import balanced_weights, cutoff_grid, cutoff_sweep, stack
from src.similarity import ncc_matrix, similarity_groups, thumbnail_vector
from src.tiny_cnn import TinyCNN, extract_patches
from train_cnn import SEED as CNN_SEED, signed_log, train as train_cnn
from train_gbm import cached_candidates


K = 5
FOLD_SEED = 42
GROUP_THRESHOLD = 0.90
INNER_VAL_FRACTION = 85 / 298       # original val share of train+val
FIXED_CUTOFF = 0.8
COMMON_GRID = np.round(np.linspace(0, 1, 201), 3)
OUT = Path("outputs/metrics")
LOG_DIR = Path("outputs/cache/cv_logs")


def load_everything():
    sets = cached_candidates("train") + cached_candidates("val")
    samples = load_split("train") + load_split("val")
    assert [c["name"] for c in sets] == [s[0] for s in samples]
    return sets, samples


def make_groups(samples):
    vectors = np.stack([thumbnail_vector(image) for _, image, _ in samples])
    return similarity_groups(ncc_matrix(vectors, vectors), GROUP_THRESHOLD)


def score(gbm, cnn, sets, patches):
    """Averaged rejector probability per image (same as src.pipeline)."""
    out = []
    for c, p in zip(sets, patches):
        if len(c["labels"]) == 0:
            out.append(np.empty(0))
            continue
        X = c["features"]
        out.append((gbm.predict_proba(X) + cnn.predict_proba(p, signed_log(X))) / 2)
    return out


def counts_at(sets, scores, cutoff):
    return [image_counts(c["components"], s >= cutoff) for c, s in zip(sets, scores)]


def run_fold(fold):
    import sys
    import train_cnn as cnn_module
    if os.environ.get("CV_SMOKE"):
        cnn_module.MAX_EPOCHS = 1
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = open(LOG_DIR / f"fold_{fold}.log", "w", buffering=1, encoding="utf-8")
    start = time.time()

    sets, samples = load_everything()
    groups = make_groups(samples)
    folds = group_kfold(groups, K, FOLD_SEED)
    patches = [extract_patches(image, c["components"]["centroids"])
               for (_, image, _), c in zip(samples, sets)]

    held = np.flatnonzero(folds == fold)
    rest = np.flatnonzero(folds != fold)
    inner_train, inner_val = inner_group_split(rest, groups[rest], INNER_VAL_FRACTION,
                                               FOLD_SEED + fold)
    pick = lambda idx: [sets[i] for i in idx]
    print(f"fold {fold}: held {len(held)} images, inner train {len(inner_train)}, "
          f"inner val {len(inner_val)}")

    # GBM: same settings as train_gbm.py.
    X, y = stack(pick(inner_train))
    X_val, y_val = stack(pick(inner_val))
    gbm = HistGBM(n_estimators=5 if os.environ.get("CV_SMOKE") else 600, learning_rate=0.05, max_depth=3,
                  min_samples_leaf=20, l2=1.0)
    gbm.fit(X, y, sample_weight=balanced_weights(y), X_val=X_val, y_val=y_val,
            w_val=balanced_weights(y_val), patience=60)
    print(f"GBM trees: {len(gbm.trees)} ({time.time() - start:.0f}s)")

    # CNN with features: same settings as train_cnn.py --features.
    P = np.concatenate([patches[i] for i in inner_train])
    P_val = np.concatenate([patches[i] for i in inner_val])
    F, F_val = signed_log(X), signed_log(X_val)
    cnn = TinyCNN(n_features=len(FEATURE_NAMES), seed=CNN_SEED)
    cnn.feature_mean = F.mean(axis=0).astype(np.float32)
    cnn.feature_std = np.maximum(F.std(axis=0), 1e-6).astype(np.float32)
    best_epoch, _ = train_cnn(cnn, P, F, y, P_val, F_val, y_val,
                              np.random.default_rng(CNN_SEED))
    print(f"CNN best epoch: {best_epoch} ({time.time() - start:.0f}s)")

    # Cutoff chosen on the inner split of the fold's training images.
    inner_scores = score(gbm, cnn, pick(inner_val), [patches[i] for i in inner_val])
    inner_rows = cutoff_sweep(pick(inner_val), inner_scores,
                              cutoff_grid(np.concatenate(inner_scores)), "cv")
    cutoff, fallback = select_cutoff(inner_rows)
    inner_point = next(r for r in inner_rows if r["threshold"] == cutoff)

    held_sets = pick(held)
    held_scores = score(gbm, cnn, held_sets, [patches[i] for i in held])
    fixed = summarize_counts(counts_at(held_sets, held_scores, FIXED_CUTOFF))
    chosen = summarize_counts(counts_at(held_sets, held_scores, cutoff))
    grid = np.unique(np.concatenate([cutoff_grid(np.concatenate(held_scores)), COMMON_GRID]))
    held_rows = cutoff_sweep(held_sets, held_scores, grid, "cv")
    held_curve = curve_summary(held_rows)

    record = {
        "fold": fold, "held_images": len(held), "held_groups": len(np.unique(groups[held])),
        "targets": fixed["targets"], "inner_train_images": len(inner_train),
        "inner_val_images": len(inner_val), "gbm_trees": len(gbm.trees),
        "cnn_best_epoch": best_epoch,
        "Pd@0.8": fixed["Pd"], "Fa@0.8": fixed["Fa_x1e6"], "nIoU@0.8": fixed["nIoU"],
        "chosen_cutoff": cutoff, "cutoff_fallback": fallback,
        "inner_Pd@chosen": inner_point["Pd"], "inner_Fa@chosen": inner_point["Fa_x1e6"],
        "Pd@chosen": chosen["Pd"], "Fa@chosen": chosen["Fa_x1e6"],
    }
    for t in PD_TARGETS:
        record[f"Fa@Pd{t:.2f}"] = held_curve[f"Fa@{t:.2f}"]
    record["best_nIoU"] = held_curve["best_nIoU"]
    record["max_Pd"] = held_curve["max_Pd"]
    record["seconds"] = round(time.time() - start)
    print(json.dumps(record, default=float))

    # For pooling and Task C: per-image counts on the common grid, plus the
    # fold-chosen and fixed cutoffs (the baseline is added by main()).
    pooled = {
        "grid": {float(c): counts_at(held_sets, held_scores, c) for c in COMMON_GRID},
        "fixed": counts_at(held_sets, held_scores, FIXED_CUTOFF),
        "chosen": counts_at(held_sets, held_scores, cutoff),
        "pixels": int(sum(samples[i][1].size for i in held)),
    }
    return record, pooled


def pooled_summary(results):
    def merged(key):
        return summarize_counts([c for _, p in results for c in p[key]])

    grid_rows = [{"threshold": c, **summarize_counts(
        [x for _, p in results for x in p["grid"][float(c)]])} for c in COMMON_GRID]
    base_rows = []
    for t_index, threshold in enumerate(GRAY_GRID):
        detected = sum(p["baseline"][t_index]["detected"] for _, p in results)
        targets = sum(p["baseline"][t_index]["targets"] for _, p in results)
        fa_pixels = sum(p["baseline"][t_index]["Fa_x1e6"] * p["pixels"] / 1e6 for _, p in results)
        pixels = sum(p["pixels"] for _, p in results)
        nIoU = np.average([p["baseline"][t_index]["nIoU"] for _, p in results],
                          weights=[p["baseline"][t_index]["images"] for _, p in results])
        base_rows.append({"threshold": threshold, "Pd": detected / targets,
                          "Fa_x1e6": fa_pixels / pixels * 1e6, "nIoU": nIoU})
    return merged("fixed"), merged("chosen"), curve_summary(grid_rows), \
        curve_summary(base_rows), grid_rows


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    start = time.time()
    sets, samples = load_everything()
    groups = make_groups(samples)
    folds = group_kfold(groups, K, FOLD_SEED)
    sizes = np.bincount(groups)
    print(f"train+val images {len(samples)}; groups {len(sizes)} "
          f"(singletons {np.sum(sizes == 1)}, largest {sizes.max()}); "
          f"fold sizes {np.bincount(folds).tolist()}")

    with get_context("spawn").Pool(K) as pool:
        results = pool.map(run_fold, range(K))
    print(f"All folds done in {time.time() - start:.0f}s")

    # Baseline sweep on each held-out fold (main process: pool workers cannot fork).
    for record, pooled in results:
        held = np.flatnonzero(folds == record["fold"])
        pooled["baseline"] = sweep("baseline", [samples[i] for i in held], GRAY_GRID)
        base_curve = curve_summary(pooled["baseline"])
        for t in PD_TARGETS:
            record[f"base_Fa@Pd{t:.2f}"] = base_curve[f"Fa@{t:.2f}"]

    records = [r for r, _ in results]
    if os.environ.get("CV_SMOKE"):
        global OUT
        OUT = Path("outputs/cache/cv_smoke")
        OUT.mkdir(parents=True, exist_ok=True)
    write_csv(records, OUT / "cv_results.csv")

    sweep_rows = []
    for record, pooled in results:
        for c in COMMON_GRID:
            s = summarize_counts(pooled["grid"][float(c)])
            sweep_rows.append({"fold": record["fold"], "cutoff": float(c), "Pd": s["Pd"],
                               "Fa_x1e6": s["Fa_x1e6"], "nIoU": s["nIoU"],
                               "detected": s["detected"], "targets": s["targets"]})
    write_csv(sweep_rows, OUT / "cv_fold_sweeps.csv")

    fixed, chosen, curve, base_curve, _ = pooled_summary(results)
    pooled_row = {"Pd@0.8": fixed["Pd"], "Fa@0.8": fixed["Fa_x1e6"],
                  "detected@0.8": fixed["detected"], "targets": fixed["targets"],
                  "Pd@chosen": chosen["Pd"], "Fa@chosen": chosen["Fa_x1e6"]}
    for t in PD_TARGETS:
        pooled_row[f"Fa@Pd{t:.2f}"] = curve[f"Fa@{t:.2f}"]
        pooled_row[f"base_Fa@Pd{t:.2f}"] = base_curve[f"Fa@{t:.2f}"]
    write_csv([pooled_row], OUT / "cv_pooled.csv")

    keys = ["Pd@0.8", "Fa@0.8", "chosen_cutoff", "inner_Pd@chosen", "Pd@chosen", "Fa@chosen"]
    keys += [f"{p}Fa@Pd{t:.2f}" for t in PD_TARGETS for p in ("", "base_")]
    keys += ["best_nIoU", "gbm_trees", "cnn_best_epoch"]
    print(f"\n{'metric':18s} " + " ".join(f"f{r['fold']:<8d}" for r in records)
          + f" {'mean':>9} {'std':>9} {'pooled':>9}")
    for key in keys:
        values = np.array([r[key] for r in records], dtype=float)
        ok = values[np.isfinite(values)]
        pooled_value = pooled_row.get(key, "")
        print(f"{key:18s} " + " ".join(f"{v:<9.3f}" for v in values)
              + f" {ok.mean():>9.3f} {ok.std(ddof=1):>9.3f} "
              + (f"{pooled_value:>9.3f}" if pooled_value != "" else ""))
    print(f"\npooled: {json.dumps(pooled_row, default=float)}")


if __name__ == "__main__":
    main()

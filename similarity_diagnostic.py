"""Task A: near-duplicate / similarity diagnostic between splits.

For every val and test image, the most similar train image by normalized
cross-correlation of 64x64 grayscale thumbnails; train-to-train (excluding
self) as the reference distribution. Test images are read as pixels only
(no masks, no labels, no evaluation).

Per-image outcomes are computed for val only (final pipeline at the
configured cutoff, plus baseline thr 25), and compared between images with
high and low similarity to train. Writes outputs/metrics/similarity_*.csv.
"""

from pathlib import Path
import csv

import numpy as np

from src.components import extract_components, match_pairs
from src.data import load_images, load_split
from src.detector import calculate_local_contrast
from src.pipeline import load_config, score_candidates
from src.similarity import ncc_matrix, nearest, thumbnail_vector


OUTPUT_DIR = Path("outputs/metrics")
CONFIG_PATH = "outputs/final_config.json"
HIGH = 0.90
BASELINE_THRESHOLD = 25


def write_csv(rows, path):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    v = np.asarray(values)
    return {"n": len(v), "mean": v.mean(), "median": np.median(v),
            "p10": np.percentile(v, 10), "p90": np.percentile(v, 90),
            "frac>0.95": np.mean(v > 0.95), "frac>0.90": np.mean(v > 0.90)}


def val_outcomes(config):
    """Per-image and per-target outcomes of the final pipeline on val."""
    samples = load_split("val")
    candidate_sets, scores = score_candidates(samples, config)
    cutoff = config["cutoff"]
    per_image = {}
    for (name, image, mask), c, s in zip(samples, candidate_sets, scores):
        comps = c["components"]
        keep = s >= cutoff
        matched, detected = match_pairs(comps["centroids"][keep], comps["gt_centroids"])
        fa_pixels = int(comps["areas"][keep][~matched].sum())

        # Per-target score: probability of the candidate matched to it with no cutoff.
        all_matched, all_detected = match_pairs(comps["centroids"], comps["gt_centroids"])
        target_scores = []
        for gt_centre in comps["gt_centroids"]:
            d = np.linalg.norm(comps["centroids"] - gt_centre, axis=1) if len(s) else np.empty(0)
            near = (d <= 3.0) & all_matched if len(s) else np.zeros(0, dtype=bool)
            target_scores.append(float(s[near].max()) if near.any() else float("nan"))

        base = extract_components(calculate_local_contrast(image, 15) > BASELINE_THRESHOLD, mask)
        b_matched, b_detected = match_pairs(base["centroids"], base["gt_centroids"])

        per_image[name] = {
            "targets": len(detected), "detected": int(detected.sum()),
            "fa_pixels": fa_pixels, "pixels": int(image.size),
            "baseline_detected": int(b_detected.sum()),
            "baseline_fa_pixels": int(base["areas"][~b_matched].sum()),
            "target_scores": target_scores,
        }
    return per_image


def group_summary(names, outcomes):
    targets = sum(outcomes[n]["targets"] for n in names)
    pixels = sum(outcomes[n]["pixels"] for n in names)
    scores = [t for n in names for t in outcomes[n]["target_scores"] if t == t]
    return {
        "images": len(names), "targets": targets,
        "Pd": sum(outcomes[n]["detected"] for n in names) / targets,
        "Fa_x1e6": sum(outcomes[n]["fa_pixels"] for n in names) / pixels * 1e6,
        "baseline_Pd": sum(outcomes[n]["baseline_detected"] for n in names) / targets,
        "baseline_Fa_x1e6": sum(outcomes[n]["baseline_fa_pixels"] for n in names) / pixels * 1e6,
        "median_target_score": float(np.median(scores)) if scores else float("nan"),
        "frac_target_score<0.8": float(np.mean(np.array(scores) < 0.8)) if scores else float("nan"),
    }


def main():
    train = load_images("train")
    val = load_images("val")
    test = load_images("test", allow_test=True)   # pixels only, for similarity
    vectors = {split: np.stack([thumbnail_vector(im) for _, im in images])
               for split, images in (("train", train), ("val", val), ("test", test))}
    train_names = [n for n, _ in train]

    rows, nearest_by_split = [], {}
    for split, images in (("train", train), ("val", val), ("test", test)):
        sim = ncc_matrix(vectors[split], vectors["train"])
        index, value = nearest(sim, exclude_self=split == "train")
        nearest_by_split[split] = value
        for (name, _), i, v in zip(images, index, value):
            rows.append({"split": split, "image": name,
                         "nearest_train": train_names[i], "similarity": round(float(v), 5)})
    write_csv(rows, OUTPUT_DIR / "similarity_nearest.csv")

    print("Nearest-train NCC (64x64 grayscale):")
    print(f"{'split':6s} {'n':>4} {'mean':>6} {'median':>6} {'p10':>6} {'p90':>6} "
          f"{'>0.95':>6} {'>0.90':>6}")
    dist_rows = []
    for split in ("train", "val", "test"):
        d = describe(nearest_by_split[split])
        dist_rows.append({"split": split, **d})
        print(f"{split:6s} {d['n']:>4} {d['mean']:>6.3f} {d['median']:>6.3f} {d['p10']:>6.3f} "
              f"{d['p90']:>6.3f} {d['frac>0.95']:>6.3f} {d['frac>0.90']:>6.3f}")
    write_csv(dist_rows, OUTPUT_DIR / "similarity_distribution.csv")

    for split in ("val", "test"):
        top = sorted((r for r in rows if r["split"] == split),
                     key=lambda r: -r["similarity"])[:10]
        print(f"\nTop 10 {split}-train pairs:")
        for r in top:
            print(f"  {r['image']:16s} ~ {r['nearest_train']:16s} {r['similarity']:.4f}")

    # Per-image outcomes on val, grouped by similarity to train.
    config = load_config(CONFIG_PATH)
    outcomes = val_outcomes(config)
    val_sim = {r["image"]: r["similarity"] for r in rows if r["split"] == "val"}
    median = float(np.median(list(val_sim.values())))
    groups = {
        f"val sim >= {HIGH}": [n for n, v in val_sim.items() if v >= HIGH],
        f"val sim < {HIGH}": [n for n, v in val_sim.items() if v < HIGH],
        f"val sim >= median ({median:.3f})": [n for n, v in val_sim.items() if v >= median],
        f"val sim < median ({median:.3f})": [n for n, v in val_sim.items() if v < median],
    }
    out = []
    print(f"\nVal per-image outcomes by nearest-train similarity "
          f"(final pipeline, cutoff {config['cutoff']}; baseline thr {BASELINE_THRESHOLD}):")
    print(f"{'group':30s} {'img':>4} {'tgt':>4} {'Pd':>6} {'Fa':>8} {'basePd':>7} "
          f"{'baseFa':>8} {'medScore':>8} {'sc<0.8':>6}")
    for label, names in groups.items():
        if not names:
            continue
        g = group_summary(names, outcomes)
        out.append({"group": label, **g})
        print(f"{label:30s} {g['images']:>4} {g['targets']:>4} {g['Pd']:>6.3f} "
              f"{g['Fa_x1e6']:>8.1f} {g['baseline_Pd']:>7.3f} {g['baseline_Fa_x1e6']:>8.1f} "
              f"{g['median_target_score']:>8.3f} {g['frac_target_score<0.8']:>6.3f}")
    write_csv(out, OUTPUT_DIR / "similarity_val_outcomes.csv")

    sims = np.array([val_sim[n] for n in outcomes])
    scores = np.array([np.nanmean(outcomes[n]["target_scores"])
                       if np.isfinite(outcomes[n]["target_scores"]).any() else np.nan
                       for n in outcomes])
    ok = np.isfinite(scores)
    rank = lambda x: np.argsort(np.argsort(x))
    rho = np.corrcoef(rank(sims[ok]), rank(scores[ok]))[0, 1]
    print(f"\nSpearman(val nearest-train similarity, mean target score per image) = {rho:.3f} "
          f"over {ok.sum()} images")


if __name__ == "__main__":
    main()

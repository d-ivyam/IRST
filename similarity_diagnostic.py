"""Task A: near-duplicate / similarity diagnostic between splits.

1. For every val and test image, the most similar train image by normalized
   cross-correlation of 64x64 grayscale thumbnails (resized only for this
   computation); train-to-train nearest neighbour (excluding self) as reference.
2. Distribution summaries and the 10 most similar val-train / test-train pairs.
3. Per-image outcomes of the FROZEN final pipeline at the fixed cutoff in
   outputs/final_config.json (0.8) for val and test, split at the median
   nearest-train similarity of the combined val+test set. No tuning: the
   cutoff, models and candidate stage are taken as they are.
4. outputs/diagnostics/similarity_val_test.csv and
   outputs/figures/similarity_hist.png.
"""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.components import image_counts, summarize_counts
from src.data import load_images, load_split
from src.pipeline import load_config, score_candidates
from src.similarity import ncc_matrix, nearest, thumbnail_vector


CONFIG_PATH = "outputs/final_config.json"
CSV_PATH = Path("outputs/diagnostics/similarity_val_test.csv")
DIST_PATH = Path("outputs/metrics/similarity_distribution.csv")
OUTCOME_PATH = Path("outputs/metrics/similarity_outcomes.csv")
FIGURE_PATH = Path("outputs/figures/similarity_hist.png")

# Test numbers recorded by the user's single final_test.py run; the per-image
# test outcomes below must reproduce them exactly.
TEST_REFERENCE = {"detected": 133, "targets": 160, "Fa_x1e6": 72.5}


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def describe(values):
    v = np.asarray(values)
    return {"n": len(v), "mean": v.mean(), "median": np.median(v),
            "p10": np.percentile(v, 10), "p90": np.percentile(v, 90),
            "frac>0.95": np.mean(v > 0.95), "frac>0.90": np.mean(v > 0.90)}


def per_image_counts(samples, config):
    """Per-image metric counts of the frozen pipeline at the configured cutoff."""
    candidate_sets, scores = score_candidates(samples, config)
    return {c["name"]: image_counts(c["components"], s >= config["cutoff"])
            for c, s in zip(candidate_sets, scores)}


def main():
    train = load_images("train")
    others = {"val": load_images("val"), "test": load_images("test", allow_test=True)}
    train_vectors = np.stack([thumbnail_vector(im) for _, im in train])
    train_names = [n for n, _ in train]

    nearest_values = {"train": nearest(ncc_matrix(train_vectors, train_vectors),
                                       exclude_self=True)[1]}
    rows = []
    for split, images in others.items():
        vectors = np.stack([thumbnail_vector(im) for _, im in images])
        index, value = nearest(ncc_matrix(vectors, train_vectors))
        nearest_values[split] = value
        for (name, _), i, v in zip(images, index, value):
            rows.append({"image": name, "split": split,
                         "nearest_train_image": train_names[i],
                         "similarity": round(float(v), 5)})
    write_csv(rows, CSV_PATH)

    print("Nearest-train NCC (64x64 grayscale):")
    print(f"{'split':6s} {'n':>4} {'mean':>6} {'median':>6} {'p10':>6} {'p90':>6} "
          f"{'>0.95':>6} {'>0.90':>6}")
    dist_rows = []
    for split in ("train", "val", "test"):
        d = describe(nearest_values[split])
        dist_rows.append({"split": split, **d})
        print(f"{split:6s} {d['n']:>4} {d['mean']:>6.3f} {d['median']:>6.3f} {d['p10']:>6.3f} "
              f"{d['p90']:>6.3f} {d['frac>0.95']:>6.3f} {d['frac>0.90']:>6.3f}")
    write_csv(dist_rows, DIST_PATH)

    for split in ("val", "test"):
        top = sorted((r for r in rows if r["split"] == split), key=lambda r: -r["similarity"])
        print(f"\nTop 10 {split}-train pairs:")
        for r in top[:10]:
            print(f"  {r['image']:16s} ~ {r['nearest_train_image']:16s} {r['similarity']:.4f}")

    # Step 3: per-image outcomes of the frozen pipeline at the fixed cutoff.
    config = load_config(CONFIG_PATH)
    counts = {"val": per_image_counts(load_split("val"), config),
              "test": per_image_counts(load_split("test", allow_test=True), config)}
    pooled_test = summarize_counts(list(counts["test"].values()))
    assert pooled_test["detected"] == TEST_REFERENCE["detected"]
    assert pooled_test["targets"] == TEST_REFERENCE["targets"]
    assert round(pooled_test["Fa_x1e6"], 1) == TEST_REFERENCE["Fa_x1e6"]

    median = float(np.median([r["similarity"] for r in rows]))
    outcome_rows = []
    print(f"\nFrozen pipeline at cutoff {config['cutoff']}, split at the combined val+test "
          f"median similarity {median:.4f}:")
    print(f"{'split':5s} {'half':5s} {'images':>6} {'targets':>7} {'detected':>8} "
          f"{'Pd':>6} {'Fa':>7} {'mean sim':>8}")
    for split in ("val", "test"):
        for half in ("high", "low", "all"):
            members = [r for r in rows if r["split"] == split and
                       (half == "all" or (r["similarity"] > median) == (half == "high"))]
            result = summarize_counts([counts[split][r["image"]] for r in members])
            mean_sim = float(np.mean([r["similarity"] for r in members]))
            outcome_rows.append({"split": split, "half": half, "images": len(members),
                                 "targets": result["targets"], "detected": result["detected"],
                                 "Pd": result["Pd"], "Fa_x1e6": result["Fa_x1e6"],
                                 "mean_similarity": mean_sim})
            print(f"{split:5s} {half:5s} {len(members):>6} {result['targets']:>7} "
                  f"{result['detected']:>8} {result['Pd']:>6.3f} {result['Fa_x1e6']:>7.1f} "
                  f"{mean_sim:>8.3f}")
    write_csv(outcome_rows, OUTCOME_PATH)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, 1, 41)
    for split, color in (("train", "#888888"), ("val", "#1f77b4"), ("test", "#d62728")):
        ax.hist(nearest_values[split], bins=bins, density=True, histtype="step",
                linewidth=1.8, color=color,
                label=f"{split} (median {np.median(nearest_values[split]):.3f})")
    ax.axvline(0.90, color="black", linestyle=":", linewidth=1)
    ax.axvline(median, color="purple", linestyle="--", linewidth=1)
    ax.text(median, ax.get_ylim()[1] * 0.95, " val+test median", color="purple", fontsize=8)
    ax.set_xlabel("NCC with nearest train image (64x64 grayscale)")
    ax.set_ylabel("density")
    ax.set_title("Nearest-train similarity: train (excl. self), val, test")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_PATH, dpi=150)
    print(f"\nSaved: {CSV_PATH}, {DIST_PATH}, {OUTCOME_PATH}, {FIGURE_PATH}")


if __name__ == "__main__":
    main()

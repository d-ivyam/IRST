"""Qualitative post-hoc diagnostics of the FROZEN final pipeline at cutoff 0.8.

Nothing is tuned or changed: outputs/final_config.json and the saved models
are used as they are. Figures go to outputs/figures/qualitative/:
  correct_<split>.png        six fully correct images (image, GT, surviving candidates)
  misses_<split>_<cause>.png every missed target, grouped by cause
  false_alarms_test_<n>.png  every remaining test false alarm with area and score
  misc_284_test.png          the test image with the most misses
and CSV tables misses_<split>.csv, false_alarms_test.csv. Every figure carries
the note 'test, post-hoc diagnostic, not used for tuning'.
"""

from pathlib import Path
import csv
import math

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import load_split
from src.diagnostics import CAUSES, classify_targets, false_alarm_ids
from src.features import candidates
from src.pipeline import load_config, score_candidates


OUT = Path("outputs/figures/qualitative")
NOTE = "test, post-hoc diagnostic, not used for tuning"
FA_PER_PAGE = 30
SPECIAL = "Misc_284.png"


def mark(fig):
    fig.text(0.5, 0.003, NOTE, ha="center", va="bottom", color="red", fontsize=9,
             fontweight="bold")


def analyse(split, config):
    samples = load_split(split, allow_test=split == "test")
    candidate_sets, scores = score_candidates(samples, config)
    cutoff = config["cutoff"]
    images = []
    for (name, image, mask), c, s in zip(samples, candidate_sets, scores):
        _, components = candidates(image, mask, config["candidate_method"],
                                   config["candidate_threshold"])
        assert np.array_equal(components["areas"], c["components"]["areas"])
        targets, kept = classify_targets(components, s, cutoff)
        _, _, gt_stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        for t in targets:
            t["area"] = int(gt_stats[t["target"] + 1, cv2.CC_STAT_AREA])
            t["size"] = int(max(gt_stats[t["target"] + 1, cv2.CC_STAT_WIDTH],
                                gt_stats[t["target"] + 1, cv2.CC_STAT_HEIGHT]))
            t["centre"] = components["gt_centroids"][t["target"]]
        images.append({"name": name, "image": image, "mask": mask, "components": components,
                       "scores": s, "kept": kept, "targets": targets,
                       "false_alarms": false_alarm_ids(components, s, cutoff)})
    return images


def draw_overlay(ax, item, x0=0, y0=0, x1=None, y1=None, show_rejected=True, label_scores=True):
    """Image crop with GT (green), kept candidates (red), rejected candidates (orange)."""
    image, mask = item["image"], item["mask"]
    labels, scores = item["components"]["labels"], item["scores"]
    x1 = image.shape[1] if x1 is None else x1
    y1 = image.shape[0] if y1 is None else y1
    ax.imshow(image[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    crop_labels = labels[y0:y1, x0:x1]
    kept = set((item["kept"] + 1).tolist())
    visible = [v for v in np.unique(crop_labels) if v > 0]
    for v in visible:
        is_kept = v in kept
        if not is_kept and not show_rejected:
            continue
        ax.contour(crop_labels == v, levels=[0.5], colors="red" if is_kept else "orange",
                   linewidths=1.2 if is_kept else 0.7)
        if label_scores and (is_kept or scores[v - 1] >= 0.1):
            ys, xs = np.nonzero(crop_labels == v)
            ax.text(xs.max() + 1, ys.min(), f"{scores[v - 1]:.2f}", fontsize=6,
                    color="red" if is_kept else "orange")
    if mask[y0:y1, x0:x1].any():
        ax.contour(mask[y0:y1, x0:x1], levels=[0.5], colors="lime", linewidths=1.0)
    ax.set_xticks([]), ax.set_yticks([])


def crop_box(item, centre, extent):
    h, w = item["image"].shape
    half = max(32, int(extent))
    cx, cy = int(round(centre[0])), int(round(centre[1]))
    return max(cx - half, 0), max(cy - half, 0), min(cx + half, w), min(cy + half, h)


def figure_correct(images, split):
    clean = [it for it in images if it["targets"]
             and all(t["detected"] for t in it["targets"]) and len(it["false_alarms"]) == 0]
    pool = clean if len(clean) >= 6 else [it for it in images
                                          if all(t["detected"] for t in it["targets"])]
    chosen = [pool[i] for i in np.linspace(0, len(pool) - 1, 6).astype(int)]
    fig, axes = plt.subplots(6, 3, figsize=(10, 19))
    for row, item in zip(axes, chosen):
        row[0].imshow(item["image"], cmap="gray", vmin=0, vmax=255)
        row[0].set_title(item["name"], fontsize=8)
        row[0].set_xticks([]), row[0].set_yticks([])
        row[1].imshow(item["image"], cmap="gray", vmin=0, vmax=255)
        row[1].contour(item["mask"], levels=[0.5], colors="lime", linewidths=1.0)
        for t in item["targets"]:
            row[1].add_patch(plt.Circle(t["centre"], 12, fill=False, color="lime", lw=1))
        row[1].set_title(f"ground truth ({len(item['targets'])} targets)", fontsize=8)
        row[1].set_xticks([]), row[1].set_yticks([])
        draw_overlay(row[2], item, show_rejected=False)
        for k in item["kept"]:
            row[2].add_patch(plt.Circle(item["components"]["centroids"][k], 12, fill=False,
                                        color="red", lw=1))
        row[2].set_title(f"surviving candidates ({len(item['kept'])}), score >= cutoff", fontsize=8)
    fig.suptitle(f"{split}: correct detections at cutoff 0.8 (green = GT, red = kept candidate)",
                 fontsize=10)
    mark(fig)
    fig.tight_layout(rect=(0, 0.015, 1, 0.98))
    path = OUT / f"correct_{split}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def figure_misses(images, split):
    misses = [(it, t) for it in images for t in it["targets"] if not t["detected"]]
    paths = []
    for cause in CAUSES:
        group = [(it, t) for it, t in misses if t["cause"] == cause]
        if not group:
            continue
        cols = 4
        rows = math.ceil(len(group) / cols)
        fig, axes = plt.subplots(rows, cols * 2, figsize=(cols * 4.4, rows * 2.5 + 0.8),
                                 squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for k, (item, t) in enumerate(group):
            r, c = divmod(k, cols)
            box = crop_box(item, t["centre"], 1.5 * max(t["size"], 20))
            raw, over = axes[r, 2 * c], axes[r, 2 * c + 1]
            raw.axis("on"), over.axis("on")
            raw.imshow(item["image"][box[1]:box[3], box[0]:box[2]], cmap="gray", vmin=0,
                       vmax=255, interpolation="nearest")
            raw.set_xticks([]), raw.set_yticks([])
            draw_overlay(over, item, box[0], box[1], box[2], box[3])
            cx, cy = t["centre"][0] - box[0], t["centre"][1] - box[1]
            over.add_patch(plt.Circle((cx, cy), 3, fill=False, color="cyan", lw=1))
            score = "" if math.isnan(t["near_score"]) else f", near score {t['near_score']:.2f}"
            raw.set_title(f"{item['name']}", fontsize=7)
            over.set_title(f"GT area {t['area']} px{score}", fontsize=7)
        fig.suptitle(f"{split} misses: {cause} ({len(group)})  |  green = GT, red = kept, "
                     f"orange = rejected (score), cyan = 3 px radius", fontsize=9)
        mark(fig)
        fig.tight_layout(rect=(0, 0.02, 1, 0.97))
        path = OUT / f"misses_{split}_{cause.replace(' ', '_').replace('>', 'gt')}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths


def figure_false_alarms(images):
    alarms = [(it, k) for it in images for k in it["false_alarms"]]
    alarms.sort(key=lambda a: -a[0]["components"]["areas"][a[1]])
    paths = []
    for page in range(math.ceil(len(alarms) / FA_PER_PAGE)):
        chunk = alarms[page * FA_PER_PAGE:(page + 1) * FA_PER_PAGE]
        cols = 6
        rows = math.ceil(len(chunk) / cols)
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.3, rows * 2.5 + 0.8), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for n, (item, k) in enumerate(chunk):
            ax = axes.ravel()[n]
            ax.axis("on")
            stats = item["components"]["stats"][k]
            box = crop_box(item, item["components"]["centroids"][k], 1.5 * max(stats[2], stats[3], 20))
            draw_overlay(ax, item, *box, label_scores=False)
            ax.set_title(f"{item['name']}\narea {item['components']['areas'][k]} px, "
                         f"score {item['scores'][k]:.3f}", fontsize=7)
        fig.suptitle(f"test false alarms at cutoff 0.8 (page {page + 1}; largest first) | "
                     f"red = kept candidate, green = GT", fontsize=9)
        mark(fig)
        fig.tight_layout(rect=(0, 0.02, 1, 0.96))
        path = OUT / f"false_alarms_test_{page + 1}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        paths.append(path)
    return paths, alarms


def figure_special(images):
    item = next(it for it in images if it["name"] == SPECIAL)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(item["image"], cmap="gray", vmin=0, vmax=255)
    axes[0].set_title(f"{SPECIAL} (test)", fontsize=10)
    axes[0].set_xticks([]), axes[0].set_yticks([])
    draw_overlay(axes[1], item)
    for t in item["targets"]:
        color = "lime" if t["detected"] else "cyan"
        axes[1].add_patch(plt.Circle(t["centre"], 9, fill=False, color=color, lw=1.2))
        if not t["detected"]:
            score = "" if math.isnan(t["near_score"]) else f" ({t['near_score']:.2f})"
            axes[1].text(t["centre"][0] + 10, t["centre"][1] + 4, t["cause"] + score,
                         color="cyan", fontsize=7)
    detected = sum(t["detected"] for t in item["targets"])
    axes[1].set_title(f"{detected}/{len(item['targets'])} detected | green circle = detected GT, "
                      f"cyan = missed (cause, best nearby score)\nred = kept candidate, "
                      f"orange = rejected candidate (score)", fontsize=9)
    mark(fig)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path = OUT / "misc_284_test.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path, item


def write_csv(rows, path):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = load_config("outputs/final_config.json")
    results = {split: analyse(split, config) for split in ("val", "test")}

    print(f"Frozen pipeline, cutoff {config['cutoff']}. Misses per cause:")
    print(f"{'split':5s} {'targets':>7} {'detected':>8} " + " ".join(f"{c:>24s}" for c in CAUSES)
          + f" {'FA comps':>8} {'FA pixels':>9}")
    for split, images in results.items():
        targets = [t for it in images for t in it["targets"]]
        counts = {c: sum(t["cause"] == c for t in targets) for c in CAUSES}
        n_fa = sum(len(it["false_alarms"]) for it in images)
        fa_px = sum(int(it["components"]["areas"][it["false_alarms"]].sum()) for it in images)
        print(f"{split:5s} {len(targets):>7} {sum(t['detected'] for t in targets):>8} "
              + " ".join(f"{counts[c]:>24d}" for c in CAUSES) + f" {n_fa:>8} {fa_px:>9}")
        write_csv([{"image": it["name"], "target": t["target"], "gt_area": t["area"],
                    "cause": t["cause"], "near_score": t["near_score"]}
                   for it in images for t in it["targets"] if not t["detected"]],
                  OUT / f"misses_{split}.csv")
        figure_correct(images, split)
        figure_misses(images, split)

    fa_paths, alarms = figure_false_alarms(results["test"])
    write_csv([{"image": it["name"], "area": int(it["components"]["areas"][k]),
                "score": float(it["scores"][k])} for it, k in alarms],
              OUT / "false_alarms_test.csv")
    areas = np.array([it["components"]["areas"][k] for it, k in alarms])
    fa_scores = np.array([it["scores"][k] for it, k in alarms])
    print(f"\nTest false alarms: {len(alarms)} components in "
          f"{len({it['name'] for it, _ in alarms})} images; area median {np.median(areas):.0f} px "
          f"(max {areas.max()}), largest 5 hold {areas[:5].sum() / areas.sum():.0%} of FA pixels; "
          f"score median {np.median(fa_scores):.3f}")

    _, special = figure_special(results["test"])
    print(f"\n{SPECIAL}: {sum(t['detected'] for t in special['targets'])}/"
          f"{len(special['targets'])} detected")
    for t in special["targets"]:
        print(f"  target {t['target']}: area {t['area']:4d} px, "
              f"{'detected' if t['detected'] else t['cause']}, near score {t['near_score']:.3f}")
    print(f"\nFigures in {OUT}: {sorted(p.name for p in OUT.glob('*.png'))}")


if __name__ == "__main__":
    main()

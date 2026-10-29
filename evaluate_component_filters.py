
from pathlib import Path
import csv

import cv2
import numpy as np

from src.detector import calculate_local_contrast
from src.evaluation import evaluate_prediction


IMAGE_DIR = Path("data/images")
MASK_DIR = Path("data/masks")
OUTPUT_DIR = Path("outputs/metrics")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [20, 40]
MIN_MEAN_CONTRASTS = [20, 25, 30, 35, 40, 45]
MAX_ASPECT_RATIOS = [2, 3, 4, None]

WINDOW_SIZE = 15
CONNECTIVITY = 8

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def get_pairs():
    masks_by_stem = {}

    for path in MASK_DIR.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.name.startswith(("._", ".")):
            continue

        stem = path.stem.lower()
        if stem.endswith("_pixels0"):
            stem = stem[:-len("_pixels0")]

        masks_by_stem[stem] = path

    pairs = []
    for image_path in sorted(IMAGE_DIR.iterdir()):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in EXTENSIONS:
            continue
        if image_path.name.startswith(("._", ".")):
            continue

        mask_path = masks_by_stem.get(image_path.stem.lower())
        if mask_path is not None:
            pairs.append((image_path, mask_path))

    return pairs


def filter_components(prediction, contrast, min_mean_contrast=None,
                      max_aspect_ratio=None):
    """Keep components that pass the requested component-level filters."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        prediction.astype(np.uint8),
        connectivity=CONNECTIVITY,
    )

    filtered = np.zeros_like(prediction, dtype=bool)

    for component_id in range(1, count):
        x, y, width, height, area = stats[component_id]

        component = labels == component_id
        values = contrast[component]

        mean_contrast = float(values.mean())
        aspect_ratio = (
            max(width, height) / max(1, min(width, height))
        )

        if (
            min_mean_contrast is not None
            and mean_contrast < min_mean_contrast
        ):
            continue

        if (
            max_aspect_ratio is not None
            and aspect_ratio > max_aspect_ratio
        ):
            continue

        filtered[component] = True

    return filtered


def make_configs():
    configs = [{
        "name": "baseline",
        "min_mean_contrast": None,
        "max_aspect_ratio": None,
    }]

    for cutoff in MIN_MEAN_CONTRASTS:
        configs.append({
            "name": f"mean_contrast_{cutoff}",
            "min_mean_contrast": cutoff,
            "max_aspect_ratio": None,
        })

    for limit in MAX_ASPECT_RATIOS:
        if limit is None:
            continue
        configs.append({
            "name": f"aspect_ratio_{limit}",
            "min_mean_contrast": None,
            "max_aspect_ratio": limit,
        })

    for cutoff in MIN_MEAN_CONTRASTS:
        for limit in MAX_ASPECT_RATIOS:
            if limit is None:
                continue
            configs.append({
                "name": f"contrast_{cutoff}_aspect_{limit}",
                "min_mean_contrast": cutoff,
                "max_aspect_ratio": limit,
            })

    return configs


def main():
    pairs = get_pairs()
    if not pairs:
        raise RuntimeError("No image-mask pairs found.")

    configs = make_configs()
    rows = []

    print(f"Matched pairs: {len(pairs)}")
    print(f"Configurations: {len(configs)} per threshold")
    print(f"Thresholds: {THRESHOLDS}")

    for threshold in THRESHOLDS:
        totals = {
            config["name"]: {
                "TP": 0, "FP": 0, "FN": 0, "TN": 0,
                "images": 0, "zero_predictions": 0,
                "per_image_f1": [],
            }
            for config in configs
        }

        for image_path, mask_path in pairs:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:
                print(f"Skipping unreadable pair: {image_path.name}")
                continue

            if image.shape != mask.shape:
                print(f"Skipping dimension mismatch: {image_path.name}")
                continue

            ground_truth = mask > 0

            contrast = calculate_local_contrast(
                image, window_size=WINDOW_SIZE
            )
            raw_prediction = contrast > threshold

            for config in configs:
                if config["name"] == "baseline":
                    prediction = raw_prediction
                else:
                    prediction = filter_components(
                        raw_prediction,
                        contrast,
                        min_mean_contrast=config["min_mean_contrast"],
                        max_aspect_ratio=config["max_aspect_ratio"],
                    )

                metrics = evaluate_prediction(prediction, ground_truth)
                bucket = totals[config["name"]]

                for key in ("TP", "FP", "FN", "TN"):
                    bucket[key] += metrics[key]

                bucket["images"] += 1
                bucket["per_image_f1"].append(metrics["f1"])

                if metrics["predicted_pixels"] == 0:
                    bucket["zero_predictions"] += 1

        for config in configs:
            bucket = totals[config["name"]]

            tp, fp = bucket["TP"], bucket["FP"]
            fn, tn = bucket["FN"], bucket["TN"]

            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall else 0.0
            )

            row = {
                "threshold": threshold,
                "configuration": config["name"],
                "min_mean_contrast": config["min_mean_contrast"],
                "max_aspect_ratio": config["max_aspect_ratio"],
                "evaluated_images": bucket["images"],
                "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                "pooled_precision": precision,
                "pooled_recall": recall,
                "pooled_f1": f1,
                "mean_per_image_f1": (
                    float(np.mean(bucket["per_image_f1"]))
                    if bucket["per_image_f1"] else 0.0
                ),
                "zero_prediction_images": bucket["zero_predictions"],
            }
            rows.append(row)

            print(
                f"threshold={threshold} | {config['name']:27s} | "
                f"P={precision:.4f} R={recall:.4f} F1={f1:.4f} | "
                f"mean_image_F1={row['mean_per_image_f1']:.4f} | "
                f"TP={tp} FP={fp} FN={fn}"
            )

    output_path = OUTPUT_DIR / "component_filter_sweep.csv"

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved results: {output_path.resolve()}")


if __name__ == "__main__":
    main()

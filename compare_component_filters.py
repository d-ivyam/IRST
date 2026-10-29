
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

THRESHOLD = 20
WINDOW_SIZE = 15
CONNECTIVITY = 8

CONFIGS = [
    {"name": "baseline", "min_mean_contrast": None, "max_aspect_ratio": None},
    {"name": "contrast_only_40", "min_mean_contrast": 40, "max_aspect_ratio": None},
    {"name": "aspect_only_3", "min_mean_contrast": None, "max_aspect_ratio": 3},
    {"name": "combined_40_3", "min_mean_contrast": 40, "max_aspect_ratio": 3},
]

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_pairs():
    masks = {}

    for path in MASK_DIR.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.name.startswith(("._", ".")):
            continue

        stem = path.stem.lower()
        if stem.endswith("_pixels0"):
            stem = stem[:-len("_pixels0")]
        masks[stem] = path

    pairs = []

    for image_path in sorted(IMAGE_DIR.iterdir()):
        if not image_path.is_file() or image_path.suffix.lower() not in EXTENSIONS:
            continue
        if image_path.name.startswith(("._", ".")):
            continue

        mask_path = masks.get(image_path.stem.lower())
        if mask_path:
            pairs.append((image_path, mask_path))

    return pairs


def apply_filter(raw_prediction, contrast, min_mean_contrast, max_aspect_ratio):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_prediction.astype(np.uint8),
        connectivity=CONNECTIVITY,
    )

    filtered = np.zeros_like(raw_prediction, dtype=bool)

    for component_id in range(1, count):
        x, y, width, height, _ = stats[component_id]
        component = labels == component_id

        mean_contrast = float(contrast[component].mean())
        aspect_ratio = max(width, height) / max(1, min(width, height))

        if min_mean_contrast is not None and mean_contrast < min_mean_contrast:
            continue

        if max_aspect_ratio is not None and aspect_ratio > max_aspect_ratio:
            continue

        filtered[component] = True

    return filtered


def main():
    pairs = find_pairs()
    if not pairs:
        raise RuntimeError("No image-mask pairs found.")

    totals = {
        config["name"]: {
            "TP": 0, "FP": 0, "FN": 0, "TN": 0,
            "per_image_f1": [],
            "zero_predictions": 0,
            "images": 0,
        }
        for config in CONFIGS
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

        gt = mask > 0
        contrast = calculate_local_contrast(image, WINDOW_SIZE)
        raw_prediction = contrast > THRESHOLD

        for config in CONFIGS:
            if config["name"] == "baseline":
                prediction = raw_prediction
            else:
                prediction = apply_filter(
                    raw_prediction,
                    contrast,
                    config["min_mean_contrast"],
                    config["max_aspect_ratio"],
                )

            metrics = evaluate_prediction(prediction, gt)
            bucket = totals[config["name"]]

            for key in ("TP", "FP", "FN", "TN"):
                bucket[key] += metrics[key]

            bucket["per_image_f1"].append(metrics["f1"])
            bucket["images"] += 1

            if metrics["predicted_pixels"] == 0:
                bucket["zero_predictions"] += 1

    results = []

    for config in CONFIGS:
        bucket = totals[config["name"]]
        tp, fp, fn = bucket["TP"], bucket["FP"], bucket["FN"]

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        results.append({
            "configuration": config["name"],
            "threshold": THRESHOLD,
            "evaluated_images": bucket["images"],
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": bucket["TN"],
            "pooled_precision": precision,
            "pooled_recall": recall,
            "pooled_f1": f1,
            "mean_per_image_f1": (
                float(np.mean(bucket["per_image_f1"]))
                if bucket["per_image_f1"] else 0.0
            ),
            "zero_prediction_images": bucket["zero_predictions"],
        })

    print("\nFILTER COMPARISON")
    print("=" * 105)

    for row in results:
        print(
            f"{row['configuration']:20s} | "
            f"P={row['pooled_precision']:.4f} "
            f"R={row['pooled_recall']:.4f} "
            f"F1={row['pooled_f1']:.4f} "
            f"MeanF1={row['mean_per_image_f1']:.4f} "
            f"TP={row['TP']} FP={row['FP']} FN={row['FN']} "
            f"ZeroPred={row['zero_prediction_images']}"
        )

    output_path = OUTPUT_DIR / "component_filter_comparison.csv"

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print(f"\nSaved: {output_path.resolve()}")


if __name__ == "__main__":
    main()

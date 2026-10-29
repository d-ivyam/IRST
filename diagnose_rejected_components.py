
from pathlib import Path
import csv

import cv2
import numpy as np

from src.detector import calculate_local_contrast


IMAGE_DIR = Path("data/images")
MASK_DIR = Path("data/masks")
OUTPUT_DIR = Path("outputs/diagnostics/rejected_components")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 20
MIN_MEAN_CONTRAST = 30
MAX_ASPECT_RATIO = 3
WINDOW_SIZE = 15
CONNECTIVITY = 8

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


def main():
    component_rows = []
    image_rows = []

    for image_path, mask_path in find_pairs():
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None or image.shape != mask.shape:
            print(f"Skipping unreadable/mismatched pair: {image_path.name}")
            continue

        gt = mask > 0
        contrast = calculate_local_contrast(image, WINDOW_SIZE)
        prediction = contrast > THRESHOLD

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            prediction.astype(np.uint8),
            connectivity=CONNECTIVITY,
        )

        image_rejected_tp = 0
        image_rejected_fp = 0
        reason_counts = {
            "low_mean_contrast": 0,
            "high_aspect_ratio": 0,
            "both": 0,
        }

        for component_id in range(1, count):
            x, y, width, height, area = stats[component_id]
            component = labels == component_id

            values = contrast[component]
            mean_contrast = float(values.mean())
            aspect_ratio = max(width, height) / max(1, min(width, height))

            low_contrast = mean_contrast < MIN_MEAN_CONTRAST
            high_aspect = aspect_ratio > MAX_ASPECT_RATIO

            if not low_contrast and not high_aspect:
                continue

            if low_contrast and high_aspect:
                reason = "both"
            elif low_contrast:
                reason = "low_mean_contrast"
            else:
                reason = "high_aspect_ratio"

            target_pixels = int(np.count_nonzero(component & gt))
            false_positive_pixels = int(area - target_pixels)

            reason_counts[reason] += 1
            image_rejected_tp += target_pixels
            image_rejected_fp += false_positive_pixels

            component_rows.append({
                "image": image_path.name,
                "component_id": component_id,
                "area": int(area),
                "x": int(x),
                "y": int(y),
                "width": int(width),
                "height": int(height),
                "mean_contrast": round(mean_contrast, 4),
                "peak_contrast": round(float(values.max()), 4),
                "aspect_ratio": round(aspect_ratio, 4),
                "rejection_reason": reason,
                "target_pixels_lost": target_pixels,
                "false_positive_pixels_removed": false_positive_pixels,
            })

        raw_tp = int(np.count_nonzero(prediction & gt))
        raw_fp = int(np.count_nonzero(prediction & ~gt))

        image_rows.append({
            "image": image_path.name,
            "ground_truth_pixels": int(gt.sum()),
            "raw_TP": raw_tp,
            "raw_FP": raw_fp,
            "rejected_target_pixels": image_rejected_tp,
            "rejected_false_positive_pixels": image_rejected_fp,
            "rejected_low_contrast_components": reason_counts["low_mean_contrast"],
            "rejected_high_aspect_components": reason_counts["high_aspect_ratio"],
            "rejected_both_components": reason_counts["both"],
        })

    component_path = OUTPUT_DIR / "rejected_component_details.csv"
    image_path = OUTPUT_DIR / "rejected_component_image_summary.csv"

    component_fields = [
        "image", "component_id", "area", "x", "y", "width", "height",
        "mean_contrast", "peak_contrast", "aspect_ratio",
        "rejection_reason", "target_pixels_lost",
        "false_positive_pixels_removed",
    ]

    image_fields = [
        "image", "ground_truth_pixels", "raw_TP", "raw_FP",
        "rejected_target_pixels", "rejected_false_positive_pixels",
        "rejected_low_contrast_components",
        "rejected_high_aspect_components", "rejected_both_components",
    ]

    with component_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=component_fields)
        writer.writeheader()
        writer.writerows(component_rows)

    with image_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=image_fields)
        writer.writeheader()
        writer.writerows(image_rows)

    print(f"Evaluated images: {len(image_rows)}")
    print(f"Rejected components: {len(component_rows)}")
    print(f"Rejected components by reason:")

    for reason in ("low_mean_contrast", "high_aspect_ratio", "both"):
        selected = [
            row for row in component_rows
            if row["rejection_reason"] == reason
        ]
        print(
            f"  {reason}: {len(selected)} components, "
            f"{sum(r['target_pixels_lost'] for r in selected)} target pixels lost, "
            f"{sum(r['false_positive_pixels_removed'] for r in selected)} "
            f"false-positive pixels removed"
        )

    print(f"\nComponent report: {component_path.resolve()}")
    print(f"Image summary:    {image_path.resolve()}")


if __name__ == "__main__":
    main()

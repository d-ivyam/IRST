
from pathlib import Path
import csv

import cv2
import numpy as np

from src.detector import calculate_local_contrast


IMAGE_DIR = Path("data/images")
MASK_DIR = Path("data/masks")
OUTPUT_DIR = Path("outputs/diagnostics/filtered_images_c30_ar3")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLD = 20
MIN_MEAN_CONTRAST = 30
MAX_ASPECT_RATIO = 3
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
        if not image_path.is_file() or image_path.suffix.lower() not in EXTENSIONS:
            continue
        if image_path.name.startswith(("._", ".")):
            continue

        mask_path = masks_by_stem.get(image_path.stem.lower())
        if mask_path is not None:
            pairs.append((image_path, mask_path))

    return pairs


def apply_component_filter(raw_prediction, contrast):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        raw_prediction.astype(np.uint8),
        connectivity=CONNECTIVITY,
    )

    filtered = np.zeros_like(raw_prediction, dtype=bool)
    rejected_components = []

    for component_id in range(1, count):
        x, y, width, height, area = stats[component_id]
        component = labels == component_id

        mean_contrast = float(contrast[component].mean())
        aspect_ratio = max(width, height) / max(1, min(width, height))

        reasons = []
        if mean_contrast < MIN_MEAN_CONTRAST:
            reasons.append("low_mean_contrast")
        if aspect_ratio > MAX_ASPECT_RATIO:
            reasons.append("high_aspect_ratio")

        if reasons:
            rejected_components.append({
                "area": int(area),
                "mean_contrast": mean_contrast,
                "aspect_ratio": aspect_ratio,
                "reason": "+".join(reasons),
                "x": int(x),
                "y": int(y),
                "width": int(width),
                "height": int(height),
            })
        else:
            filtered[component] = True

    return filtered, rejected_components


def main():
    rows = []

    for image_path, mask_path in get_pairs():
        image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            print(f"Skipping unreadable pair: {image_path.name}")
            continue

        if image.shape != mask.shape:
            print(f"Skipping dimension mismatch: {image_path.name}")
            continue

        ground_truth = mask > 0
        contrast = calculate_local_contrast(image, WINDOW_SIZE)
        raw_prediction = contrast > THRESHOLD

        filtered, rejected = apply_component_filter(
            raw_prediction, contrast
        )

        raw_tp = int(np.count_nonzero(raw_prediction & ground_truth))
        filtered_tp = int(np.count_nonzero(filtered & ground_truth))
        raw_fp = int(np.count_nonzero(raw_prediction & ~ground_truth))
        filtered_fp = int(np.count_nonzero(filtered & ~ground_truth))
        gt_pixels = int(ground_truth.sum())

        row = {
            "image": image_path.name,
            "ground_truth_pixels": gt_pixels,
            "raw_predicted_pixels": int(raw_prediction.sum()),
            "filtered_predicted_pixels": int(filtered.sum()),
            "raw_TP": raw_tp,
            "filtered_TP": filtered_tp,
            "raw_FP": raw_fp,
            "filtered_FP": filtered_fp,
            "raw_FN": gt_pixels - raw_tp,
            "filtered_FN": gt_pixels - filtered_tp,
            "rejected_component_count": len(rejected),
            "rejected_component_pixels": sum(c["area"] for c in rejected),
            "zero_predictions_after_filter": not bool(filtered.any()),
        }
        rows.append(row)

        # Save images that lose all predictions or lose any true-positive pixels.
        if not filtered.any() or filtered_tp < raw_tp:
            overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            overlay[ground_truth] = (0, 255, 0)
            overlay[raw_prediction] = (0, 0, 255)
            overlay[filtered] = (255, 0, 0)

            out_path = OUTPUT_DIR / image_path.name
            cv2.imwrite(str(out_path), overlay)

    csv_path = OUTPUT_DIR / "filtered_image_diagnostics.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    zero_rows = [r for r in rows if r["zero_predictions_after_filter"]]
    lost_tp_rows = [r for r in rows if r["filtered_TP"] < r["raw_TP"]]

    print(f"\nEvaluated images: {len(rows)}")
    print(f"Images with zero predictions after filter: {len(zero_rows)}")
    print(f"Images losing true-positive pixels: {len(lost_tp_rows)}")

    print("\nFirst 30 images with zero predictions:")
    for row in zero_rows[:30]:
        print(
            f"{row['image']}: GT={row['ground_truth_pixels']}, "
            f"raw TP={row['raw_TP']}, filtered TP={row['filtered_TP']}, "
            f"raw FP={row['raw_FP']}, filtered FP={row['filtered_FP']}"
        )

    print(f"\nDetailed report: {csv_path.resolve()}")
    print(f"Diagnostic overlays: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()

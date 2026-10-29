
from pathlib import Path
import csv

import cv2
import numpy as np

from src.detector import calculate_local_contrast


IMAGE_DIR = Path("data/images")
MASK_DIR = Path("data/masks")
OUTPUT_DIR = Path("outputs/diagnostics/components")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_NAMES = [
    "Misc_123.png",
    "Misc_47.png",
    "Misc_104.png",
    "Misc_97.png",
]

THRESHOLDS = [20, 40]
WINDOW_SIZE = 15
CONNECTIVITY = 8


def analyze_image(image_path, mask_path, threshold):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        raise RuntimeError(f"Could not load {image_path.name} or its mask.")

    if image.shape != mask.shape:
        raise ValueError(
            f"Shape mismatch for {image_path.name}: "
            f"image={image.shape}, mask={mask.shape}"
        )

    ground_truth = mask > 0
    contrast = calculate_local_contrast(image, WINDOW_SIZE)
    prediction = contrast > threshold

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        prediction.astype(np.uint8),
        connectivity=CONNECTIVITY,
    )

    rows = []

    for component_id in range(1, count):
        x, y, width, height, area = stats[component_id]
        component = labels == component_id

        target_pixels = int(np.count_nonzero(component & ground_truth))
        gt_pixels_in_box = int(
            np.count_nonzero(
                ground_truth[
                    y:y + height,
                    x:x + width
                ]
            )
        )

        values = contrast[component]

        rows.append({
            "image": image_path.name,
            "threshold": threshold,
            "component_id": component_id,
            "area": int(area),
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "aspect_ratio": round(
                max(width, height) / max(1, min(width, height)), 4
            ),
            "peak_contrast": round(float(values.max()), 4),
            "mean_contrast": round(float(values.mean()), 4),
            "target_pixels_inside_component": target_pixels,
            "ground_truth_pixels_inside_bbox": gt_pixels_in_box,
            "overlaps_target": target_pixels > 0,
        })

    # Save a visualization of every predicted component.
    component_map = np.zeros_like(image)
    component_map[prediction] = 255

    visualization_path = (
        OUTPUT_DIR
        / f"{image_path.stem}_threshold_{threshold}.png"
    )

    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay[prediction] = (0, 0, 255)
    overlay[ground_truth] = (0, 255, 0)

    cv2.imwrite(str(visualization_path), overlay)

    return rows, {
        "image": image_path.name,
        "threshold": threshold,
        "predicted_components": count - 1,
        "predicted_pixels": int(prediction.sum()),
        "ground_truth_pixels": int(ground_truth.sum()),
        "components_overlapping_target": sum(
            row["overlaps_target"] for row in rows
        ),
        "components_without_target_overlap": sum(
            not row["overlaps_target"] for row in rows
        ),
        "visualization": str(visualization_path),
    }


def main():
    all_rows = []
    summary_rows = []

    for image_name in IMAGE_NAMES:
        image_path = IMAGE_DIR / image_name
        mask_path = MASK_DIR / f"{Path(image_name).stem}_pixels0.png"

        if not image_path.exists():
            print(f"Skipping missing image: {image_path}")
            continue

        if not mask_path.exists():
            print(f"Skipping missing mask: {mask_path}")
            continue

        for threshold in THRESHOLDS:
            rows, summary = analyze_image(
                image_path,
                mask_path,
                threshold,
            )

            all_rows.extend(rows)
            summary_rows.append(summary)

            print(
                f"{image_name} | threshold={threshold} | "
                f"components={summary['predicted_components']} | "
                f"predicted_pixels={summary['predicted_pixels']} | "
                f"components overlapping target="
                f"{summary['components_overlapping_target']} | "
                f"components without target overlap="
                f"{summary['components_without_target_overlap']}"
            )

    component_csv = OUTPUT_DIR / "component_details.csv"
    summary_csv = OUTPUT_DIR / "component_summary.csv"

    component_fields = [
        "image", "threshold", "component_id", "area",
        "x", "y", "width", "height", "aspect_ratio",
        "peak_contrast", "mean_contrast",
        "target_pixels_inside_component",
        "ground_truth_pixels_inside_bbox", "overlaps_target",
    ]

    summary_fields = [
        "image", "threshold", "predicted_components",
        "predicted_pixels", "ground_truth_pixels",
        "components_overlapping_target",
        "components_without_target_overlap", "visualization",
    ]

    with component_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=component_fields)
        writer.writeheader()
        writer.writerows(all_rows)

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nComponent details: {component_csv.resolve()}")
    print(f"Component summary: {summary_csv.resolve()}")
    print(f"Visualizations: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()

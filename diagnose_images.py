
from pathlib import Path
import csv

import cv2
import numpy as np

from src.detector import detect_targets
from src.evaluation import evaluate_prediction
from src.visualization import save_diagnostic


DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs") / "diagnostics"

IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"

IMAGE_NAMES = [
    "Misc_123.png",
    "Misc_47.png",
    "Misc_104.png",
    "Misc_416.png",
    "Misc_424.png",
    "Misc_97.png",
    "Misc_111.png",
]

THRESHOLD = 40
WINDOW_SIZE = 15
MARGINS = [0, 8]


def load_grayscale(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not read: {path.resolve()}")

    return image


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for image_name in IMAGE_NAMES:
        image_path = IMAGE_DIR / image_name
        mask_path = MASK_DIR / f"{Path(image_name).stem}_pixels0.png"

        if not image_path.exists() or not mask_path.exists():
            print(f"Missing image or mask: {image_name}")
            continue

        image = load_grayscale(image_path)
        mask_image = load_grayscale(mask_path)

        print(f"\n{'=' * 60}")
        print(image_name)
        print(f"Image shape: {image.shape}")
        print(f"Mask shape:  {mask_image.shape}")

        if image.shape != mask_image.shape:
            print(
                "SKIPPED: image and mask dimensions differ. "
                "No resizing was performed."
            )
            rows.append({
                "image": image_name,
                "status": "dimension_mismatch",
                "image_height": image.shape[0],
                "image_width": image.shape[1],
                "mask_height": mask_image.shape[0],
                "mask_width": mask_image.shape[1],
            })
            continue

        ground_truth = mask_image > 0

        for margin in MARGINS:
            result = detect_targets(
                image,
                threshold=THRESHOLD,
                window_size=WINDOW_SIZE,
                border_margin=margin,
            )

            metrics = evaluate_prediction(
                result["prediction"], ground_truth
            )

            row = {
                "image": image_name,
                "status": "evaluated",
                "threshold": THRESHOLD,
                "window_size": WINDOW_SIZE,
                "border_margin": margin,
                **metrics,
            }
            rows.append(row)

            print(
                f"margin={margin}: "
                f"TP={metrics['TP']}, FP={metrics['FP']}, "
                f"FN={metrics['FN']}, "
                f"precision={metrics['precision']:.4f}, "
                f"recall={metrics['recall']:.4f}, "
                f"F1={metrics['f1']:.4f}"
            )

            if margin == 8:
                save_diagnostic(
                    image=image,
                    ground_truth=ground_truth,
                    detection=result,
                    output_path=OUTPUT_DIR / f"{Path(image_name).stem}.png",
                    title=(
                        f"{image_name} | threshold={THRESHOLD}, "
                        f"window={WINDOW_SIZE}, margin={margin}"
                    ),
                )

    # Export all diagnostic metrics.
    csv_path = OUTPUT_DIR / "diagnostic_metrics.csv"

    if rows:
        fieldnames = sorted({key for row in rows for key in row})

        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"\nSaved metrics: {csv_path.resolve()}")

    print(f"Diagnostic images saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()

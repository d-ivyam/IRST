
from pathlib import Path
import re

import cv2
import numpy as np
import pandas as pd

DATA_DIR = Path("data")
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_WINDOW = (15, 15)
THRESHOLDS = [20, 30, 40]
BORDER_MARGINS = [0, 3, 5, 8]


def load_grayscale(path):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load {path}")
    return image


def calculate_local_contrast(image):
    local_mean = cv2.blur(image, LOCAL_WINDOW)
    difference = image.astype(np.float32) - local_mean.astype(np.float32)
    return np.maximum(difference, 0)


def suppress_border(prediction, margin):
    if margin == 0:
        return prediction.copy()

    filtered = prediction.copy()
    filtered[:margin, :] = False
    filtered[-margin:, :] = False
    filtered[:, :margin] = False
    filtered[:, -margin:] = False
    return filtered


def evaluate(prediction, mask):
    tp = int(np.count_nonzero(prediction & mask))
    fp = int(np.count_nonzero(prediction & ~mask))
    fn = int(np.count_nonzero(~prediction & mask))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Predicted": int(np.count_nonzero(prediction)),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def find_pairs():
    """Match Misc_1.png with Misc_1_pixels0.png."""
    pairs = []

    for image_path in sorted(IMAGE_DIR.glob("*")):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
            continue

        mask_path = MASK_DIR / f"{image_path.stem}_pixels0.png"

        if mask_path.exists():
            pairs.append((image_path, mask_path))

    return pairs


def main():
    pairs = find_pairs()

    if not pairs:
        raise RuntimeError(
            "No image-mask pairs found. Expected image.png and "
            "image_pixels0.png in the images and masks folders."
        )

    print(f"Found {len(pairs)} image-mask pairs.")

    rows = []

    for image_path, mask_path in pairs:
        image = load_grayscale(image_path)
        mask = load_grayscale(mask_path) > 0

        if image.shape != mask.shape:
            print(f"Skipping mismatched pair: {image_path.name}")
            continue

        contrast = calculate_local_contrast(image)

        for threshold in THRESHOLDS:
            raw_prediction = contrast > threshold

            for margin in BORDER_MARGINS:
                prediction = suppress_border(raw_prediction, margin)
                metrics = evaluate(prediction, mask)

                rows.append({
                    "Image": image_path.name,
                    "Threshold": threshold,
                    "BorderMargin": margin,
                    "AnnotatedPixels": int(np.count_nonzero(mask)),
                    **metrics,
                })

    if not rows:
        raise RuntimeError("No valid image-mask pairs were evaluated.")

    results = pd.DataFrame(rows)

    detailed_path = OUTPUT_DIR / "irst_dataset_detailed.csv"
    results.to_csv(detailed_path, index=False)

    # Pooled metrics: sum counts across images before calculating scores.
    grouped = results.groupby(
        ["Threshold", "BorderMargin"], as_index=False
    ).agg(
        Images=("Image", "nunique"),
        TP=("TP", "sum"),
        FP=("FP", "sum"),
        FN=("FN", "sum"),
        MeanImageF1=("F1", "mean"),
    )

    grouped["Precision"] = (
        grouped["TP"] / (grouped["TP"] + grouped["FP"]).replace(0, np.nan)
    ).fillna(0)

    grouped["Recall"] = (
        grouped["TP"] / (grouped["TP"] + grouped["FN"]).replace(0, np.nan)
    ).fillna(0)

    grouped["F1"] = (
        2 * grouped["Precision"] * grouped["Recall"]
        / (grouped["Precision"] + grouped["Recall"]).replace(0, np.nan)
    ).fillna(0)

    grouped = grouped.sort_values("F1", ascending=False)

    summary_path = OUTPUT_DIR / "irst_dataset_summary.csv"
    grouped.to_csv(summary_path, index=False)

    print("\nDATASET CONFIGURATION COMPARISON")
    print("=" * 105)
    print(grouped.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nBest pooled pixel-level F1 configuration:")
    print(grouped.iloc[0].to_string())

    print(f"\nDetailed results: {detailed_path.resolve()}")
    print(f"Summary results:  {summary_path.resolve()}")


if __name__ == "__main__":
    main()

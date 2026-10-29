from pathlib import Path
import argparse
import csv

import cv2
import numpy as np

from src.detector import calculate_local_contrast, calculate_normalized_contrast
from src.evaluation import (
    evaluate_prediction,
    iou_counts,
    pd_fa_counts,
    pd_overlap_counts,
)


IMAGE_DIR = Path("data/images")
MASK_DIR = Path("data/masks")
OUTPUT_DIR = Path("outputs/metrics")
SPLIT_DIR = Path("outputs/splits")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Images excluded permanently (image and mask dimensions differ).
EXCLUDED_IMAGES = {"misc_111.png"}

THRESHOLDS = [10, 15, 20, 25, 30, 35, 40]
NORM_THRESHOLDS = [1.5, 2, 2.5, 3, 4, 5, 6, 8]  # sigma units
WINDOW_SIZE = 15
MIN_STD = 2.0
MATCH_DISTANCE = 3.0


def load_split(split):
    """Return the set of lowercase image names in a split, or None for 'all'."""
    if split == "all":
        return None
    path = SPLIT_DIR / f"{split}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run make_splits.py first.")
    names = [n.strip() for n in path.read_text(encoding="utf-8").splitlines() if n.strip()]
    return {name.lower() for name in names}


def find_pairs():
    masks = {}
    for path in MASK_DIR.iterdir():
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if path.name.startswith("."):
            continue
        stem = path.stem.lower()
        if stem.endswith("_pixels0"):
            stem = stem[: -len("_pixels0")]
        masks[stem] = path

    pairs = []
    excluded = []
    for image_path in sorted(IMAGE_DIR.iterdir()):
        if not image_path.is_file():
            continue
        if image_path.suffix.lower() not in EXTENSIONS:
            continue
        if image_path.name.startswith("."):
            continue

        if image_path.name.lower() in EXCLUDED_IMAGES:
            excluded.append(image_path.name)
            continue

        mask_path = masks.get(image_path.stem.lower())
        if mask_path is not None:
            pairs.append((image_path, mask_path))

    return pairs, excluded


def load_pair(image_path, mask_path):
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if image is None or mask is None or image.shape != mask.shape:
        return None, None
    return image, mask > 0


def baseline_method(image, threshold):
    """Current detector: positive local contrast > threshold."""
    contrast = calculate_local_contrast(image, WINDOW_SIZE)
    return contrast > threshold


def norm_contrast_method(image, threshold):
    """Local contrast in units of local std > threshold."""
    contrast = calculate_normalized_contrast(image, WINDOW_SIZE, MIN_STD)
    return contrast > threshold


# name -> (method, thresholds, results file prefix)
METHODS = {
    "baseline": (baseline_method, THRESHOLDS, "results_00_baseline"),
    "norm_contrast": (
        norm_contrast_method, NORM_THRESHOLDS, "results_01_norm_contrast"
    ),
}


def evaluate_method(method, parameter, pairs):
    """Evaluate method(image, parameter) -> bool mask over all pairs."""
    inter_sum = 0
    union_sum = 0
    per_image_iou = []

    detected_sum = 0
    targets_sum = 0
    fa_pixels_sum = 0
    pixels_sum = 0

    overlap_detected_sum = 0
    overlap_targets_sum = 0

    tp = fp = fn = 0
    evaluated = 0

    for image_path, mask_path in pairs:
        image, gt = load_pair(image_path, mask_path)
        if image is None:
            print(f"Skipping unreadable/mismatched pair: {image_path.name}")
            continue

        prediction = method(image, parameter)

        inter, union = iou_counts(prediction, gt)
        inter_sum += inter
        union_sum += union
        if union > 0:
            per_image_iou.append(inter / union)

        detected, targets, fa_pixels, pixels = pd_fa_counts(
            prediction, gt, max_distance=MATCH_DISTANCE
        )
        detected_sum += detected
        targets_sum += targets
        fa_pixels_sum += fa_pixels
        pixels_sum += pixels

        overlap_detected, overlap_targets = pd_overlap_counts(prediction, gt)
        overlap_detected_sum += overlap_detected
        overlap_targets_sum += overlap_targets

        pixel_metrics = evaluate_prediction(prediction, gt)
        tp += pixel_metrics["TP"]
        fp += pixel_metrics["FP"]
        fn += pixel_metrics["FN"]

        evaluated += 1

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "images": evaluated,
        "IoU": inter_sum / union_sum if union_sum else 0.0,
        "nIoU": float(np.mean(per_image_iou)) if per_image_iou else 0.0,
        "Pd": detected_sum / targets_sum if targets_sum else 0.0,
        "Pd_overlap": (
            overlap_detected_sum / overlap_targets_sum
            if overlap_targets_sum else 0.0
        ),
        "Fa_x1e6": (
            fa_pixels_sum / pixels_sum * 1e6 if pixels_sum else 0.0
        ),
        "targets": targets_sum,
        "detected": detected_sum,
        "detected_overlap": overlap_detected_sum,
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_f1": f1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", choices=["train", "val", "test", "all"], default="all"
    )
    parser.add_argument(
        "--method", choices=list(METHODS), default="baseline"
    )
    args = parser.parse_args()
    method, thresholds, prefix = METHODS[args.method]

    pairs, excluded = find_pairs()
    if not pairs:
        raise RuntimeError("No image-mask pairs found.")

    split_names = load_split(args.split)
    if split_names is not None:
        pairs = [p for p in pairs if p[0].name.lower() in split_names]
        if len(pairs) != len(split_names):
            raise RuntimeError(
                f"Split '{args.split}' lists {len(split_names)} images "
                f"but only {len(pairs)} matched pairs were found."
            )

    print(f"Method: {args.method}")
    print(f"Split: {args.split}")
    print(f"Matched pairs: {len(pairs)}")
    if excluded:
        print(f"Excluded images: {', '.join(excluded)}")
    print(f"Centroid match distance: {MATCH_DISTANCE} px\n")

    header = (
        f"{'method':14s} {'thr':>4} {'IoU':>7} {'nIoU':>7} "
        f"{'Pd':>7} {'Pd_ovl':>7} {'Fa(x1e-6)':>11} {'pixF1':>7}"
    )
    print(header)
    print("-" * len(header))

    rows = []
    for threshold in thresholds:
        result = evaluate_method(method, threshold, pairs)
        row = {"method": args.method, "threshold": threshold, **result}
        rows.append(row)

        print(
            f"{args.method:14s} {threshold:>4} {result['IoU']:>7.4f} "
            f"{result['nIoU']:>7.4f} {result['Pd']:>7.4f} "
            f"{result['Pd_overlap']:>7.4f} {result['Fa_x1e6']:>11.1f} "
            f"{result['pixel_f1']:>7.4f}"
        )

    suffix = "" if args.split == "all" else f"_{args.split}"
    output_path = OUTPUT_DIR / f"{prefix}{suffix}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved: {output_path.resolve()}")


if __name__ == "__main__":
    main()

from pathlib import Path
import csv
import cv2
import numpy as np

from src.detector import detect_targets
from src.evaluation import evaluate_prediction


DATA_DIR = Path("data")
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"

OUTPUT_DIR = Path("outputs") / "metrics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

THRESHOLDS = [10, 15, 20, 25, 30, 35, 40]
WINDOW_SIZE = 15
BORDER_MARGIN = 0

MASK_SUFFIX = "_pixels0.png"


def find_image_mask_pairs():
    """Match images to masks using their filename stems."""
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR.resolve()}")

    if not MASK_DIR.exists():
        raise FileNotFoundError(f"Mask directory not found: {MASK_DIR.resolve()}")

    mask_files = sorted(
        p for p in MASK_DIR.iterdir()
        if p.is_file()
        and not p.name.startswith(("._", "."))
        and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )

    masks_by_stem = {}

    for path in mask_files:
        stem = path.stem.lower()

        if stem.endswith("_pixels0"):
            stem = stem[:-len("_pixels0")]

        masks_by_stem[stem] = path

    image_files = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.is_file()
        and not p.name.startswith(("._", "."))
        and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    )

    pairs = []

    for image_path in image_files:
        mask_path = masks_by_stem.get(image_path.stem.lower())

        if mask_path is not None:
            pairs.append((image_path, mask_path))

    return pairs


def main():
    pairs = find_image_mask_pairs()

    print(f"Matched image-mask pairs: {len(pairs)}")
    print(f"Thresholds: {THRESHOLDS}")
    print(f"Window size: {WINDOW_SIZE}")
    print(f"Border margin: {BORDER_MARGIN}")

    if not pairs:
        raise RuntimeError("No image-mask pairs found.")

    detailed_rows = []
    summary_rows = []

    for threshold in THRESHOLDS:
        total_tp = 0
        total_fp = 0
        total_fn = 0
        total_tn = 0
        zero_prediction_images = 0
        evaluated_images = 0
        per_image_f1 = []

        for image_path, mask_path in pairs:
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:
                print(f"Skipping unreadable pair: {image_path.name}")
                continue

            if image.shape != mask.shape:
                print(
                    f"Skipping dimension mismatch: {image_path.name} "
                    f"image={image.shape}, mask={mask.shape}"
                )
                continue

            ground_truth = mask > 0

            detection = detect_targets(
                image,
                threshold=threshold,
                window_size=WINDOW_SIZE,
                border_margin=BORDER_MARGIN,
            )

            prediction = detection["prediction"]
            metrics = evaluate_prediction(prediction, ground_truth)

            evaluated_images += 1

            total_tp += metrics["TP"]
            total_fp += metrics["FP"]
            total_fn += metrics["FN"]
            total_tn += metrics["TN"]

            per_image_f1.append(metrics["f1"])

            if metrics["predicted_pixels"] == 0:
                zero_prediction_images += 1

            detailed_rows.append({
                "image": image_path.name,
                "threshold": threshold,
                "window_size": WINDOW_SIZE,
                "border_margin": BORDER_MARGIN,
                **metrics,
            })

        pooled_precision = (
            total_tp / (total_tp + total_fp)
            if total_tp + total_fp else 0.0
        )
        pooled_recall = (
            total_tp / (total_tp + total_fn)
            if total_tp + total_fn else 0.0
        )
        pooled_f1 = (
            2 * pooled_precision * pooled_recall
            / (pooled_precision + pooled_recall)
            if pooled_precision + pooled_recall else 0.0
        )

        mean_image_f1 = (
            float(np.mean(per_image_f1))
            if per_image_f1 else 0.0
        )

        row = {
            "threshold": threshold,
            "window_size": WINDOW_SIZE,
            "border_margin": BORDER_MARGIN,
            "evaluated_images": evaluated_images,
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn,
            "TN": total_tn,
            "pooled_precision": pooled_precision,
            "pooled_recall": pooled_recall,
            "pooled_f1": pooled_f1,
            "mean_per_image_f1": mean_image_f1,
            "zero_prediction_images": zero_prediction_images,
        }

        summary_rows.append(row)

        print(
            f"threshold={threshold:2d} | "
            f"TP={total_tp:7d} FP={total_fp:7d} FN={total_fn:7d} | "
            f"P={pooled_precision:.4f} "
            f"R={pooled_recall:.4f} "
            f"F1={pooled_f1:.4f} | "
            f"mean_image_F1={mean_image_f1:.4f} | "
            f"zero_predictions={zero_prediction_images}"
        )

    detailed_path = OUTPUT_DIR / "threshold_sweep_detailed.csv"
    summary_path = OUTPUT_DIR / "threshold_sweep_summary.csv"

    if detailed_rows:
        with detailed_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(detailed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(detailed_rows)

    if summary_rows:
        with summary_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)

    print(f"\nDetailed metrics: {detailed_path.resolve()}")
    print(f"Summary metrics:  {summary_path.resolve()}")


if __name__ == "__main__":
    main()

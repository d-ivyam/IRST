
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_PATH = DATA_DIR / "images" / "Misc_1.png"
MASK_PATH = DATA_DIR / "masks" / "Misc_1_pixels0.png"

LOCAL_WINDOW = (15, 15)
THRESHOLDS = [10, 20, 30, 40, 50, 60]
VISUALIZATION_THRESHOLD = 20
BORDER_MARGIN = 5


def load_grayscale(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not load: {path.resolve()}")

    return image


def calculate_local_contrast(image: np.ndarray) -> np.ndarray:
    """Calculate positive differences from the local mean."""
    local_mean = cv2.blur(image, LOCAL_WINDOW)

    # Use signed floating-point values to avoid unsigned subtraction issues.
    difference = image.astype(np.float32) - local_mean.astype(np.float32)

    # Retain only positive (bright) deviations.
    return np.maximum(difference, 0)


def suppress_border(
    prediction: np.ndarray,
    margin: int = 5,
) -> np.ndarray:
    """Suppress detections within margin pixels of the image borders."""
    if margin < 0:
        raise ValueError("Border margin cannot be negative.")

    filtered = prediction.copy()

    if margin == 0:
        return filtered

    if 2 * margin >= min(filtered.shape):
        raise ValueError("Border margin is too large for this image.")

    filtered[:margin, :] = 0
    filtered[-margin:, :] = 0
    filtered[:, :margin] = 0
    filtered[:, -margin:] = 0

    return filtered


def evaluate_prediction(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> dict:
    """Calculate pixel-level classification metrics."""
    prediction = prediction.astype(bool)
    ground_truth = ground_truth.astype(bool)

    if prediction.shape != ground_truth.shape:
        raise ValueError("Prediction and ground-truth dimensions differ.")

    tp = int(np.count_nonzero(prediction & ground_truth))
    fp = int(np.count_nonzero(prediction & ~ground_truth))
    fn = int(np.count_nonzero(~prediction & ground_truth))
    tn = int(np.count_nonzero(~prediction & ~ground_truth))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "Predicted": int(np.count_nonzero(prediction)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def print_metrics(title: str, results: dict) -> None:
    """Print metrics in a readable table."""
    print(f"\n{title}")
    print("-" * 105)
    print(
        f"{'Threshold':>10} {'Predicted':>10} {'TP':>7} {'FP':>9} "
        f"{'FN':>7} {'Precision':>11} {'Recall':>10} {'F1':>10}"
    )
    print("-" * 105)

    for threshold, metrics in results.items():
        print(
            f"{threshold:>10} "
            f"{metrics['Predicted']:>10} "
            f"{metrics['TP']:>7} "
            f"{metrics['FP']:>9} "
            f"{metrics['FN']:>7} "
            f"{metrics['precision']:>11.4f} "
            f"{metrics['recall']:>10.4f} "
            f"{metrics['f1']:>10.4f}"
        )


def main():
    image = load_grayscale(IMAGE_PATH)
    mask = load_grayscale(MASK_PATH) > 0

    if image.shape != mask.shape:
        raise ValueError(
            f"Image shape {image.shape} does not match mask shape {mask.shape}."
        )

    contrast = calculate_local_contrast(image)

    print("=" * 105)
    print("LOCAL-CONTRAST BASELINE: BORDER SUPPRESSION EXPERIMENT")
    print("=" * 105)
    print(f"Image dimensions: {image.shape}")
    print(f"Local window: {LOCAL_WINDOW}")
    print(f"Annotated pixels: {np.count_nonzero(mask)}")
    print(f"Border margin: {BORDER_MARGIN} pixels")

    raw_results = {}
    filtered_results = {}
    filtered_predictions = {}

    # Evaluate original and border-suppressed predictions.
    for threshold in THRESHOLDS:
        raw_prediction = contrast > threshold

        filtered_prediction = suppress_border(
            raw_prediction,
            margin=BORDER_MARGIN,
        ).astype(bool)

        raw_results[threshold] = evaluate_prediction(
            raw_prediction,
            mask,
        )

        filtered_results[threshold] = evaluate_prediction(
            filtered_prediction,
            mask,
        )

        filtered_predictions[threshold] = filtered_prediction

    print_metrics("ORIGINAL BASELINE", raw_results)
    print_metrics("AFTER BORDER SUPPRESSION", filtered_results)

    # Select the filtered prediction for visualization.
    prediction = filtered_predictions[VISUALIZATION_THRESHOLD]

    # Save the local-contrast map.
    contrast_display = np.clip(contrast, 0, 255).astype(np.uint8)

    cv2.imwrite(
        str(OUTPUT_DIR / "local_contrast_map.png"),
        contrast_display,
    )

    cv2.imwrite(
        str(OUTPUT_DIR / "local_contrast_prediction.png"),
        prediction.astype(np.uint8) * 255,
    )

    # Create visualization.
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    axes[0, 0].imshow(image, cmap="gray")
    axes[0, 0].set_title("Original Image")

    axes[0, 1].imshow(contrast, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Positive Local Contrast")

    axes[1, 0].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("Ground-Truth Mask")

    axes[1, 1].imshow(image, cmap="gray")

    # Ground-truth pixels in green.
    axes[1, 1].imshow(
        np.ma.masked_where(~mask, mask),
        cmap="Greens",
        alpha=0.9,
        vmin=0,
        vmax=1,
    )

    # Predicted pixels in red.
    axes[1, 1].imshow(
        np.ma.masked_where(~prediction, prediction),
        cmap="Reds",
        alpha=0.8,
        vmin=0,
        vmax=1,
    )

    axes[1, 1].set_title(
        f"Ground Truth (green) / Prediction (red)\n"
        f"Threshold={VISUALIZATION_THRESHOLD}, "
        f"Border={BORDER_MARGIN}px"
    )

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    output_path = OUTPUT_DIR / "local_contrast_result.png"

    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.show()
    plt.close(fig)

    print("\nSaved outputs:")
    print(f"Contrast map: { (OUTPUT_DIR / 'local_contrast_map.png').resolve() }")
    print(
        "Prediction: "
        f"{(OUTPUT_DIR / 'local_contrast_prediction.png').resolve()}"
    )
    print(f"Visualization: {output_path.resolve()}")

    # Report changes at the visualization threshold.
    before = raw_results[VISUALIZATION_THRESHOLD]
    after = filtered_results[VISUALIZATION_THRESHOLD]

    print("\nEFFECT OF BORDER SUPPRESSION AT THRESHOLD 20")
    print("-" * 55)
    print(f"False positives before: {before['FP']}")
    print(f"False positives after:  {after['FP']}")
    print(f"False positives removed: {before['FP'] - after['FP']}")
    print(f"True positives before: {before['TP']}")
    print(f"True positives after:  {after['TP']}")
    print(f"Recall before: {before['recall']:.4f}")
    print(f"Recall after:  {after['recall']:.4f}")
    print(f"F1 before: {before['f1']:.4f}")
    print(f"F1 after:  {after['f1']:.4f}")


if __name__ == "__main__":
    main()

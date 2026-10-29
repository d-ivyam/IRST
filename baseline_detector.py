
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# Configuration
# ============================================================

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_PATH = DATA_DIR / "images" / "Misc_1.png"
MASK_PATH = DATA_DIR / "masks" / "Misc_1_pixels0.png"

BACKGROUND_KERNEL = (15, 15)
THRESHOLDS = [10, 20, 30, 40, 50, 60]
VISUALIZATION_THRESHOLD = 10


# ============================================================
# Image loading
# ============================================================

def load_grayscale(path: Path) -> np.ndarray:
    """Load an image as a grayscale NumPy array."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(
            f"Could not load: {path.resolve()}"
        )

    return image


# ============================================================
# Background estimation and suppression
# ============================================================

def estimate_background(image: np.ndarray) -> np.ndarray:
    """Estimate the slowly varying background."""
    return cv2.GaussianBlur(
        image,
        BACKGROUND_KERNEL,
        sigmaX=0,
    )


def suppress_background(
    image: np.ndarray,
    background: np.ndarray,
) -> np.ndarray:
    """Retain positive intensity differences."""
    return cv2.subtract(image, background)


def detect_targets(
    residual: np.ndarray,
    threshold: int,
) -> np.ndarray:
    """Threshold the residual to generate a binary prediction."""
    _, prediction = cv2.threshold(
        residual,
        threshold,
        255,
        cv2.THRESH_BINARY,
    )

    return prediction > 0


# ============================================================
# Pixel-level evaluation
# ============================================================

def evaluate_prediction(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> dict:
    """Calculate pixel-level confusion counts and metrics."""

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
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


# ============================================================
# Threshold experiment
# ============================================================

def run_threshold_experiment(
    residual: np.ndarray,
    ground_truth: np.ndarray,
) -> list:
    """Evaluate several thresholds on the same image."""

    results = []

    print("\nTHRESHOLD EXPERIMENT")
    print("=" * 90)
    print(
        f"{'Threshold':>10} {'Predicted':>12} {'TP':>8} "
        f"{'FP':>10} {'FN':>8} {'Precision':>12} "
        f"{'Recall':>10} {'F1':>10}"
    )
    print("-" * 90)

    for threshold in THRESHOLDS:
        prediction = detect_targets(residual, threshold)
        metrics = evaluate_prediction(prediction, ground_truth)

        row = {
            "threshold": threshold,
            "predicted_pixels": int(np.count_nonzero(prediction)),
            **metrics,
        }
        results.append(row)

        print(
            f"{threshold:>10} "
            f"{row['predicted_pixels']:>12} "
            f"{metrics['TP']:>8} "
            f"{metrics['FP']:>10} "
            f"{metrics['FN']:>8} "
            f"{metrics['precision']:>12.4f} "
            f"{metrics['recall']:>10.4f} "
            f"{metrics['f1']:>10.4f}"
        )

    return results


# ============================================================
# Visualization
# ============================================================

def save_visualization(
    image: np.ndarray,
    background: np.ndarray,
    residual: np.ndarray,
    ground_truth: np.ndarray,
    prediction: np.ndarray,
    threshold: int,
) -> None:
    """Save a six-panel diagnostic visualization."""

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title("Original Infrared Image")

    axes[0, 1].imshow(background, cmap="gray", vmin=0, vmax=255)
    axes[0, 1].set_title("Estimated Background")

    axes[0, 2].imshow(residual, cmap="gray", vmin=0, vmax=255)
    axes[0, 2].set_title("Background-Suppressed Residual")

    axes[1, 0].imshow(
        ground_truth, cmap="gray", vmin=0, vmax=1
    )
    axes[1, 0].set_title("Ground-Truth Mask")

    axes[1, 1].imshow(
        prediction, cmap="gray", vmin=0, vmax=1
    )
    axes[1, 1].set_title(f"Prediction (threshold={threshold})")

    axes[1, 2].imshow(image, cmap="gray", vmin=0, vmax=255)

    # Display only actual target pixels, leaving the rest transparent.
    gt_overlay = np.ma.masked_where(~ground_truth, ground_truth)
    pred_overlay = np.ma.masked_where(~prediction, prediction)

    axes[1, 2].imshow(
        gt_overlay,
        cmap="Greens",
        alpha=0.9,
        vmin=0,
        vmax=1,
    )
    axes[1, 2].imshow(
        pred_overlay,
        cmap="autumn",
        alpha=0.8,
        vmin=0,
        vmax=1,
    )
    axes[1, 2].set_title("Ground Truth (green) / Prediction (red)")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()

    output_path = OUTPUT_DIR / "baseline_result.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nSaved visualization: {output_path.resolve()}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 55)
    print("IRST CLASSICAL BASELINE DETECTOR")
    print("=" * 55)

    image = load_grayscale(IMAGE_PATH)
    mask_image = load_grayscale(MASK_PATH)

    ground_truth = mask_image > 0

    if image.shape != ground_truth.shape:
        raise ValueError(
            f"Image shape {image.shape} differs from "
            f"mask shape {ground_truth.shape}."
        )

    print(f"Image: {IMAGE_PATH}")
    print(f"Dimensions: {image.shape}")
    print(f"Ground-truth target pixels: {np.count_nonzero(ground_truth)}")
    print(f"Background kernel: {BACKGROUND_KERNEL}")

    # Calculate the background and residual once.
    background = estimate_background(image)
    residual = suppress_background(image, background)

    # Evaluate all requested thresholds.
    run_threshold_experiment(residual, ground_truth)

    # Visualize the selected threshold.
    prediction = detect_targets(
        residual,
        VISUALIZATION_THRESHOLD,
    )

    save_visualization(
        image,
        background,
        residual,
        ground_truth,
        prediction,
        VISUALIZATION_THRESHOLD,
    )

    # Save the binary prediction mask.
    prediction_path = OUTPUT_DIR / "baseline_prediction.png"
    cv2.imwrite(
        str(prediction_path),
        prediction.astype(np.uint8) * 255,
    )

    print(f"Saved prediction: {prediction_path.resolve()}")


if __name__ == "__main__":
    main()

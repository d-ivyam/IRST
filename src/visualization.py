
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def save_diagnostic(
    image: np.ndarray,
    ground_truth: np.ndarray,
    detection: dict,
    output_path: Path,
    title: str = "",
) -> None:
    """Save a six-panel diagnostic image."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    axes[0, 0].imshow(image, cmap="gray")
    axes[0, 0].set_title("Original image")

    axes[0, 1].imshow(ground_truth, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Ground-truth mask")

    contrast = detection["contrast"]
    axes[0, 2].imshow(contrast, cmap="inferno")
    axes[0, 2].set_title("Local contrast")

    axes[1, 0].imshow(
        detection["raw_prediction"], cmap="gray", vmin=0, vmax=1
    )
    axes[1, 0].set_title("Prediction before border suppression")

    axes[1, 1].imshow(
        detection["prediction"], cmap="gray", vmin=0, vmax=1
    )
    axes[1, 1].set_title("Prediction after border suppression")

    axes[1, 2].imshow(image, cmap="gray")
    gt_overlay = np.ma.masked_where(~ground_truth, ground_truth)
    pred_overlay = np.ma.masked_where(
        ~detection["prediction"], detection["prediction"]
    )

    axes[1, 2].imshow(
        gt_overlay, cmap="Greens", alpha=0.9, vmin=0, vmax=1
    )
    axes[1, 2].imshow(
        pred_overlay, cmap="autumn", alpha=0.75, vmin=0, vmax=1
    )
    axes[1, 2].set_title("Ground truth (green) / prediction (red)")

    for ax in axes.flat:
        ax.axis("off")

    if title:
        fig.suptitle(title)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


import cv2
import numpy as np
from pathlib import Path

from src.detector import calculate_local_contrast

image_path = Path("data/images/Misc_97.png")
mask_path = Path("data/masks/Misc_97_pixels0.png")

image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

if image is None or mask is None:
    raise FileNotFoundError("Could not load image or mask.")

if image.shape != mask.shape:
    raise ValueError(
        f"Shape mismatch: image={image.shape}, mask={mask.shape}"
    )

contrast = calculate_local_contrast(image, window_size=15)
target = mask > 0
background = ~target

target_values = contrast[target]
background_values = contrast[background]

print("Target pixel count:", len(target_values))
print("Target contrast min:", float(target_values.min()))
print("Target contrast max:", float(target_values.max()))
print("Target contrast mean:", float(target_values.mean()))
print("Target contrast median:", float(np.median(target_values)))

print("\nBackground contrast percentiles:")
for percentile in [90, 95, 99, 99.5, 99.9, 99.99]:
    print(
        f"{percentile}%: "
        f"{np.percentile(background_values, percentile):.2f}"
    )

print("\nTarget pixels detected at each threshold:")
for threshold in [5, 10, 15, 20, 25, 30, 35, 40]:
    predicted = contrast > threshold
    tp = int(np.count_nonzero(predicted & target))
    fp = int(np.count_nonzero(predicted & background))
    fn = int(np.count_nonzero(~predicted & target))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    print(
        f"threshold={threshold:2d} | TP={tp:2d} FP={fp:5d} "
        f"FN={fn:2d} | P={precision:.4f} "
        f"R={recall:.4f} F1={f1:.4f}"
    )

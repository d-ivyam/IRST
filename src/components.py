"""Component-level evaluation.

A prediction mask is split into 8-connected components once; any later
filter (area limits, classifier cutoff) only decides which components to
keep. Removing whole components never merges the others, so the metrics
computed here equal those of src.evaluation applied to the filtered mask.
"""

import cv2
import numpy as np


def extract_components(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    connectivity: int = 8,
) -> dict:
    """Describe the predicted components of one image relative to its GT.

    Returns a dict with
      labels         int32 label image of the prediction (0 = background)
      stats          cv2 component stats, background row removed
      centroids      (n, 2) predicted centroids (x, y)
      areas          (n,) component areas
      intersections  (n,) GT pixels inside each component
      overlaps       list of n arrays: GT target ids touched by the component
      gt_centroids   (m, 2) GT target centroids (x, y)
      gt_pixels      total GT pixels
      pixels         image size
    """
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    if prediction.shape != ground_truth.shape:
        raise ValueError("Shape mismatch between prediction and ground truth.")

    gt_count, gt_labels, _, gt_centroids = cv2.connectedComponentsWithStats(
        ground_truth.astype(np.uint8), connectivity=connectivity
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        prediction.astype(np.uint8), connectivity=connectivity
    )

    n = count - 1
    on_gt = labels[ground_truth]
    intersections = np.bincount(on_gt, minlength=count)[1:]

    overlaps = [np.empty(0, dtype=np.int32) for _ in range(n)]
    pairs = np.unique(
        np.stack([labels[ground_truth], gt_labels[ground_truth]], axis=1),
        axis=0,
    ) if on_gt.size else np.empty((0, 2), dtype=np.int32)
    for component, target in pairs:
        if component > 0:
            overlaps[component - 1] = np.append(overlaps[component - 1], target - 1)

    return {
        "labels": labels,
        "stats": stats[1:],
        "centroids": centroids[1:],
        "areas": stats[1:, cv2.CC_STAT_AREA].astype(np.int64),
        "intersections": intersections.astype(np.int64),
        "overlaps": overlaps,
        "gt_centroids": gt_centroids[1:],
        "gt_count": gt_count - 1,
        "gt_pixels": int(np.count_nonzero(ground_truth)),
        "pixels": int(prediction.size),
    }


def match_centroids(
    centroids: np.ndarray,
    gt_centroids: np.ndarray,
    max_distance: float = 3.0,
) -> np.ndarray:
    """Greedy one-to-one matching identical to src.evaluation.pd_fa_counts.

    Returns a bool array: True for predicted components matched to a target.
    """
    return match_pairs(centroids, gt_centroids, max_distance)[0]


def match_pairs(
    centroids: np.ndarray,
    gt_centroids: np.ndarray,
    max_distance: float = 3.0,
) -> tuple:
    """Greedy matching; returns (matched predictions, detected targets) bools."""
    matched = np.zeros(len(centroids), dtype=bool)
    detected = np.zeros(len(gt_centroids), dtype=bool)
    if len(centroids) == 0:
        return matched, detected

    for target, gt_centre in enumerate(gt_centroids):
        distances = np.linalg.norm(centroids - gt_centre, axis=1)
        distances[matched] = np.inf
        best = int(np.argmin(distances))
        if distances[best] <= max_distance:
            matched[best] = True
            detected[target] = True

    return matched, detected


def image_counts(
    components: dict,
    keep: np.ndarray = None,
    max_distance: float = 3.0,
) -> dict:
    """Metric counts for one image, keeping only components where keep is True."""
    if keep is None:
        keep = np.ones(len(components["areas"]), dtype=bool)

    centroids = components["centroids"][keep]
    areas = components["areas"][keep]
    intersections = components["intersections"][keep]

    matched = match_centroids(centroids, components["gt_centroids"], max_distance)

    touched = set()
    for index in np.flatnonzero(keep):
        touched.update(components["overlaps"][index].tolist())

    inter = int(intersections.sum())
    predicted = int(areas.sum())
    gt_pixels = components["gt_pixels"]

    return {
        "inter": inter,
        "union": predicted + gt_pixels - inter,
        "predicted": predicted,
        "gt_pixels": gt_pixels,
        "detected": int(matched.sum()),
        "targets": components["gt_count"],
        "detected_overlap": len(touched),
        "fa_pixels": int(areas[~matched].sum()),
        "pixels": components["pixels"],
    }


def summarize_counts(counts: list) -> dict:
    """Pool per-image counts into the dataset metrics used everywhere."""
    def total(key):
        return sum(c[key] for c in counts)

    inter = total("inter")
    union = total("union")
    predicted = total("predicted")
    gt_pixels = total("gt_pixels")
    targets = total("targets")
    pixels = total("pixels")

    per_image_iou = [c["inter"] / c["union"] for c in counts if c["union"] > 0]

    precision = inter / predicted if predicted else 0.0
    recall = inter / gt_pixels if gt_pixels else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return {
        "images": len(counts),
        "IoU": inter / union if union else 0.0,
        "nIoU": float(np.mean(per_image_iou)) if per_image_iou else 0.0,
        "Pd": total("detected") / targets if targets else 0.0,
        "Pd_overlap": total("detected_overlap") / targets if targets else 0.0,
        "Fa_x1e6": total("fa_pixels") / pixels * 1e6 if pixels else 0.0,
        "targets": targets,
        "detected": total("detected"),
        "detected_overlap": total("detected_overlap"),
        "pixel_precision": precision,
        "pixel_recall": recall,
        "pixel_f1": f1,
    }

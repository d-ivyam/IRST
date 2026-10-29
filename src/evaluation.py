import cv2
import numpy as np


def _check_shapes(prediction: np.ndarray, ground_truth: np.ndarray) -> None:
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Shape mismatch: prediction={prediction.shape}, "
            f"ground_truth={ground_truth.shape}"
        )


def evaluate_prediction(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> dict:
    """Calculate pixel-level confusion counts and metrics."""
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    _check_shapes(prediction, ground_truth)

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
        "predicted_pixels": int(np.count_nonzero(prediction)),
        "ground_truth_pixels": int(np.count_nonzero(ground_truth)),
    }


def iou_counts(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
) -> tuple:
    """Return (intersection, union) pixel counts for one image.

    Dataset IoU = sum(intersection) / sum(union)
    nIoU        = mean over images of intersection / union
    """
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    _check_shapes(prediction, ground_truth)

    intersection = int(np.count_nonzero(prediction & ground_truth))
    union = int(np.count_nonzero(prediction | ground_truth))
    return intersection, union


def pd_fa_counts(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    max_distance: float = 3.0,
    connectivity: int = 8,
) -> tuple:
    """Centroid-based target-level counts for one image.

    A ground-truth target is detected if the centroid of a not-yet-used
    predicted component lies within max_distance pixels of the target
    centroid. Predicted components matching no target are false alarms.

    Returns (detected_targets, total_targets, false_alarm_pixels,
    total_pixels).

    Dataset Pd = sum(detected) / sum(total_targets)
    Dataset Fa = sum(false_alarm_pixels) / sum(total_pixels)
    """
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    _check_shapes(prediction, ground_truth)

    _, _, _, gt_centroids = cv2.connectedComponentsWithStats(
        ground_truth.astype(np.uint8), connectivity=connectivity
    )
    _, _, pred_stats, pred_centroids = cv2.connectedComponentsWithStats(
        prediction.astype(np.uint8), connectivity=connectivity
    )

    # Index 0 is the background component.
    gt_centroids = gt_centroids[1:]
    pred_centroids = pred_centroids[1:]
    pred_stats = pred_stats[1:]

    matched = set()
    detected = 0

    for gt_centre in gt_centroids:
        best_index = None
        best_distance = None

        for index, pred_centre in enumerate(pred_centroids):
            if index in matched:
                continue

            distance = float(np.linalg.norm(gt_centre - pred_centre))
            if distance <= max_distance and (
                best_distance is None or distance < best_distance
            ):
                best_index = index
                best_distance = distance

        if best_index is not None:
            matched.add(best_index)
            detected += 1

    false_alarm_pixels = int(
        sum(
            pred_stats[index, cv2.CC_STAT_AREA]
            for index in range(len(pred_centroids))
            if index not in matched
        )
    )

    return (
        detected,
        int(len(gt_centroids)),
        false_alarm_pixels,
        int(prediction.size),
    )


def pd_overlap_counts(
    prediction: np.ndarray,
    ground_truth: np.ndarray,
    connectivity: int = 8,
) -> tuple:
    """Overlap-based detection counts for one image.

    A ground-truth target is detected if any predicted pixel overlaps it.
    Returns (detected_targets, total_targets).

    Diagnostic only: lenient, because a large false blob that touches a
    target still counts as a hit. Compare against the centroid-based Pd.
    """
    prediction = np.asarray(prediction, dtype=bool)
    ground_truth = np.asarray(ground_truth, dtype=bool)
    _check_shapes(prediction, ground_truth)

    count, labels = cv2.connectedComponents(
        ground_truth.astype(np.uint8), connectivity=connectivity
    )

    detected = 0
    for component_id in range(1, count):
        if np.any(prediction & (labels == component_id)):
            detected += 1

    return detected, count - 1